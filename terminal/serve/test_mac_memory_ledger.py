import unittest

from serve.server_parts.mac_memory_ledger import MacMemoryLedger, PAGE, parse_ledger


SMALL = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 400.
Pages active: 190.
Pages inactive: 60.
Pages speculative: 30.
Pages purgeable: 3.
Pages wired down: 200.
Pages throttled: 4.
File-backed pages: 100.
Anonymous pages: 180.
Pages occupied by compressor: 100.
Swapouts: 30.
"""


class MacMemoryLedgerTest(unittest.TestCase):
    def read(self, text=SMALL, total=1000):
        return parse_ledger(text, "used = 1.50M", "1", PAGE * total, "now", 25)

    def test_partition_does_not_double_count(self):
        result = self.read()
        self.assertEqual(result["status"], "MEASURED")
        self.assertEqual(result["strictFreeBytes"], 400 * PAGE)
        self.assertEqual(result["otherBytes"], 20 * PAGE)
        self.assertEqual(result["osAvailableEstimateBytes"], 490 * PAGE)
        self.assertEqual(result["osUsedEstimateBytes"], 510 * PAGE)
        self.assertEqual(result["accountingChecks"]["physicalSumBytes"], 1000 * PAGE)
        self.assertEqual(result["accountingChecks"]["pageableIdentityDeltaBytes"], 0)
        self.assertTrue(result["accountingChecks"]["otherIsResidual"])
        self.assertEqual(result["swapOutDeltaBytes"], 5 * PAGE)
        self.assertEqual(result["swapUsedBytes"], 1572864)
        self.assertEqual(result["h3"]["memoryGateStatus"], "BLOCKED")
        self.assertEqual(result["h3"]["admissionStatus"], "NOT_VERIFIED")

    def test_file_backed_not_a_release_allowance(self):
        result = self.read()
        facts = result["fileBackedAssessment"]
        self.assertEqual(facts["unclassifiedBytes"], 100 * PAGE)
        self.assertEqual(facts["guaranteedReclaimableBytes"], 0)
        self.assertIsNone(facts["cleanDiscardableBytes"])
        self.assertEqual(result["processes"], [])
        self.assertEqual(result["processStatus"], "NOT_VERIFIED")
        self.assertIsNone(result["reclaimableCandidatesBytes"])

    def test_missing_counter_and_unsupported_page_stay_unknown(self):
        missing = self.read(SMALL.replace("File-backed pages: 100.", ""))
        self.assertEqual(missing["status"], "NOT_VERIFIED")
        self.assertEqual(missing["fileBackedAssessment"]["reason"], "NO_FILE_BACKED_OBSERVATION")
        self.assertIsNone(missing["otherBytes"])
        unsupported = self.read(SMALL.replace("16384", "4096"))
        self.assertIsNone(unsupported["strictFreeBytes"])
        self.assertEqual(unsupported["h3"]["memoryGateStatus"], "NOT_VERIFIED")

    def test_mismatched_vm_identity_does_not_claim_available(self):
        result = self.read(SMALL.replace("Pages inactive: 60.", "Pages inactive: 61."))
        self.assertEqual(result["status"], "NOT_VERIFIED")
        self.assertIsNone(result["osAvailableEstimateBytes"])
        self.assertIsNone(result["osUsedEstimateBytes"])
        self.assertEqual(result["accountingChecks"]["pageableIdentityDeltaBytes"], -PAGE)
        self.assertEqual(result["accountingChecks"]["osEstimateStatus"], "NOT_VERIFIED")

    def test_shared_capacity_policy(self):
        result = parse_ledger(SMALL, "used = 1.50M", "1", PAGE*1000, "now", 25,
                              {"needBytes": 400*PAGE,"maxSwapUsedBytes": 2*1024*1024})
        self.assertEqual(result["h3"]["memoryGateStatus"],"PASS")
        self.assertEqual(result["h3"]["requiredAvailableBytes"],400*PAGE)
        self.assertEqual(result["h3"]["swapLimitBytes"],2*1024*1024)
        self.assertEqual(result["h3"]["admissionStatus"],"NOT_VERIFIED")
        result = parse_ledger(SMALL, "used = 1.50M", "1", PAGE*1000, "now", 25,
                              {"needBytes":400*PAGE,"maxSwapUsedBytes":1024*1024})
        self.assertEqual(result["h3"]["memoryGateStatus"],"BLOCKED")
        self.assertEqual(result["h3"]["verdict"],"BLOCKED_SWAP_LIMIT")

    def test_cumulative_reset_has_no_swap_delta(self):
        self.assertIsNone(self.read(SMALL.replace("Swapouts: 30.", "Swapouts: 1."))["swapOutDeltaBytes"])

    def test_sampler_caches_existing_read_only_queries(self):
        seen = []
        now = [1]
        def read(*args):
            seen.append(args)
            return {"hw.memsize": str(PAGE * 1000), "vm_stat": SMALL,
                    "vm.swapusage": "", "kern.memorystatus_vm_pressure_level": "1"}[args[-1].split("/")[-1]]
        sampler = MacMemoryLedger(read, lambda: now[0])
        first = sampler()
        self.assertEqual(len(seen), 4)
        now[0] = 10
        self.assertIs(first, sampler())
        self.assertEqual(len(seen), 4)
        now[0] = 11
        self.assertIsNot(first, sampler())
        self.assertEqual(len(seen), 8)
