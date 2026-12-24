import unittest, tempfile
from pathlib import Path
from serve.server_parts.nano_weight_receipt import parse_weight_receipt, read_weight_receipt
A='[metal] weight-map main=shared-ro bytes=40598237632\n[metal] weight-map dmtp5=shared-ro bytes=1075544064\nnative_multi_ready_gate actual=63432654848 reserve_including_vision=10737418240 limit=91268055040 allowed=1\n'
class ReceiptTest(unittest.TestCase):
    def test_pass(self):
        r=parse_weight_receipt(A);self.assertEqual(r['metalAllocatedAtReadyBytes'],63432654848);self.assertEqual(r['mappedWeights']['main']['mode'],'shared-ro');self.assertIsNone(r['weightPhysicalResidentBytes']);self.assertIsNone(r['weightDuplicatePhysicalBytes']);self.assertTrue(r['nonAdditive'])
    def test_stale_or_failed(self):
        for s in [A+A,A.replace('allowed=1','allowed=0'),A.replace('91268055040','1'),A.replace('main=shared-ro','main=unknown'),'']:
            self.assertIsNone(parse_weight_receipt(s))
    def test_offset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_text(A+A);self.assertEqual(read_weight_receipt(p,len(A)),parse_weight_receipt(A));self.assertIsNone(read_weight_receipt(p,0))
