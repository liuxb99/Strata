import itertools
import unittest

class PleChain(unittest.TestCase):
    def test_contiguous_groups(self):
        cases = 0
        for n0, n1 in itertools.product(range(1, 17), repeat=2):
            slots = [1]*n0 + [2]*n1
            rows = [(s, t) for s, n in [(1,n0),(2,n1)] for t in range(n)]
            for t, slot in enumerate(slots):
                first = t
                while first > 0 and slots[first-1] == slot:
                    first -= 1
                for k in range(4):
                    p = t-first-(3-k)*3
                    got = rows[first+p] if p >= 0 else (slot,p)
                    local = t if slot == 1 else t-n0
                    self.assertEqual(got,(slot,local-(3-k)*3))
                    cases += 1
        print(f'PLE chain host reference: {cases} tap cases PASS')

if __name__ == '__main__': unittest.main()
