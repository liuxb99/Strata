import os, random, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mxfp4_gguf_to_planar as M  # noqa: E402


class MxTest(unittest.TestCase):
    def test_bit_exact_values(self):
        rng = random.Random(1221)
        for _ in range(200):
            K = 32 * rng.randint(1, 8)
            row = bytearray()
            for _ in range(K // 32):
                row.append(rng.randint(1, 254))
                row += bytes(rng.randint(0, 255) for _ in range(16))
            plane, sc = M.gguf_row_to_planar(bytes(row))
            self.assertEqual(len(plane), K // 2)
            self.assertEqual(len(sc), K // 32)
            a, b = M.gguf_row_decode(bytes(row)), M.planar_row_decode(plane, sc)
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assertEqual(x, y)          # exact (powers of two times small integers): lossless

    def test_scale_copied(self):
        row = bytes([130] + [0x21] * 16)
        plane, sc = M.gguf_row_to_planar(row)
        self.assertEqual(sc, bytes([130]))
        self.assertEqual(plane[0], 0x11)        # weights 0 and 1 are both low nibbles (1) of qs[0], qs[1]
        self.assertEqual(plane[8], 0x22)        # weights 16 and 17 are the high nibbles (2)


if __name__ == "__main__":
    unittest.main()
