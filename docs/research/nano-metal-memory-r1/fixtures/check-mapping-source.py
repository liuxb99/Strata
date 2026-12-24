"""Static guard for the two Nano mmap sites; runtime GPU probe remains independently required."""
from pathlib import Path
import re
import unittest

SRC=Path(__file__).resolve().parents[4]/'engine/src/nemochonk/pack/metal/nc_engine.mm'

def guarded(text, length, tag):
    pattern=(r'const char\* map_ro_env = getenv\("NC_MAP_RO"\);\s*'
             r'const bool map_ro = map_ro_env && strcmp\(map_ro_env, "1"\) == 0;\s*'
             r'void\* p = mmap\(nullptr, '+re.escape(length)+r', map_ro \? PROT_READ : \(PROT_READ \| PROT_WRITE\),\s*'
             r'map_ro \? MAP_SHARED : MAP_PRIVATE, fd, 0\);\s*'
             r'fprintf\(stderr, "\[metal\] weight-map '+re.escape(tag)+r'=%s bytes=%zu\\n", map_ro \? "shared-ro" : "private-rw", '+re.escape(length)+r'\);')
    return len(re.findall(pattern,text))==1

class MappingSource(unittest.TestCase):
    def test_both_current_sites(self):
        s=SRC.read_text(); self.assertTrue(guarded(s,'map_len','main'));self.assertTrue(guarded(s,'mtp_len','dmtp5'))
    def test_negative_private_mode(self):
        s=SRC.read_text().replace('map_ro ? MAP_SHARED : MAP_PRIVATE, fd, 0','MAP_PRIVATE, fd, 0');self.assertFalse(guarded(s,'map_len','main'));self.assertFalse(guarded(s,'mtp_len','dmtp5'))
    def test_negative_writable_mode(self):
        s=SRC.read_text().replace('map_ro ? PROT_READ : (PROT_READ | PROT_WRITE)','PROT_READ | PROT_WRITE');self.assertFalse(guarded(s,'map_len','main'));self.assertFalse(guarded(s,'mtp_len','dmtp5'))

if __name__=='__main__': unittest.main()
