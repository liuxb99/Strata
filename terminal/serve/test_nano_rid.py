"""CPU-only management protocol integration, not a Nano model/GPU acceptance."""
from __future__ import annotations
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from serve import server
from serve.test_dsv41_parallel import FAKE_DSV41

class NanoRid(unittest.TestCase):
    def test_explicit_ready_rid_drain_and_done_ownership(self):
        fake = FAKE_DSV41.replace('"--parallel"', '"--serve-slots"').replace("INFO engine=0.1.91", "INFO engine=strata-nemochonk-rid-1 model_loads=1 device_row_batch=0 images=1 vision_leases=1")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"protocol_fixture.py"
            p.write_text(fake)
            real=server.subprocess.Popen
            with mock.patch.object(server.subprocess,"Popen",lambda cmd, **kw: real([sys.executable,str(p),*cmd[1:]],**kw)):
                e=server.StrataEngine("strata-nemochonk",["--serve-slots","4"])
            try:
                self.assertEqual(e.batch,4)
                self.assertEqual(e.dsv41_multi,4)
                self.assertEqual(e.info.get("images"),1)
                self.assertIn(" image=", e.sampling_keys({"strata_hy4_images":["test.png"]},nemochonk=True))
                a,b,c,d=[threading.Event() for _ in range(4)]
                cases=[(a,b"ONE",12),(b,b"TWO",12),(c,b"THREE",2),(d,b"FOUR",1)]
                result={}
                gate=threading.Barrier(4)
                def run(cancel, prompt, n):
                    gate.wait()
                    result[prompt]=([t for t in e.generate(list(prompt), n, {}, cancel) if t is not None], cancel._strata_rid_last)
                threads=[threading.Thread(target=run,args=x) for x in cases]
                for t in threads:t.start()
                for t in threads:t.join(10)
                self.assertFalse(any(t.is_alive() for t in threads))
                self.assertEqual(result[b"ONE"][0][:5],list(b"alpha"))
                self.assertEqual(result[b"TWO"][0][:4],list(b"beta"))
                self.assertEqual(result[b"THREE"][1]["generated"],2)
                self.assertEqual(result[b"FOUR"][1]["generated"],1)
                self.assertEqual(result[b"THREE"][1]["prompt_tokens"],5)
                self.assertEqual(result[b"FOUR"][1]["prompt_tokens"],4)
                cancel=threading.Event()
                g=e.generate(list(b"ONE"),12,{},cancel)
                while next(g) is None: pass
                g.close()
                self.assertIsNotNone(cancel._strata_rid_last)
                self.assertEqual([t for t in e.generate(list(b"TWO"),4,{},threading.Event()) if t is not None],list(b"beta"))
            finally:
                e.close()

if __name__=="__main__":unittest.main()
