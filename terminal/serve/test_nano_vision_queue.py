"""CPU protocol fixture only: no real images, model or GPU."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from serve import server
from serve.test_dsv41_parallel import FAKE_DSV41

# True stdio protocol, one simulated image stage, three text slots.
# Reports released before first reply token (and checks no image overlap).
FAKE = FAKE_DSV41.replace('"--parallel"', '"--serve-slots"').replace(
    "INFO engine=0.1.91", "INFO engine=strata-nemochonk-rid-1 model_loads=1 device_row_batch=0 images=1 vision_leases=1 vision_progress=1")
FAKE = FAKE.replace('        if not a["toks"]:', '''
        if a.get("image_pending"):
            if now-a["vision_started"] < (1.5 if b"STALL" in bytes(a["ids"]) else 0.35):
                continue
            a["image_pending"]=False
            if b"LEGACY" not in bytes(a["ids"]):
                print(f"VSTAGE {rid} released 350.0",flush=True)
                note(f"RELEASE {rid}")
        if not a["toks"]:''').replace(
    '        note(f"ACTIVE {len(active)}")',
    '''        if any(t.startswith("image=") for t in f):
            if any(v.get("image_pending") for k,v in active.items() if k!=rid):
                note("BUSY_INVALID")
                print(f"ERR {rid} shared vision staging is busy; retry later",flush=True)
                print(f"DONE {rid} 0 0 0 0 error 0 0 0",flush=True)
                del active[rid]
                continue
            active[rid]["image_pending"]=True
            active[rid]["vision_started"]=time.monotonic()
            print(f"VSTAGE {rid} encoding 0.0",flush=True)
            note(f"IMAGE {rid}")
        note(f"ACTIVE {len(active)}")''')

class VisionQueue(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name)/"fixture.py";p.write_text(FAKE)
        self.log=Path(self.tmp.name)/"wire.log"
        real=server.subprocess.Popen
        with mock.patch.object(server.subprocess,"Popen",lambda cmd, **kw: real([sys.executable,str(p),*cmd[1:]],**kw)):
            self.e=server.StrataEngine("strata-nemochonk",["--serve-slots","4","--log",str(self.log)])
        self.addCleanup(self.e.close)
        self.errors=[];self.outputs={};self.threads=[]
    def run_request(self,label,image=False,cancel=None,deadline=None):
        cancel=cancel or threading.Event()
        if deadline is not None: cancel._strata_queue_deadline=time.monotonic()+deadline
        def run():
            try:
                kw={"strata_hy4_images":["fixture.jpg"]} if image else {}
                self.outputs[label]=[t for t in self.e.generate(list(label.encode()),12,kw,cancel) if t is not None]
            except Exception as ex:self.errors.append((label,ex))
        t=threading.Thread(target=run);self.threads.append(t);t.start()
        return cancel
    def wire(self):
        return self.log.read_text() if self.log.exists() else ""
    def wait(self,predicate,seconds=4):
        end=time.monotonic()+seconds
        while not predicate() and time.monotonic()<end:time.sleep(0.01)
        self.assertTrue(predicate())
    def join(self):
        for t in self.threads:t.join(6)
        self.assertFalse(any(t.is_alive() for t in self.threads))
        self.assertFalse(any(self.e.slot_busy))
        self.assertFalse(self.e._nano_vision_waiters)
        self.assertIsNone(self.e._nano_vision_owner)
        self.assertTrue(self.e.alive())
    def test_fifo_release_before_done_and_text_slots(self):
        self.run_request("ONE",True)
        self.wait(lambda:"IMAGE 1" in self.wire())
        self.run_request("TWO",True)
        self.wait(lambda:len(self.e._nano_vision_waiters)==1)
        for label in ("TE1","TE2","TE3"):self.run_request(label)
        self.wait(lambda:"ACTIVE 4" in self.wire())
        self.join()
        self.assertFalse(self.errors,self.errors)
        wire=self.wire()
        self.assertNotIn("BUSY_INVALID",wire)
        image2=next(x for x in wire.splitlines() if x.startswith("IMAGE ") and x!="IMAGE 1")
        self.assertLess(wire.index("RELEASE 1"),wire.index(image2))
        self.assertLess(wire.index(image2),wire.index("DONE 1"))
        self.assertEqual(set(self.outputs),{"ONE","TWO","TE1","TE2","TE3"})
    def test_cancel_queued_and_expired_no_native_dispatch(self):
        self.run_request("ONE",True);self.wait(lambda:"IMAGE 1" in self.wire())
        cancel=self.run_request("TWO",True)
        self.wait(lambda:len(self.e._nano_vision_waiters)==1)
        cancel.set()
        self.run_request("EXPIRED",True,deadline=0.02)
        self.run_request("NEXT",True)
        self.join()
        self.assertEqual(len([l for l in self.wire().splitlines() if l.startswith("IMAGE ")]),2)
        self.assertEqual(len(self.errors),1);self.assertEqual(self.errors[0][0],"EXPIRED")
        self.assertIsInstance(self.errors[0][1],server.QueueWaitExpired)
        self.assertEqual(self.outputs["TWO"],[])
        self.assertTrue(self.outputs["NEXT"])
    def test_legacy_engine_releases_at_done(self):
        self.run_request("LEGACY",True);self.wait(lambda:"IMAGE 1" in self.wire())
        self.run_request("TWO",True)
        self.join()
        self.assertFalse(self.errors,self.errors)
        self.assertNotIn("RELEASE 1",self.wire())
        self.assertLess(self.wire().index("DONE 1"),self.wire().index("IMAGE 2"))
    def test_vision_timeout_drains_exact_rid_not_process(self):
        # Explicit no-progress timeout on the fixture only; other requests survive.
        self.e.picture_allow_s=0
        self.e.silence_s=0.12
        with mock.patch.object(server,"ENGINE_STALL_S",0):
            self.run_request("STALL",True);self.wait(lambda:"IMAGE 1" in self.wire())
            self.run_request("TEXT")
            self.join()
        self.assertEqual(len(self.errors),1)
        self.assertEqual(self.errors[0][0],"STALL")
        self.assertIsInstance(self.errors[0][1],server.VisionProgressTimeout)
        self.assertIn("STOP 1",self.wire())
        self.assertTrue(self.outputs["TEXT"])
    def test_cancel_active_vision_preserves_text(self):
        cancel=self.run_request("ONE",True);self.wait(lambda:"IMAGE 1" in self.wire())
        self.run_request("TWO",True);self.run_request("TEXT")
        cancel.set();self.join()
        self.assertFalse(self.errors,self.errors)
        self.assertIn("STOP 1",self.wire())
        self.assertIn("DONE 1 cancel",self.wire())
        self.assertNotIn("BUSY_INVALID",self.wire())
        self.assertTrue(self.outputs["TWO"]);self.assertTrue(self.outputs["TEXT"])

if __name__=="__main__":unittest.main()
