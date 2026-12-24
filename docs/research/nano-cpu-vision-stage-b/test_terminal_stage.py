"""Run actual patched terminal method against a synthetic native pipe. No model/GPU."""
import ast,queue,threading,time,re,types
from pathlib import Path
tree=ast.parse(Path('terminal/serve/server.py').read_text())
method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_generate_dsv41_multi')
class E(Exception):pass
class EngineDied(E):pass
class EngineClosing(E):pass
class VisionProgressTimeout(E):pass
class QueueWaitExpired(E):pass
class EngineSilent(E):pass
class EngineNonFinite(E):pass
ns=dict(globals(),bias_api=types.SimpleNamespace(validate_request=lambda *a:None),refuse_for_split=lambda *a:None,PP_CHUNK_MAX=2048,PP_FLOOR_TOK_S=1,PP_SLACK=2,ENGINE_STALL_S=0)
exec(compile(ast.Module(body=[method],type_ignores=[]),'<actual-terminal-method>','exec'),ns)
class Engine:
    _generate_dsv41_multi=ns['_generate_dsv41_multi']
    def __init__(self,case):
        self.info={'vision_cpu_stage':1};self.gen=1;self.batch=4
        self.slot_busy=[True]*4;self.slot_claims=set(range(4));self.slot_live=[{'text':i} for i in range(4)]
        self.slot_used=[0.0]*4;self.slot_held=[[] for _ in range(4)];self.slot_q=[queue.Queue() for _ in range(4)]
        self.wlock=threading.Lock();self.slot_cv=threading.Condition();self.slot_releasing=set();self._dsv41_rids={};self._dsv41_cpu_pending={};self._dsv41_cpu_stage_pending=set()
        self.case=case;self.proc=types.SimpleNamespace(pid=123);self.can_stop=True;self.silence_s=10;self.picture_allow_s=10;self.sent=[];self.gen_seen=threading.Event();self.ready_seen=threading.Event()
    def alive(self):return True
    def sampling_keys(self,*a,**k):return ' image=test.png'
    def _send_for(self,born,line):
        assert born==self.gen;self.sent.append(line)
        if line.startswith('GEN '):
            rid=int(re.search(r'rid=(\d+)',line)[1]);self.rid=rid
            if rid in self._dsv41_cpu_pending:
                q=self._dsv41_cpu_pending[rid];assert all(self.slot_busy);q.put(f'VSTAGE {rid} encoding 0\n')
                if self.case!='active-cancel':
                    q.put(f'VSTAGE {rid} released 100\n');q.put(f'VSTAGE {rid} ready 100\n')
            else:
                q=self.slot_q[self._dsv41_rids[rid]]
                q.put(f'PP {rid} 1 1 1 1\n');q.put(f'T {rid} 42\n');q.put(f'DONE {rid} 1 1 1 1 stop 0 0 0\n')
            self.gen_seen.set()
        elif line.startswith('VCONT '):
            rid=int(line.split()[1]);q=self._dsv41_cpu_pending[rid]
            if self.case=='handoff-denied':q.put(f'VSTAGE {rid} handoff_wait 0\n')
            else:
                q.put(f'VSTAGE {rid} handoff 0\n');q.put(f'PP {rid} 1 1 1 1\n');q.put(f'T {rid} 42\n');q.put(f'DONE {rid} 1 1 1 1 stop 0 0 0\n')
        elif line.startswith('STOP '):
            rid=int(line.split()[1]);self._dsv41_cpu_pending[rid].put(f'DONE {rid} 0 0 0 0 stopped 0 0 0\n')
    def _parse_done(self,line):return {'finish':line.split()[5]}
    def _raise_if_closed_under(self,*a):pass
    def _raise_if_fatal_gpu(self,*a):pass
    def _end_out_of_step(self,*a):raise AssertionError('unexpected shared recovery')
    DRAIN_TIMEOUT_S=1
def run(case,release_text=False,stage=True):
    e=Engine(case);cancel=threading.Event();cancel._strata_request_id='test';cancel._strata_queue_deadline=time.monotonic()+3
    out=[];errors=[];released=threading.Event()
    if not stage:
        e.info={};e.slot_busy[0]=False;e.slot_claims.discard(0);e.slot_live[0]=None
    def worker():
        try:out.extend(e._generate_dsv41_multi([10],1,{},cancel,vision_release=released.set if stage else None,vision_gen=1,vision_queue_id='test'))
        except Exception as ex:errors.append(ex)
    t=threading.Thread(target=worker);t.start();assert e.gen_seen.wait(1),errors
    if stage:
        assert all(e.slot_busy),'CPU stage falsely claimed/released one of four text slots'
        if case=='active-cancel':cancel.set()
        else:
            assert released.wait(1)
            assert all(e.slot_busy) and not any(x.startswith('VCONT') for x in e.sent)
            if release_text:
                with e.slot_cv:e.slot_busy[1]=False;e.slot_claims.discard(1);e.slot_live[1]=None;e.slot_cv.notify_all()
            else:cancel.set()
    t.join(4);assert not t.is_alive();assert not e._dsv41_cpu_pending and not e._dsv41_cpu_stage_pending
    if case=='success':
        assert not errors and 42 in out and any(x.startswith('VCONT') for x in e.sent)
    elif case=='handoff-denied':
        assert len(errors)==1 and isinstance(errors[0],VisionProgressTimeout)
        assert any(x.startswith('STOP') for x in e.sent) and sum(x.startswith('VCONT') for x in e.sent)==1
    elif case=='legacy':assert not errors and 42 in out
    else:assert not errors and any(x.startswith('STOP') for x in e.sent)
    if stage:
        assert e.slot_busy==([True,False,True,True] if release_text else [True]*4)
for args in [('success',True,True),('active-cancel',False,True),('ready-cancel',False,True),('handoff-denied',True,True),('legacy',False,False)]:run(*args)
import collections,uuid
outer=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='generate_dsv41_multi')
ns.update(collections=collections,uuid=uuid)
exec(compile(ast.Module(body=[outer],type_ignores=[]),'<actual-outer-queue>','exec'),ns)
class FIFO:
    generate_dsv41_multi=ns['generate_dsv41_multi']
    def __init__(self):
        self.info={'vision_cpu_stage':1};self.gen=1;self.nano_rid_requested=4
        self.slot_cv=threading.Condition();self._dsv41_cpu_stage_pending={10,11}
        self.started=[]
    def alive(self):return True
    def _generate_dsv41_multi(self,*a,**k):
        with self.slot_cv:
            self.started.append(k['vision_queue_id'])
            self._dsv41_cpu_stage_pending.add(12 if k['vision_queue_id']=='first' else 13)
        k['vision_release']();yield 42
f=FIFO();out=[]
def outer_job(name):
    c=threading.Event();c._strata_request_id=name;c._strata_queue_deadline=time.monotonic()+3
    out.extend(f.generate_dsv41_multi([10],1,{'strata_hy4_images':['a']},c))
t1=threading.Thread(target=outer_job,args=('first',));t1.start();time.sleep(.05)
t2=threading.Thread(target=outer_job,args=('second',));t2.start();time.sleep(.05);assert not f.started
with f.slot_cv:f._dsv41_cpu_stage_pending.discard(10);f.slot_cv.notify_all()
t1.join(2);time.sleep(.1);assert f.started==['first'] and t2.is_alive()
with f.slot_cv:f._dsv41_cpu_stage_pending.discard(11);f.slot_cv.notify_all()
t2.join(2);assert f.started==['first','second'] and out==[42,42]
print('PASS actual outer queue preserves FIFO while 2 native stage reservations full')
print('PASS actual terminal coroutine: 4 occupied during CPU stage; ready/VCONT; active & ready cancel drains pending without fake slot; denied handoff fail-closed; legacy text')
