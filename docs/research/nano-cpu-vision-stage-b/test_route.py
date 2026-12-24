import ast,queue
from pathlib import Path
s=ast.parse(Path('terminal/serve/server.py').read_text())
fun=next(n for n in ast.walk(s) if isinstance(n,ast.FunctionDef) and n.name=='_route_dsv41_multi')
ns={'btrace':lambda *a:None};exec(compile(ast.Module(body=[fun],type_ignores=[]),'<route>','exec'),ns)
route=ns['_route_dsv41_multi']
class S:pass
o=S();q=[queue.Queue() for _ in range(4)];busy=[True]*4;rids={1:0,2:1,3:2,4:3};pending={11:queue.Queue()}
assert route(o,'VSTAGE 11 ready 0',q,busy,rids,pending)
assert pending[11].get()=='VSTAGE 11 ready 0' and all(x.empty() for x in q)
assert route(o,'T 1 42',q,busy,rids,pending) and q[0].get()=='T 1 42'
assert route(o,'PP 11 1 1 0 0',q,busy,rids,pending) and pending[11].get()=='PP 11 1 1 0 0'
assert route(o,'DONE 11 0 0 0 0 stopped 0 0 0',q,busy,rids,pending) and pending[11].get().startswith('DONE')
assert route(o,'ERR native failure',q,busy,rids,pending) and all(x.get()=='ERR native failure' for x in q) and pending[11].get()=='ERR native failure'
pending.pop(11);assert route(o,'T 11 42',q,busy,rids,pending) and o.stale_frames==1
assert route(o,'T 1 43',q,busy,rids) and q[0].get()=='T 1 43'
print('PASS production terminal pending RID mailbox: ready/PP/DONE, ordinary text, broadcast error, stale drop, legacy unchanged')
