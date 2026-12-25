"""Read-only source checks, not native compile or actual GPU proof."""
from pathlib import Path
import json,re,hashlib,subprocess
root=Path(__file__).resolve().parents[3]; p='engine/src/nemochonk/pack/metal/nc_engine.mm'
before=subprocess.check_output(['git','show','HEAD:'+p],cwd=root)
after=(root/p).read_bytes()
base=before.decode().replace('\r\n','\n'); text=after.decode().replace('\r\n','\n')
disabled=re.sub(r'^#if defined\(NC_EXPERIMENTAL_PREFILL_WORKSPACE\)\n.*?^#endif\n','',text,flags=re.M|re.S)
disabled=disabled.replace('    std::unique_ptr<Engine> make_execution_slot(std::string& err\n        ) {','    std::unique_ptr<Engine> make_execution_slot(std::string& err) {')
disabled=disabled.replace('        if (use_mps\n            ) {','        if (use_mps) {')
disabled=disabled.replace(' && golden_in.empty()\n         )) {',' && golden_in.empty())) {').replace('if (slot_cap && !slot_probe && !serve_slots\n        ) {','if (slot_cap && !slot_probe && !serve_slots) {')
assert base==disabled
assert text.count('run_p1_allocation_probe(')==2
assert text.count('build_p1_static_candidate(')==2
main=text[text.index('int main(int argc'):]; assert main.index('parse_probe(raw)') < main.index('p1_probe_files(*p1_probe)') < main.index('eng.load(model, metallib, ctx, err)')
assert main.index('eng.load_mtp(spec_pack, err)') < main.index('if(p1_probe)return run_p1_allocation_probe') < main.index('if (slot_probe) return run_slot_probe')
sub=text[text.index('static int run_p1_allocation_probe('):text.index('// micro-benchmark of one weight matrix')]
assert sub.index('MTLCommandBufferStatusCompleted') < sub.index('owner.cur_cb=nil') < sub.index('owner.p1_allocation_only=true') < sub.index('build_p1_static_candidate(')
assert '->poisoned' in sub and 'std::_Exit(5)' in sub
assert 'after_init_encoder_entries=0 physical_reclaim=NOT_VERIFIED inference=NOT_VERIFIED vision=NOT_VERIFIED' in sub
assert 'owner.p1_encoder_calls!=init_encoders' in sub and 'e.p1_encoder_calls!=0' in sub
factory=text[text.index('build_p1_static_candidate(Engine&'):text.index('// Receipts use process-local')]
for bad in ('[owner.q commandBuffer]','run_cb(','dispatchThreads','dispatchThreadgroups','computeCommandEncoder','submit_decode('): assert bad not in factory
assert 'r.global_mutable=owner.p1_retained_init' in factory
assert 'nc_mtp_proxy_pack_rows' in text and 'p1_init_staging=p1_identity(base_buf)' in text
assert 'P1_RESIDENT_OBJECT' in text and 'driver_allocated_sum=' in text
print(json.dumps({'base':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'base_sha256':hashlib.sha256(before).hexdigest(),'source_sha256':hashlib.sha256(after).hexdigest(),'disabled_source':'PASS exact normalized source; four whitespace restorations','standalone_parser_before_load':'PASS source','allocation_return_before_service':'PASS source','fenced_init_no_later_encoder':'PASS source only','complete_init_staging_inventory':'PASS source, actual native capture not verified','inference':'NOT_VERIFIED','GPU':'NOT_VERIFIED','physical_reclaim':'NOT_VERIFIED','host_compile':'NOT_VERIFIED'},indent=2))
