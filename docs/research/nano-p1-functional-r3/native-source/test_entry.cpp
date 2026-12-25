#include "nc_prefill_active_entry.hpp"
#include "nc_slot_rid.hpp"
#include <cassert>
#include <iostream>
using namespace ncprefill;
int main(){unsigned n=0;
#define CHECK(x) do{assert(x);++n;}while(0)
 std::vector<std::string> a{"--p1-active-probe","4","--model","/models/Nano-00001-of-00002.gguf","--metallib","/engine/nc_kernels.metallib","--spec-pack","/models/nano.strata","--mmproj","/models/mmproj-q8.gguf","--ctx","262144","--kv","q4_0","--slot-cap-gib","85","--draft-k","1","--vision-budget-mib","2048"};
 for(auto banks:{"1","2","4"}){a[1]=banks;auto p=parse_active_probe(a);CHECK(p&&p->files.banks==unsigned(banks[0]-'0'));CHECK(p->mmproj==a[9]);}
 for(unsigned j=0;j<a.size();j+=2){auto b=a;b[j]="--serve";CHECK(!parse_active_probe(b));b=a;b.erase(b.begin()+j,b.begin()+j+2);CHECK(!parse_active_probe(b));}
 for(unsigned j=0;j<a.size();j+=2){auto b=a;b[j+1]="";CHECK(!parse_active_probe(b));}
 for(auto flag:{"--serve","--p1-static-probe","--no-spec","--prompts","--r8-runtime-msl","--bench","--eos","--help"}){auto b=a;b.push_back(flag);CHECK(!parse_active_probe(b));}
 for(auto banks:{"0","3","8","-1","04"}){auto b=a;b[1]=banks;CHECK(!parse_active_probe(b));}
 for(auto [i,v]:std::vector<std::pair<unsigned,std::string>>{{3,"/wrong.gguf"},{5,"local.file"},{7,"/wrong.gguf"},{9,"/wrong.strata"},{11,"32768"},{13,"fp16"},{15,"86"},{17,"2"},{19,"1024"}}){auto b=a;b[i]=v;CHECK(!parse_active_probe(b));}
 ProbeMap e{{"NC_MAP_RO","1"},{"NC_REPACK","0"},{"NC_TMAX","2048"},{"NC_MXFP4_EXACT_CHUNKS","1"},{"NC_MXFP4_TRUNK_SRC_RELEASE","1"},{"NC_MXFP4_RESIDENCY_AUDIT","1"},{"NC_MXFP4_METAL_SOURCE","/src/native.metal"},{"NC_RID_GPU_TRACE","1"},{"NC_VISION_BACKEND","cpu"},{"NC_VISION_CPU_STAGE","1"},{"NC_VISION_CPU_THREADS","4"}};
 CHECK(active_probe_environment(e));auto good=e;good["NC_DMTP_HISTORY_ROWS"]="8";CHECK(active_probe_environment(good));
 for(const auto& [k,v]:e){auto b=e;b.erase(k);CHECK(!active_probe_environment(b));b=e;b[k]="";CHECK(!active_probe_environment(b));}
 for(auto [k,v]:ProbeMap{{"NC_DMTP_HISTORY_ROWS","2"},{"NC_MTP_W","4"},{"NC_MAX_WS_GIB","100"},{"NC_SPEC_OFF","1"},{"NC_PROF","1"},{"NC_FR2","1"},{"NC_VISION_LOGITS_DIR","/tmp/output"}}){auto b=e;b[k]=v;CHECK(!active_probe_environment(b));}
 for(unsigned bits=0;bits<16;bits++)CHECK(final_text_stop_invalidates(bits&1,bits&2,bits&4,bits&8)==(bits==11));
 // Short/private final-stop route must never classify borrowed row counts.
 CHECK(!final_stop_uses_private_chunk(0));
 for(unsigned rows=1;rows<=16;rows++)CHECK(final_stop_uses_private_chunk(rows));
 for(unsigned rows=17;rows<=2048;rows++)CHECK(!final_stop_uses_private_chunk(rows));
 CHECK(!final_stop_uses_private_chunk(UINT32_MAX));
 // Actual round-robin allocation policy: same-slot replay requires exact fresh RID and slot.
 ncslot::RidTable r(4);auto original=r.claim(1);CHECK(original&&*original==0);CHECK(r.finish(*original,1));
 for(unsigned i=1;i<=3;i++){auto fill=r.claim(i+1);CHECK(fill&&*fill==i);CHECK(r.finish(*fill,i+1));}
 auto retry=r.claim(5);CHECK(retry==original);CHECK(!r.lookup(1));CHECK(!r.claim(1));CHECK(r.finish(*retry,5));
 std::cout<<"P1 active entry/STOP decision/round-robin CPU PASS "<<n<<"/"<<n<<" synthetic only\n";
}
