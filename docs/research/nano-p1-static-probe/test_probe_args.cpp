#include "nc_prefill_probe_args.hpp"
#include <cassert>
#include <iostream>
using namespace ncprefill;
int main(){
 unsigned checks=0;
 auto check=[&](bool v){assert(v);++checks;};
 std::vector<std::string> a={"--p1-static-probe","1","--model","/m/Nano-00001-of-00002.gguf","--metallib","/b/nc_kernels.metallib","--spec-pack","/m/dmtp.strata","--ctx","262144","--kv","q4_0","--slot-cap-gib","85","--draft-k","1"};
 for(auto b:{"1","2","4"}){a[1]=b;auto v=parse_probe(a);check(v&&v->banks==unsigned(b[0]-'0'));}
 for(auto b:{"0","3","5","-1","01","2x"}){a[1]=b;check(!parse_probe(a));}a[1]="1";
 for(size_t i=0;i<a.size();++i){auto x=a;x.erase(x.begin()+i);check(!parse_probe(x));}
 for(auto k:{"--serve","--prompts","--mmproj","--out","--bench","--no-spec","--serve-slots","--p1-static-probe"}){
  auto x=a;x[14]=k;check(!parse_probe(x));
 }
 for(auto [i,v]:std::vector<std::pair<size_t,std::string>>{{3,"m.gguf"},{3,"/m/Nano-00002-of-00002.gguf"},{3,"/m/Nano.gguf"},{3,"/m/a\n-00001-of-00002.gguf"},{5,"nc_kernels.metallib"},{7,"/m/dmtp.gguf"},{9,"131072"},{11,"fp16"},{13,"84"},{13,"86"},{15,"2"}}){auto x=a;x[i]=v;check(!parse_probe(x));}
 check(probe_second_shard(a[3])=="/m/Nano-00002-of-00002.gguf");
 ProbeMap e={{"NC_MAP_RO","1"},{"NC_REPACK","0"},{"NC_TMAX","2048"},{"NC_MXFP4_EXACT_CHUNKS","1"},{"NC_MXFP4_TRUNK_SRC_RELEASE","1"},{"NC_MXFP4_RESIDENCY_AUDIT","1"},{"NC_MXFP4_METAL_SOURCE","/src/kernels.metal"}};
 check(probe_environment(e));for(auto [k,v]:e){auto x=e;x.erase(k);check(!probe_environment(x));x=e;x[k]="";check(!probe_environment(x));}
 for(auto h:{"2","4","0","","08","8x"}){auto x=e;x["NC_DMTP_HISTORY_ROWS"]=h;check(!probe_environment(x));}
 e["NC_DMTP_HISTORY_ROWS"]="8";check(probe_environment(e));
 for(auto k:{"NC_RID_GPU_TRACE","NC_VISION_BACKEND","NC_VISION_CPU_STAGE","NC_MTP_FORCE","NC_MAX_WS_GIB","NC_SKIP","NC_R8_XSV_NT8","NC_TMAX_OTHER"}){auto x=e;x[k]="1";check(!probe_environment(x));}
 std::cout<<"CPU probe argument/environment PASS "<<checks<<"/"<<checks<<"\n";
}
