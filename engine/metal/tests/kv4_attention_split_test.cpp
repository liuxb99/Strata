#include "mtl_rt.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <vector>
int main(){
 constexpr int N=256,R=4096,Q=24; constexpr unsigned C=2051;
 mtl::Context cx;int lib=cx.compile({"kv_q4.metal"},"#define NO_GGML_COMMON 1\n");
 auto pk=cx.pipeline(lib,"kv4_pack"),up=cx.pipeline(lib,"kv4_unpack"),at=cx.pipeline(lib,"kv4_attn_ref");
 auto k=cx.alloc(R*N*4),v=cx.alloc(R*N*4),q=cx.alloc(Q*N*4),kb=cx.alloc(R*144),vb=cx.alloc(R*144),kd=cx.alloc(R*N*4),vd=cx.alloc(R*N*4),ids=cx.alloc(C*4),o=cx.alloc(Q*N*4);
 for(int i=0;i<R*N;i++){k.as<float>()[i]=sin(i*.137)+.3*cos(i*.321);v.as<float>()[i]=cos(i*.087)+.4*sin(i*.421);}
 for(int i=0;i<Q*N;i++)q.as<float>()[i]=sin(i*.213)+.6*cos(i*.089);
 for(unsigned i=0;i<C;i++)ids.as<unsigned>()[i]=(i*37)%R;
 auto run=[&](mtl::Pipeline& p,mtl::Buffer& x,mtl::Buffer& y){mtl::Dispatch d;d.p=&p;d.args={mtl::Arg::B(x),mtl::Arg::B(y)};d.grid[0]=R*8;d.tg[0]=32;cx.run({d});};
 run(pk,k,kb);run(pk,v,vb);run(up,kb,kd);run(up,vb,vd);
 mtl::Dispatch d;d.p=&at;d.args={mtl::Arg::B(q),mtl::Arg::B(kb),mtl::Arg::B(vb),mtl::Arg::B(ids),mtl::Arg::B(o),mtl::Arg::V(C)};d.grid[0]=Q;d.tg[0]=256;cx.run({d}); double base=cx.run({d},5); auto fast=cx.pipeline(lib,"kv4_attn_simd"); d.p=&fast; cx.run({d}); double opt=cx.run({d},5); printf("reference_gpu_time=%g simd_gpu_time=%g ratio=%g\n",base,opt,base/opt);
 constexpr unsigned chunks=(C+63)/64;
 auto part=cx.alloc(Q*chunks*258*4); auto split=cx.pipeline(lib,"kv4_attn_split"),merge=cx.pipeline(lib,"kv4_attn_merge");
 auto ds=d;ds.p=&split;ds.args[4]=mtl::Arg::B(part);ds.grid[1]=chunks;
 mtl::Dispatch dm;dm.p=&merge;dm.args={mtl::Arg::B(part),mtl::Arg::B(o),mtl::Arg::V(chunks)};dm.grid[0]=Q;dm.tg[0]=256;
 cx.run({ds,dm},1,false,true);double sp=cx.run({ds,dm},5,false,true);printf("split_merge_gpu_time=%g simd_speedup=%g scratch_bytes=%zu\n",sp,opt/sp,part.bytes);
 double maxerr=0,se=0,sr=0;
 for(int r=0;r<Q;r++){std::vector<double>s(C);for(unsigned t=0;t<C;t++){auto cell=ids.as<unsigned>()[t];for(int j=0;j<N;j++)s[t]+=q.as<float>()[r*N+j]*kd.as<float>()[cell*N+j]/16.;}double m=*std::max_element(s.begin(),s.end()),z=0;for(auto& x:s){x=exp(x-m);z+=x;}for(int j=0;j<N;j++){double ref=0;for(unsigned t=0;t<C;t++)ref+=s[t]/z*vd.as<float>()[ids.as<unsigned>()[t]*N+j];double e=o.as<float>()[r*N+j]-ref;if(!std::isfinite(e))return 2;maxerr=std::max(maxerr,std::abs(e));se+=e*e;sr+=ref*ref;}}
 printf("device=%s sparse_cells=%u queries=%d max_error=%.9g rel_l2=%.9g packed_kv_bytes=%zu\n",cx.device_name().c_str(),C,Q,maxerr,sqrt(se/sr),kb.bytes+vb.bytes);
 return maxerr<1e-5?0:1;
}
