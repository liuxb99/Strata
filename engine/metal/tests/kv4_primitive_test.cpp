#include "mtl_rt.h"
#include "ref_quant.h"
#include <cmath>
#include <cstdio>
#include <algorithm>
int main(){
    constexpr int N=256,R=16;
    mtl::Context cx;
    int lib=cx.compile({"kv_q4.metal"},"#define NO_GGML_COMMON 1\n");
    auto rot=cx.pipeline(lib,"kv4_rotate"),pk=cx.pipeline(lib,"kv4_pack"),up=cx.pipeline(lib,"kv4_unpack");
    auto a=cx.alloc(R*N*4),b=cx.alloc(R*N*4),c=cx.alloc(R*N*4),q=cx.alloc(R*144),u=cx.alloc(R*N*4);
    for(int i=0;i<R*N;i++)a.as<float>()[i]=i<N?0.0f:std::sin(i*0.137f)+0.3f*std::cos(i*0.71f);
    auto run=[&](mtl::Pipeline& p,mtl::Buffer& x,mtl::Buffer& y,int groups,int threads){mtl::Dispatch d;d.p=&p;d.args={mtl::Arg::B(x),mtl::Arg::B(y)};d.grid[0]=groups;d.tg[0]=threads;cx.run({d});};
    run(rot,a,b,R,256);run(rot,b,c,R,256);run(pk,b,q,R*8,32);run(up,q,u,R*8,32);
    double err=0, se=0,sr=0;int mismatch=0;
    for(int i=0;i<R*N;i++)err=std::max(err,double(std::abs(a.as<float>()[i]-c.as<float>()[i])));
    for(int r=0;r<R*8;r++){auto x=b.as<float>()+r*32;float m=x[0];for(int i=1;i<32;i++)if(std::abs(x[i])>std::abs(m)||(std::abs(x[i])==std::abs(m)&&x[i]>m))m=x[i];float d=m/-8,inv=d!=0?1/d:0;for(int i=0;i<32;i++){int code=std::clamp(int(x[i]*inv+8.5f),0,15);auto z=q.as<unsigned char>()[r*18+2+i%16];if(code!=int(i<16?z&15:z>>4))mismatch++;double delta=u.as<float>()[r*32+i]-x[i];se+=delta*delta;sr+=x[i]*x[i];}}
    printf("device=%s inverse_max_error=%.8g code_mismatches=%d quant_rel_l2=%.6f packed_bytes=%zu\n",cx.device_name().c_str(),err,mismatch,sqrt(se/sr),q.bytes);
    return err<1e-5&&mismatch==0&&sqrt(se/sr)<0.2?0:1;
}
