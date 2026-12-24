#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include "nc_r81_f1_multi_plan.hpp"
using U=uint32_t;
struct Job{U lo,hi,rows,K,code,xsel,yoff,ldy,tile0,pad0,pad1,pad2;};
struct Params{U njobs,M,ldx0,ldx1;Job jobs[6];};
static_assert(sizeof(Job)==48&&sizeof(Params)==304);
void req(bool ok,const char* why){if(!ok){fprintf(stderr,"FAIL %s\n",why);std::exit(1);}}
std::string sha(NSData* d){unsigned char dig[32];CC_SHA256(d.bytes,(CC_LONG)d.length,dig);std::string a;for(auto c:dig){a+="0123456789abcdef"[c>>4];a+="0123456789abcdef"[c&15];}return a;}
int main(int argc,char**argv){@autoreleasepool{
    constexpr const char* pin="ff1663fb5a861134fd4235944c3b8cb0b4b0b5b35dcd7f6a517fd6f5b33290e8";
    if(argc!=4||strcmp(argv[1],"--run-k0-f1-width-only")||strcmp(argv[3],pin))return 2;
    NSError*err=nil;auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
    auto attrs=[[NSFileManager defaultManager]attributesOfItemAtPath:url.path error:&err];
    req(attrs&&[attrs[NSFileType]isEqual:NSFileTypeRegular]&&[attrs[NSFileSize]unsignedLongLongValue]<=(1u<<20),"source type/size");
    auto data=[NSData dataWithContentsOfURL:url options:0 error:&err];req(data&&data.length<=(1u<<20)&&sha(data)==pin,"source SHA");
    auto src=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];req(src!=nil,"source UTF8");
    auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
    auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;opt.preprocessorMacros=@{};
    auto lib=[dev newLibraryWithSource:src options:opt error:&err];if(!lib){fprintf(stderr,"BLOCKED MSL %s\n",err.localizedDescription.UTF8String);return 3;}
    auto pso=[&](NSString*n){auto f=[lib newFunctionWithName:n];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&err];req(p!=nil&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"pipeline");return p;};
    std::array<id<MTLComputePipelineState>,8> generic{},dedicated{};
    for(U m=1;m<=8;m++){
        generic[m-1]=pso(m==8?@"nc_multi_gemv6_gguf_xsv8":[NSString stringWithFormat:@"nc_multi_gemv6_gguf_k0_%u",m]);
        dedicated[m-1]=pso([NSString stringWithFormat:@"nc_multi_gemv6_q8_k0_%u",m]);
    }
    auto q=[dev newCommandQueue];req(q!=nil,"queue");
    auto alloc=[&](size_t n){req(n&&n<4u*1024*1024,"buffer cap");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil&&b.length==n,"buffer");return b;};
    constexpr U guard=64,T=8,ld0=512,ld1=768,yst=128;
    auto x0=alloc(guard+T*ld0*4+guard),x1=alloc(guard+T*ld1*4+guard);
    auto w=alloc(128*1024),e8=alloc(64*1024),a=alloc(guard+T*yst*4+guard),b=alloc(guard+T*yst*4+guard);
    memset(e8.contents,0,e8.length); // Q8 path never uses tables.
    // Synthetic signed quant values, non-dyadic activations and varied binary16 scales.
    const uint16_t scales[]={0x1bcd,0x1f37,0x23ad,0x9dfa};
    for(auto x:{x0,x1})memset(x.contents,0xA7,x.length);
    for(U t=0;t<T;t++)for(U i=0;i<ld0;i++)((float*)((uint8_t*)x0.contents+guard))[t*ld0+i]=float(int((t*19+i*37)%103)-51)*.0137f;
    for(U t=0;t<T;t++)for(U i=0;i<ld1;i++)((float*)((uint8_t*)x1.contents+guard))[t*ld1+i]=float(int((t*29+i*17)%89)-44)*.0191f;
    // 1/2/4/6 jobs, both buffers, odd output tails, noncontiguous y.
    unsigned cases=0;uint64_t words=0;
    const U rows[6]={9,8,3,17,1,7};
    for(U nj:{1u,2u,4u,6u})for(U M=1;M<=T;M++){
        Params p{};p.njobs=nj;p.M=M;p.ldx0=ld0;p.ldx1=ld1;
        std::array<r81f1::Job,6> desc{};
        uint64_t wo=64;U yo=0,tiles=0;
        memset(w.contents,0xA7,w.length);
        for(U j=0;j<nj;j++){
            U K=j%2?768:512,r=rows[j],rb=K/32*34;
            desc[j]={wo,r,K,40,j%2,yo,yst,0};
            p.jobs[j]={U(wo),U(wo>>32),r,K,40,j%2,yo,yst,tiles,0,0,0};
            req(wo+uint64_t(r)*rb<=w.length,"weight extent");
            for(U row=0;row<r;row++)for(U blk=0;blk<K/32;blk++){
                uint8_t*raw=(uint8_t*)w.contents+wo+uint64_t(row)*rb+blk*34;
                auto d=scales[(j+row+blk)%4];memcpy(raw,&d,2);
                for(U k=0;k<32;k++){int8_t v=int8_t(int((j*13+row*31+blk*17+k*19)%251)-125);memcpy(raw+2+k,&v,1);}
            }
            wo+=uint64_t(r)*rb+64;yo+=r+3;tiles+=(r+7)/8;
        }
        const r81f1::Buffers bu{w.length,x0.length,x1.length-guard,a.length,guard,guard,ld0,ld1,false};
        auto plan=r81f1::plan(std::span<const r81f1::Job>(desc.data(),nj),M,bu);req(plan&&plan->tiles==tiles,"host plan");
        memset(a.contents,0xA7,a.length);memset(b.contents,0xA7,b.length);
        const auto w_pin=sha([NSData dataWithBytes:w.contents length:w.length]);
        for(U arm=0;arm<2;arm++){
            auto cb=[q commandBuffer];req(cb!=nil,"CB");auto e=[cb computeCommandEncoder];req(e!=nil,"encoder");
            [e setComputePipelineState:(arm?dedicated[M-1]:generic[M-1])];
            [e setBuffer:w offset:0 atIndex:0];[e setBuffer:x0 offset:guard atIndex:1];[e setBuffer:x1 offset:guard atIndex:2];
            [e setBuffer:(arm?b:a) offset:guard atIndex:3];[e setBytes:&p length:sizeof(p) atIndex:4];[e setBuffer:e8 offset:0 atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(tiles,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];[e endEncoding];[cb commit];[cb waitUntilCompleted];
            req(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"known completed fence");
        }
        req(!memcmp(a.contents,b.contents,a.length),"generic vs dedicated bitwise");
        req(sha([NSData dataWithBytes:w.contents length:w.length])==w_pin,"weight unchanged");
        auto out=(const uint8_t*)a.contents;
        for(U i=0;i<a.length/4;i++){
            bool written=false;U value=0;memcpy(&value,out+i*4,4);
            if(i>=guard/4&&i<guard/4+T*yst){U pos=i-guard/4,t=pos/yst,row=pos%yst;
                for(U j=0;j<nj;j++)if(t<M&&row>=p.jobs[j].yoff&&row<p.jobs[j].yoff+p.jobs[j].rows)written=true;}
            if(written){float v;memcpy(&v,&value,4);req(std::isfinite(v)&&value!=0xA7A7A7A7u,"finite active");}
            else req(value==0xA7A7A7A7u,"unchanged inactive/guard");
            ++words;
        }
        printf("K0_F1_CASE jobs=%u M=%u tiles=%u exact=1 guards=1 weights_unchanged=1\n",nj,M,tiles);++cases;
    }
    printf("PASS K0 F1 exact-width native synthetic cases=%u words=%llu no_model=1 timing=NOT_MEASURED\n",cases,(unsigned long long)words);
    return 0;
}}
