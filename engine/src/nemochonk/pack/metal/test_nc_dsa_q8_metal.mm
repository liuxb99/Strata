// Standalone small native Metal acceptance fixture. Never invoked by build;
// requires explicit operator execution, no model loading, no production service.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "nc_dsa_q8_host.hpp"
#include "nc_dsa_q4_msl.hpp"
#include <cstdio>
#include <vector>
#include <array>
#include <string>
using namespace strata::nemochonk::metal_dsa_q8;
static constexpr unsigned rows=2050, D=256, heads=16;
int main() { @autoreleasepool {
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); if(!dev)return 2;
    id<MTLCommandQueue> queue=[dev newCommandQueue]; if(!queue)return 2;
    NSError* err=nil; MTLCompileOptions* opt=[[MTLCompileOptions alloc]init];opt.fastMathEnabled=NO;opt.preprocessorMacros=@{@"NC_DSA_Q8":@1};
    id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_dsa_q4_msl] options:opt error:&err];
    if(!lib){fprintf(stderr,"MSL %s\n",[[err localizedDescription] UTF8String]);return 2;}
    auto ps=[&](const char* n){return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:n]] error:&err];};
    auto write=ps("nc_q8_dsa_kv_write"), attn=ps("nc_q8_dsa_attn"), part=ps("nc_q8_dsa_attn_part");
    if(!write||!attn||!part){fprintf(stderr,"PSO %s\n",[[err localizedDescription] UTF8String]);return 2;}
    for(auto p:{write,attn,part}) if([p threadExecutionWidth]!=32||[p staticThreadgroupMemoryLength]>[dev maxThreadgroupMemoryLength]) return 2;
    auto buf=[&](size_t bytes){return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
    auto kb=buf(rows*D*4),vb=buf(rows*D*4),ikr=buf(rows*128*4),iw=buf(128*4),ib=buf(128*4);
    auto kc=buf(rows*row_bytes),vc=buf(rows*row_bytes),ikc=buf(rows*128*2);
    auto qb=buf(heads*D*4),sel=buf(2048*4),out=buf(heads*D*4),pa=buf(32*heads*D*4),ml=buf(32*heads*2*4);
    if(!kb||!vb||!ikr||!iw||!ib||!kc||!vc||!ikc||!qb||!sel||!out||!pa||!ml)return 2;
    auto k=(float*)[kb contents],v=(float*)[vb contents],q=(float*)[qb contents];
    for(unsigned r=0;r<rows;++r)for(unsigned i=0;i<D;++i){
        k[r*D+i]=float(int((r*11+i*7)%31)-15)/16;
        v[r*D+i]=float(int((r*13+i*3)%29)-14)/16;
    }
    for(unsigned i=0;i<32;++i){k[i]=0;v[i]=0;}
    for(unsigned i=32;i<64;++i){k[i]=0.01345f*float(int(i)-48);v[i]=-0.02345f*float(int(i)-48);}
    for(unsigned i=0;i<heads*D;++i)q[i]=float(int((i*17)%31)-15)/32;
    for(unsigned i=0;i<128;++i){((float*)[iw contents])[i]=1;((float*)[ib contents])[i]=0;}
    for(unsigned i=0;i<rows*128;++i)((float*)[ikr contents])[i]=float(int(i%9)-4);
    for(unsigned i=0;i<2048;++i)((int*)[sel contents])[i]=2049-int(i);
    auto finish=[&](id<MTLCommandBuffer> cb){[cb commit];[cb waitUntilCompleted];if([cb status]!=MTLCommandBufferStatusCompleted){fprintf(stderr,"GPU %s\n",[[[cb error] localizedDescription] UTF8String]);return false;}return true;};
    // Two independent chunks, nonzero base position.
    for(unsigned pos:{0u,600u}){
        const unsigned count=pos==0?600:rows-600;
        auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:write];
        [e setBuffer:kb offset:pos*D*4 atIndex:0];[e setBuffer:vb offset:pos*D*4 atIndex:1];[e setBuffer:ikr offset:pos*128*4 atIndex:2];
        [e setBuffer:iw offset:0 atIndex:3];[e setBuffer:ib offset:0 atIndex:4];[e setBuffer:kc offset:0 atIndex:5];[e setBuffer:vc offset:0 atIndex:6];[e setBuffer:ikc offset:0 atIndex:7];
        [e setBytes:&pos length:4 atIndex:8];[e dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];if(!finish(cb))return 3;
    }
    std::vector<uint8_t> ck(rows*row_bytes),cv(ck.size());
    std::vector<float> dk(rows*D),dv(dk.size());
    for(unsigned r=0;r<rows;++r){
        if(!encode_row(k+r*D,ck.data(),rows,r)||!encode_row(v+r*D,cv.data(),rows,r))return 4;
        decode_row(ck.data(),dk.data()+r*D,rows,r);decode_row(cv.data(),dv.data()+r*D,rows,r);
    }
    size_t mismatch=0;
    for(size_t i=0;i<ck.size();++i)mismatch+=(ck[i]!=((uint8_t*)[kc contents])[i])+(cv[i]!=((uint8_t*)[vc contents])[i]);
    printf("Q8 write bytes=%zu mismatches=%zu\n",ck.size()*2,mismatch);if(mismatch)return 4;
    // Quantized reference is exact same bytes; half baseline is approximate.
    for(unsigned pos:{6u,2048u,2049u}){
        // Causal sparse selection and independent dense reference, one dot per selected row.
        for(unsigned i=0;i<2048;++i)((int*)[sel contents])[i]=int(pos)-int(i);
        const unsigned cnt=pos+1>2048?2048:pos+1;
        std::vector<float> ref(heads*D,0);
        for(unsigned h=0;h<heads;++h){
            double max=-INFINITY;std::vector<double> score(cnt);
            for(unsigned j=0;j<cnt;++j){
                unsigned r=pos+1>2048?((int*)[sel contents])[j]:j;
                if(r>pos)return 6;
                double d=0;for(unsigned a=0;a<D;++a)d+=double(q[h*D+a])*dk[r*D+a]/16;
                score[j]=d;max=std::max(max,d);
            }
            double sum=0;for(auto& w:score){w=std::exp(w-max);sum+=w;}
            for(unsigned j=0;j<cnt;++j){
                unsigned r=pos+1>2048?((int*)[sel contents])[j]:j;
                for(unsigned i=0;i<D;++i)ref[h*D+i]+=float(score[j]/sum*dv[r*D+i]);
            }
        }
        auto run=[&](bool split){
            auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];[e setComputePipelineState:split?part:attn];
            [e setBuffer:qb offset:0 atIndex:0];[e setBuffer:kc offset:0 atIndex:1];[e setBuffer:vc offset:0 atIndex:2];[e setBuffer:sel offset:0 atIndex:3];
            if(split){unsigned n=32;[e setBuffer:pa offset:0 atIndex:4];[e setBuffer:ml offset:0 atIndex:5];[e setBytes:&pos length:4 atIndex:6];[e setBytes:&n length:4 atIndex:7];[e dispatchThreadgroups:MTLSizeMake(1,32,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];}
            else{[e setBuffer:out offset:0 atIndex:4];[e setBytes:&pos length:4 atIndex:5];[e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];}
            [e endEncoding];return finish(cb);
        };
        for(bool split:{false,true}){
            if(!run(split))return 5;
            double maxerr=0;
            for(unsigned h=0;h<heads;++h)for(unsigned i=0;i<D;++i){
                float y;
                if(!split)y=((float*)[out contents])[h*D+i];
                else{auto a=(float*)[pa contents],m=(float*)[ml contents];double max=-INFINITY,sum=0,z=0;
                    for(unsigned s=0;s<32;++s)max=std::max(max,double(m[(s*heads+h)*2]));
                    for(unsigned s=0;s<32;++s){size_t base=s*heads+h;if(m[base*2+1]<=0)continue;double w=std::exp(m[base*2]-max);sum+=w*m[base*2+1];z+=w*a[base*D+i];}y=float(z/sum);}
                const float expected=ref[h*D+i];if(!std::isfinite(y)||!std::isfinite(expected))return 6;
                maxerr=std::max(maxerr,std::abs(double(y)-expected));
            }
            printf("Q8 attention pos=%u split=%d max_abs_vs_quantized_ref=%.9g\n",pos,split,maxerr);
            if(maxerr>2e-5)return 6;
        }
    }
    puts("PASS isolated Q8 bytes + dense/sparse attention, NOT model acceptance");return 0;
}}
