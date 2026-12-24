// Isolated native Metal fixture ONLY; no model, service, or engine imports.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include "grid_contract.hpp"
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using U=uint32_t;
struct Params{U T,Ucount,rows,R,shared,error;};
static_assert(sizeof(Params)==24);
static_assert(sizeof(MTLDispatchThreadgroupsIndirectArguments)==sizeof(grid::Args));
static_assert(alignof(MTLDispatchThreadgroupsIndirectArguments)<=4);
static void req(bool ok,const char *why){if(!ok){fprintf(stderr,"FAIL %s\n",why);std::exit(1);}}
static auto bytes_sha(NSData* data){
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.bytes,(CC_LONG)data.length,digest);
    std::string out;for(auto c:digest){out+="0123456789abcdef"[c>>4];out+="0123456789abcdef"[c&15];}return out;
}
int main(int argc,char**argv){@autoreleasepool{
    constexpr char pin[]="e261d1b9dea352dd565e48036524ee8b8b7810a6cfc66937d206c4804ffcb77d";
    if(argc!=4||strcmp(argv[1],"--run-grid-only")||strcmp(argv[3],pin)){fprintf(stderr,"Scoped fixture invocation only\n");return 2;}
    NSError* error=nil;
    auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
    auto attrs=[[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:&error];
    req(attrs&&[attrs[NSFileType] isEqual:NSFileTypeRegular]&&[attrs[NSFileSize] unsignedLongLongValue]<=16384,"source type/size");
    auto data=[NSData dataWithContentsOfURL:url options:0 error:&error];
    req(data&&data.length<=16384&&bytes_sha(data)==pin,"source hash");
    auto source=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];req(source!=nil,"source UTF8");
    auto dev=MTLCreateSystemDefaultDevice();req(dev!=nil,"device");
    auto opt=[MTLCompileOptions new];opt.languageVersion=MTLLanguageVersion4_0;opt.fastMathEnabled=NO;
    auto lib=[dev newLibraryWithSource:source options:opt error:&error];
    if(!lib){fprintf(stderr,"BLOCKED MSL %s\n",error.localizedDescription.UTF8String);return 3;}
    auto pso=[&](NSString* name){auto f=[lib newFunctionWithName:name];req(f!=nil,"function");auto p=[dev newComputePipelineStateWithFunction:f error:&error];req(p!=nil&&p.threadExecutionWidth==32&&p.maxTotalThreadsPerThreadgroup>=128,"pipeline");return p;};
    auto prep=pso(@"fixture_prepare"),writer=pso(@"fixture_write");
    auto q=[dev newCommandQueue];req(q!=nil,"queue");
    constexpr U sentinel=0xdeadbeefu,guard=64,maxr=80*4096,maxs=4096;
    size_t allocated=0;
    auto alloc=[&](size_t n){req(n>0&&n<=2u*1024*1024,"buffer cap");auto b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared|MTLResourceHazardTrackingModeTracked];req(b!=nil&&b.length==n,"buffer length");allocated+=b.length;return b;};
    auto meta=alloc(32),indirectArgs=alloc(32);
    auto dr=alloc((maxr+guard)*sizeof(U)),ir=alloc((maxr+guard)*sizeof(U));
    auto ds=alloc((maxs+guard)*sizeof(U)),is=alloc((maxs+guard)*sizeof(U));
    req(allocated<3u*1024*1024,"total allocation");
    auto fill=[&](id<MTLBuffer> b){auto v=(U*)b.contents;std::fill(v,v+b.length/sizeof(U),sentinel);};
    unsigned cases=0;size_t cells=0;
    auto run=[&](Params p,U off){
        // Two disjoint argument slots at aligned offsets 0/16; use alternating
        // slots in successive CB, guard untouched words and exact args.
        req(off==0||off==16,"arg offset");
        auto valid=grid::plan(p.T,p.Ucount,{p.rows,p.R,p.shared},p.error!=0);
        for(auto b:{meta,indirectArgs,dr,ir,ds,is})fill(b);
        // Bounded wrong active args even if producer fails: never dispatch
        // the sentinel as grid dimensions. Expected x is 1 on error or >=96.
        auto initial=(U*)((char*)indirectArgs.contents+off);
        initial[0]=2;initial[1]=1;initial[2]=1;
        auto cb=[q commandBuffer];req(cb!=nil,"cb");
        auto e=[cb computeCommandEncoder];req(e!=nil,"serial encoder");
        req([e respondsToSelector:@selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)],"indirect selector");
        [e setComputePipelineState:prep];[e setBuffer:meta offset:off atIndex:0];[e setBuffer:indirectArgs offset:off atIndex:1];[e setBytes:&p length:sizeof(p) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        for(U kind=0;kind<2;kind++){
            [e setComputePipelineState:writer];[e setBuffer:meta offset:off atIndex:0];
            [e setBuffer:(kind?ir:dr) offset:0 atIndex:1];[e setBuffer:(kind?is:ds) offset:0 atIndex:2];
            [e setBytes:&p length:sizeof(p) atIndex:3];[e setBytes:&kind length:sizeof(kind) atIndex:4];
            if(kind)[e dispatchThreadgroupsWithIndirectBuffer:indirectArgs indirectBufferOffset:off threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            else {
                U direct=valid?p.T*10*valid->per+valid->shared:1;
                [e dispatchThreadgroups:MTLSizeMake(direct,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            }
        }
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        req(cb.status==MTLCommandBufferStatusCompleted&&!cb.error,"known completed fence");
        // All data read after completed fence, including actual GPU args.
        auto ma=(U*)meta.contents;auto aa=(U*)indirectArgs.contents;U ix=off/4;
        for(U i=0;i<meta.length/4;i++)req(ma[i]==(i==ix?(valid?p.Ucount:0):i==ix+1?(valid?0:1):sentinel),"meta/guard");
        auto expected=valid?valid->indirect:grid::inert_error;
        for(U i=0;i<indirectArgs.length/4;i++)req(aa[i]==(i==ix?expected.x:i==ix+1?1:i==ix+2?1:sentinel),"indirect args/guard");
        auto compare=[&](id<MTLBuffer> a,id<MTLBuffer>b,U n,U tag){
            auto av=(U*)a.contents,bv=(U*)b.contents;
            for(U i=0;i<a.length/4;i++){U want=sentinel+(i<n?(tag+2*i):0);req(av[i]==want&&bv[i]==want,"exact output/duplicate/missing/guard");}
            cells+=2*(a.length/4);
        };
        compare(dr,ir,valid?p.Ucount*p.rows:0,0x20000001u);
        compare(ds,is,valid?p.shared:0,0x10000001u);
        printf("GRID_CASE T=%u U=%u rows=%u R=%u shared=%u error=%u arg_offset=%u actual_x=%u fence=Completed exact=1\n",p.T,p.Ucount,p.rows,p.R,p.shared,p.error,off,aa[ix]);++cases;
    };
    // 16 valid actual geometry cases across T1..8 + 12 small shared tails
    // and 8 invalid/valid interleavings; max80 explicitly tested.
    for(U T=1;T<=8;T++)for(auto s:grid::actual)run({T,(T%2?T*5:T*10),s.rows,s.R,s.share_rows,0},(cases%2)*16);
    for(auto s:grid::actual)for(U tail:{0u,1u,7u,8u,9u,s.share_rows})run({8,1,s.rows,s.R,tail,0},(cases%2)*16);
    for(auto s:grid::actual){
        run({8,0,s.rows,s.R,s.share_rows,0},16);
        run({8,80,s.rows,s.R,s.share_rows,0},0);
        run({8,81,s.rows,s.R,s.share_rows,0},16);
        run({8,20,s.rows,s.R,s.share_rows,1},0);
        run({9,80,s.rows,s.R,s.share_rows,0},16);
        run({1,1,s.rows,s.R,1,0},0);
    }
    run({8,80,UINT32_MAX,UINT32_MAX,UINT32_MAX,0},16);
    printf("PASS native synthetic tracked same-CB indirect grid cases=%u words_examined=%zu allocated_bytes=%zu no_model=1\n",cases,cells,allocated);
    return 0;
}}
