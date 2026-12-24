// Isolated Objective-C++ adapter. Source-only on Linux. No production hook.
// Compile on approved macOS native test window with -fobjc-arc -std=c++17.
#import <Metal/Metal.h>
#include "cohort_contract.hpp"
#include <functional>
#include <string>
namespace cohort {
struct MetalRow { Row meta; id<MTLBuffer> input; id<MTLBuffer> output; };
struct GemvP { uint32_t rows,K,ldx,ldy,M,acc,code,pad; };
static_assert(sizeof(GemvP)==32);
static uintptr_t identity(id obj){return reinterpret_cast<uintptr_t>((__bridge void*)obj);}
static Fence wait_fence(id<MTLCommandBuffer> cb) {
 if(!cb)return Fence::Error;
 [cb commit];[cb waitUntilCompleted];
 if(cb.status==MTLCommandBufferStatusCompleted && !cb.error)return Fence::Complete;
 if(cb.status==MTLCommandBufferStatusError)return Fence::Error;
 return Fence::Unknown;
}
// Caller holds all participating execution-slot lifecycle locks throughout.
// It MUST mark transaction as issued once independent prefix stages advanced;
// on Invalidated reset/re-prefill every participant; on Poisoned quarantine
// entire participant buffer ownership until every fence is proven terminal.
// No token, KV, route, RNG or request-state mutation in this adapter.
// 'Committed' means pure projection outputs delivered, NOT token commit.
// Caller must still run original argmax+receipt checks and commit exactly once.
Result run_q8_projection(bool enabled,id owner,id<MTLCommandQueue> queue,id<MTLLibrary> library,id<MTLBuffer> weight,
 const std::vector<MetalRow>& selected, uint32_t q8_code,uint64_t scratch_budget,
 Transaction& transaction,const std::function<std::vector<Row>()>& live) {
 if(transaction.state!=Result::Ready)return Result::Rejected;
 std::vector<Row> meta;for(const auto&r:selected)meta.push_back(r.meta);
 const auto admitted=validate(enabled,meta,q8_code,scratch_budget);
 if(admitted!=Result::Ready)return admitted;
 if(!owner||!queue||!library||!weight||transaction.rows.size()!=meta.size())return transaction.state=Result::Invalidated;
 for(size_t i=0;i<meta.size();++i)if(!same_request(transaction.rows[i],meta[i]))return transaction.state=Result::Invalidated;
 auto w=meta[0].id;
 if(w.owner!=identity(owner)||w.weight!=identity(weight)||w.length!=weight.length||queue.device!=weight.device||library.device!=weight.device)return transaction.state=Result::Invalidated;
 for(const auto&r:selected)if(!r.input||!r.output||r.meta.input!=identity(r.input)||r.meta.output!=identity(r.output)||r.meta.inlen!=r.input.length||r.meta.outlen!=r.output.length||r.input.device!=weight.device||r.output.device!=weight.device)return transaction.state=Result::Invalidated;
 auto current=[&](){const auto l=live();if(l.size()!=meta.size())return false;for(const auto&a:meta){bool found=false;for(const auto&b:l)if(same_request(a,b)){found=true;break;}if(!found)return false;}return true;};
 if(!current())return transaction.state=Result::Invalidated;
 const NSUInteger n=meta.size(), ib=NSUInteger(w.cols)*4, ob=NSUInteger(w.rows)*4;
 id<MTLBuffer> gathered=[weight.device newBufferWithLength:n*ib options:MTLResourceStorageModePrivate];
 id<MTLBuffer> staged=[weight.device newBufferWithLength:n*ob options:MTLResourceStorageModePrivate];
 if(!gathered||!staged)return transaction.state=Result::Invalidated;
 NSString* fnname=[NSString stringWithFormat:@"nc_gemv_q8_0_%lu",(unsigned long)n];
 id<MTLFunction> fn=[library newFunctionWithName:fnname];NSError* err=nil;
 id<MTLComputePipelineState> pso=fn?[weight.device newComputePipelineStateWithFunction:fn error:&err]:nil;
 if(!pso||pso.threadExecutionWidth!=32||pso.maxTotalThreadsPerThreadgroup<128)return transaction.state=Result::Invalidated;
 id<MTLCommandBuffer> first=[queue commandBuffer];
 id<MTLBlitCommandEncoder> gather=[first blitCommandEncoder];
 if(!first||!gather)return transaction.state=Result::Invalidated;
 for(NSUInteger i=0;i<n;++i)[gather copyFromBuffer:selected[i].input sourceOffset:selected[i].meta.inoff toBuffer:gathered destinationOffset:i*ib size:ib];
 [gather endEncoding];
 id<MTLComputeCommandEncoder> enc=[first computeCommandEncoder];if(!enc)return transaction.state=Result::Invalidated;
 GemvP p{w.rows,w.cols,w.cols,w.rows,uint32_t(n),0,q8_code,0};
 [enc setComputePipelineState:pso];[enc setBuffer:weight offset:w.offset atIndex:0];[enc setBuffer:gathered offset:0 atIndex:1];[enc setBuffer:staged offset:0 atIndex:2];[enc setBytes:&p length:sizeof(p) atIndex:3];
 [enc dispatchThreadgroups:MTLSizeMake((NSUInteger(w.rows)+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
 [enc endEncoding];
 auto f=wait_fence(first);
 if(f!=Fence::Complete)return transaction.resolve(f,{});
 if(!current())return transaction.state=Result::Invalidated;
 id<MTLCommandBuffer> second=[queue commandBuffer];
 id<MTLBlitCommandEncoder> scatter=[second blitCommandEncoder];if(!second||!scatter)return transaction.state=Result::Invalidated;
 // Staging prevents partial logits exposure on first command buffer failure.
 // A second-buffer fault may partially write LOGITS, so no row commit at all.
 for(NSUInteger i=0;i<n;++i)[scatter copyFromBuffer:staged sourceOffset:i*ob toBuffer:selected[i].output destinationOffset:selected[i].meta.outoff size:ob];
 [scatter endEncoding];
 return transaction.resolve(wait_fence(second),live());
}
}
