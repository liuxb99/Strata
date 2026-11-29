#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <coroutine>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <exception>
struct Loop {
 std::mutex m; std::condition_variable cv; std::deque<std::coroutine_handle<>> q;
 void post(std::coroutine_handle<> h) { {std::lock_guard l(m); q.push_back(h);} cv.notify_one(); }
 void step() { std::unique_lock l(m); cv.wait(l,[&]{return !q.empty();}); auto h=q.front(); q.pop_front(); l.unlock(); h.resume(); }
};
struct Task {
 struct promise_type {
 Task get_return_object(){return Task{std::coroutine_handle<promise_type>::from_promise(*this)};}
 std::suspend_always initial_suspend(){return {};} std::suspend_always final_suspend() noexcept{return {};}
 void return_void(){} void unhandled_exception(){std::terminate();}
 };
 std::coroutine_handle<promise_type> h;
 ~Task(){h.destroy();}
};
struct Await {
 Loop& loop; id<MTLCommandBuffer> cb;
 bool await_ready() const noexcept {return false;}
 void await_suspend(std::coroutine_handle<> h) {
   Loop* p=&loop;
   [cb addCompletedHandler:^(id<MTLCommandBuffer>){p->post(h);}];
   [cb commit];
 }
 void await_resume(){if(cb.status!=MTLCommandBufferStatusCompleted) std::abort();}
};
Task lane(Loop& l,id<MTLCommandQueue> q,id<MTLComputePipelineState> pipe,int n,int& done){
 id<MTLBuffer> buf=[q.device newBufferWithLength:4096*sizeof(unsigned) options:MTLResourceStorageModeShared];
 auto* data=(unsigned*)buf.contents; for(int k=0;k<4096;++k)data[k]=n;
 for(int i=0;i<20;++i){
  id<MTLCommandBuffer> cb=[q commandBuffer];
  id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
  [enc setComputePipelineState:pipe]; [enc setBuffer:buf offset:0 atIndex:0];
  [enc dispatchThreads:MTLSizeMake(4096,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [enc endEncoding];
  co_await Await{l,cb};
  for(int k=0;k<4096;++k) if(data[k]!=(unsigned)(n+i+1))std::abort();
  if(i==0 || i==19) std::printf("lane=%d round=%d resumed\n",n,i);
 }
 ++done;
}
int main(){@autoreleasepool{
 id<MTLDevice> d=MTLCreateSystemDefaultDevice(); if(!d)return 2;
 NSError* err=nil; id<MTLLibrary> lib=[d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void inc(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }" options:nil error:&err];
 if(!lib)return 3; id<MTLComputePipelineState> pipe=[d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inc"] error:&err]; if(!pipe)return 4;
 Loop l; int done=0;
 auto a=lane(l,[d newCommandQueue],pipe,0,done); auto b=lane(l,[d newCommandQueue],pipe,1,done);
 auto c=lane(l,[d newCommandQueue],pipe,2,done); auto e=lane(l,[d newCommandQueue],pipe,3,done);
 l.post(a.h);l.post(b.h);l.post(c.h);l.post(e.h);
 while(done<4)l.step();
 std::printf("PASS lanes=%d completions=80\n",done);
}}
