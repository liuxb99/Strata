#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
// Separate 8 MiB deterministic synthetic file only; never map production weights.
int main(int argc,char **argv) { @autoreleasepool {
 if(argc!=3 || (strcmp(argv[1],"private-rw")&&strcmp(argv[1],"shared-ro"))) return 2;
 const bool ro=!strcmp(argv[1],"shared-ro"); const size_t bytes=8u<<20; const uint32_t words=(uint32_t)(bytes/4);
 int fd=open(argv[2],O_RDONLY); struct stat st{}; if(fd<0||fstat(fd,&st)||size_t(st.st_size)!=bytes){perror("fixture open");return 3;}
 void *p=mmap(nullptr,bytes,ro?PROT_READ:(PROT_READ|PROT_WRITE),ro?MAP_SHARED:MAP_PRIVATE,fd,0); close(fd);
 if(p==MAP_FAILED){perror("mmap");return 4;}
 id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); if(!dev)return 5;
 NSError *err=nil; id<MTLCommandQueue> q=[dev newCommandQueue];
 id<MTLBuffer> inp=[dev newBufferWithBytesNoCopy:p length:bytes options:MTLResourceStorageModeShared deallocator:nil];
 if(!inp){puts("NOCOPY_REJECTED");return 6;}
 id<MTLBuffer> out=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
 if(!q||!out)return 7;
 MTLResidencySetDescriptor *desc=[MTLResidencySetDescriptor new];desc.initialCapacity=2;
 id<MTLResidencySet> rs=[dev newResidencySetWithDescriptor:desc error:&err];
 if(!rs){fprintf(stderr,"RESIDENCY_REJECTED %s\n",err.localizedDescription.UTF8String);return 8;}
 [rs addAllocation:inp];[rs addAllocation:out];[rs commit];[rs requestResidency];[q addResidencySet:rs];
 NSString *src=@"#include <metal_stdlib>\nusing namespace metal; kernel void verify_input(device const uint *a [[buffer(0)]], device uint *b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i] ^ 0x5a5aa5a5u; }";
 id<MTLLibrary> lib=[dev newLibraryWithSource:src options:nil error:&err];
 id<MTLFunction> f=[lib newFunctionWithName:@"verify_input"]; id<MTLComputePipelineState> ps=f?[dev newComputePipelineStateWithFunction:f error:&err]:nil;
 if(!ps){fprintf(stderr,"PIPELINE_REJECTED %s\n",err.localizedDescription.UTF8String);return 9;}
 id<MTLCommandBuffer> cb=[q commandBuffer];id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
 [e setComputePipelineState:ps];[e setBuffer:inp offset:0 atIndex:0];[e setBuffer:out offset:0 atIndex:1];
 [e dispatchThreads:MTLSizeMake(words,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];[e endEncoding];[cb commit];[cb waitUntilCompleted];
 if(cb.status!=MTLCommandBufferStatusCompleted){fprintf(stderr,"COMMAND_FAILED %s\n",cb.error.localizedDescription.UTF8String);return 10;}
 const uint32_t *a=(const uint32_t*)p,*b=(const uint32_t*)out.contents;uint64_t mismatches=0;
 for(uint32_t i=0;i<words;++i) if(b[i]!=(a[i]^0x5a5aa5a5u))++mismatches;
 printf("mode=%s bytes=%zu words=%u mismatches=%llu allocated=%llu\n",argv[1],bytes,words,(unsigned long long)mismatches,(unsigned long long)dev.currentAllocatedSize);
 [q removeResidencySet:rs];[rs endResidency];[rs removeAllAllocations];[rs commit];
 // Auto-release and process exit release buffers/mapping; no unmap while Metal still references it.
 return mismatches?11:0;
 } }
