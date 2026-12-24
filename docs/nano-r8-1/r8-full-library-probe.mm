// Whole exact-source Metal4 runtime library compile diagnostic. No command
// queue, pipeline, dispatch, model weights or serialized offline metallib.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <sys/resource.h>
#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=4||strcmp(argv[1],"--compile-library-only")||strlen(argv[3])!=64)return 2;
 NSError*err=nil;
 NSURL* url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
 NSDictionary* attr=[[NSFileManager defaultManager] attributesOfItemAtPath:url.path error:&err];
 if(!attr||![attr[NSFileType] isEqual:NSFileTypeRegular]||[attr[NSFileSize] unsignedLongLongValue]>(1ull<<20)){std::cerr<<"source size/type gate\n";return 2;}
 auto data=[NSData dataWithContentsOfURL:url options:0 error:&err];
 if(!data||!data.length||data.length>(1ull<<20)){std::cerr<<"source read gate\n";return 2;}
 unsigned char hash[CC_SHA256_DIGEST_LENGTH];CC_SHA256(data.bytes,CC_LONG(data.length),hash);
 const char*h="0123456789abcdef";std::string actual;
 for(auto c:hash){actual.push_back(h[c>>4]);actual.push_back(h[c&15]);}
 if(actual!=argv[3]){std::cerr<<"source SHA mismatch\n";return 2;}
 auto source=[[NSString alloc]initWithData:data encoding:NSUTF8StringEncoding];if(!source){std::cerr<<"source utf8 gate\n";return 2;}
 auto device=MTLCreateSystemDefaultDevice();if(!device){std::cerr<<"no device\n";return 3;}
 auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;opts.fastMathEnabled=NO;opts.preprocessorMacros=@{};
 const auto start=std::chrono::steady_clock::now();struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);
 uint64_t metal_before=[device currentAllocatedSize];
 std::cout<<"R8_FULL_COMPILE_START source_bytes="<<data.length<<" sha256="<<actual<<" language=4.0 fast_math=0 default_macros=1 model=0 dispatch=0 metal_before="<<metal_before<<"\n"<<std::flush;
 auto lib=[device newLibraryWithSource:source options:opts error:&err];
 const auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
 if(!lib){std::cerr<<"R8_FULL_COMPILE_BLOCKED elapsed_s="<<sec<<" child_maxrss="<<after.ru_maxrss<<" metal_after="<<[device currentAllocatedSize]<<" error="<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 for(NSString*n in @[@"nc_gemv_q8_0_8",@"nc_gemv_gguf_xsv8",@"nc_multi_gemv6_gguf_xsv8",@"nc_route2_dedup_xsv8",@"nc_moe_dedup_small_xsv8",@"nc_moe_fused_dedup_xsv8_iq3xxs",@"nc_moe_fused_dedup_xsv8_iq3s",@"nc_route2_dedup",@"nc_moe_fused_dedup_iq3xxs",@"nc_moe_fused_dedup_iq3s"]){
   if(![lib newFunctionWithName:n]){std::cerr<<"missing symbol "<<[n UTF8String]<<"\n";return 3;}
 }
 auto names=[[lib functionNames] sortedArrayUsingSelector:@selector(compare:)];
 auto joined=[[names componentsJoinedByString:@"\n"] dataUsingEncoding:NSUTF8StringEncoding];
 CC_SHA256(joined.bytes,CC_LONG(joined.length),hash);std::string inv;
 for(auto c:hash){inv.push_back(h[c>>4]);inv.push_back(h[c&15]);}
 std::cout<<"PASS R8_FULL_SOURCE_RUNTIME_LIBRARY source_sha256="<<actual<<" symbols="<<names.count<<" inventory_sha256="<<inv<<" elapsed_s="<<sec<<" child_maxrss_before="<<before.ru_maxrss<<" child_maxrss_after="<<after.ru_maxrss<<" metal_before="<<metal_before<<" metal_after="<<[device currentAllocatedSize]<<" dispatch=0 model=0 offline_metallib_equivalence=NOT_VERIFIED\n";
 return 0;
}}
