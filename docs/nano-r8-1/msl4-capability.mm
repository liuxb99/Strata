#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <iostream>
int main(int argc,char**argv){@autoreleasepool{
 if(argc!=3||strcmp(argv[1],"--compile-library-only"))return 2;
 NSError*err=nil;auto source=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[2]] encoding:NSUTF8StringEncoding error:&err];
 if(!source){std::cerr<<"source read failed\n";return 2;}
 auto device=MTLCreateSystemDefaultDevice();if(!device){std::cerr<<"no device\n";return 3;}
 auto opts=[MTLCompileOptions new];opts.languageVersion=MTLLanguageVersion4_0;opts.fastMathEnabled=NO;
 auto lib=[device newLibraryWithSource:source options:opts error:&err];
 if(!lib){std::cerr<<"BLOCKED MSL4 runtime library compile "<<[[err localizedDescription] UTF8String]<<"\n";return 3;}
 if(![lib newFunctionWithName:@"r8_msl4_capability"]){std::cerr<<"missing function\n";return 3;}
 std::cout<<"PASS MSL4 runtime header+type capability, no compute dispatch, not full metallib compile\n";
 return 0;
}}
