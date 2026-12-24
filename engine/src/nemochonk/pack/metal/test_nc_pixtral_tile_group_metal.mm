// Opt-in standalone fixture. Includes the production attention implementation
// directly so the exact same grouped path is tested, with no model loaded.
// Compile alongside nc_pixtral_linear.mm, execute only in a safe GPU window.
#include "nc_pixtral_forward.mm"
#include <limits>
#include <string_view>
using namespace strata::nemochonk;
int main(int argc,char** argv){
    if(argc!=2||(std::string_view(argv[1])!="--run-metal"&&std::string_view(argv[1])!="--run-metal-long")){std::fprintf(stderr,"Explicit --run-metal (257) or --run-metal-long (1025) required; GPU not run\n");return 2;}
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();if(!dev)return 2;auto queue=[dev newCommandQueue];if(!queue)return 2;
        NSError* ns_error=nil;auto opts=[[MTLCompileOptions alloc]init];opts.fastMathEnabled=NO;
        auto lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:nc_pixtral_softmax_msl] options:opts error:&ns_error];
        if(!lib)return 2;auto ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nc_pixtral_softmax"] error:&ns_error];
        if(!ps||ps.threadExecutionWidth!=32||ps.maxTotalThreadsPerThreadgroup<256||ps.staticThreadgroupMemoryLength>dev.maxThreadgroupMemoryLength)return 2;
        const unsigned n=std::string_view(argv[1])=="--run-metal-long"?1025:257;constexpr unsigned H=2048;std::vector<float> q(size_t(n)*H),k(q.size()),v(q.size());
        for(size_t i=0;i<q.size();++i){q[i]=float(int((i*17+i/13)%127)-63)/64;k[i]=float(int((i*29+i/17)%121)-60)/64;v[i]=float(int((i*31+i/19)%113)-56)/64;}
        std::vector<float> baseline,out;std::string err;NcPixtralTiming baseline_t;
        if(!attention(dev,queue,n,q,k,v,baseline,err,{},&baseline_t,ps,1)||baseline.size()!=q.size())return 3;
        const auto base_plan=nc_pixtral_tile_group_plan(n,1);
        if(!base_plan||baseline_t.commands!=16*base_plan->tile_count||baseline_t.gpu_softmax_tiles!=baseline_t.commands||baseline_t.gpu_attention_groups!=baseline_t.commands)return 3;
        for(unsigned g:{2u,4u,8u}){
            NcPixtralTiming t;if(!attention(dev,queue,n,q,k,v,out,err,{},&t,ps,g)||out.size()!=baseline.size())return 4;
            const auto plan=nc_pixtral_tile_group_plan(n,g);
            if(!plan||t.commands!=16*plan->commands_per_head||t.gpu_attention_groups!=t.commands||t.gpu_softmax_tiles!=16*plan->tile_count)return 4;
            double max_abs=0,rmse=0,dot=0,aa=0,bb=0;
            for(size_t i=0;i<out.size();++i){double a=baseline[i],b=out[i],e=a-b;max_abs=std::max(max_abs,std::abs(e));rmse+=e*e;dot+=a*b;aa+=a*a;bb+=b*b;}
            rmse=std::sqrt(rmse/out.size());const double cosine=dot/std::sqrt(aa*bb);
            std::printf("group=%u N=%u commands=%llu tiles=%llu max_abs=%.17g rmse=%.17g cos=%.17g wait_ms=%.3f GPU_ms=%.3f\n",g,n,(unsigned long long)t.commands,(unsigned long long)t.gpu_softmax_tiles,max_abs,rmse,cosine,t.wait_ms,t.gpu_ms);
            if(max_abs>2e-5||rmse>2e-6||cosine<0.99999)return 5;
        }
        // g2 contains two tiles: stop inside host encoding or after the first
        // submitted group's fence. No completed group can be published on stop.
        for(unsigned stop_call:{1u,2u,3u,4u,5u}){
            unsigned calls=0;NcPixtralTiming t;err.clear();
            if(attention(dev,queue,n,q,k,v,out,err,[&](){return ++calls==stop_call;},&t,ps,2)||err!="stopped"||t.commands!=(stop_call==5?1u:0u)||t.gpu_attention_groups!=0||t.gpu_softmax_tiles!=0)return 6;
            std::printf("cancel_call=%u commands=%llu published_groups=%llu PASS\n",stop_call,(unsigned long long)t.commands,(unsigned long long)t.gpu_attention_groups);
        }
        // Inject only the first query row in the first head; a later valid
        // tile must not clear its sticky fault. On failure no group published.
        auto badq=q;badq[0]=std::numeric_limits<float>::quiet_NaN();NcPixtralTiming bad;err.clear();
        if(attention(dev,queue,n,badq,k,v,out,err,{},&bad,ps,2)||err!="Pixtral invalid GPU attention group"||bad.commands!=1||bad.gpu_attention_groups||bad.gpu_softmax_tiles)return 7;
        puts("PASS grouped native synthetic production attention, bounds, cancellation and sticky fault; full model NOT_VERIFIED");return 0;
    }
}
