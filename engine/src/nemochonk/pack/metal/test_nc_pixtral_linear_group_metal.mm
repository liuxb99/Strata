// Private production-core fixture. No real model, no public reader, no service.
// Build only in safe CPU window. Explicit --run-metal required to touch GPU.
#include "nc_pixtral_linear.mm"
#include <limits>
#include <string_view>
using namespace strata::nemochonk;
int main(int argc,char** argv){
    if(argc!=2||(std::string_view(argv[1])!="--run-metal"&&std::string_view(argv[1])!="--run-metal-long")){std::fprintf(stderr,"Explicit --run-metal (257 cols) or --run-metal-long (1025 cols) required; GPU not run\n");return 2;}
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();if(!dev)return 2;auto queue=[dev newCommandQueue];if(!queue)return 2;
        constexpr unsigned m=7,k=64,tile=128;const unsigned n=std::string_view(argv[1])=="--run-metal-long"?1025:257;
        std::vector<float> x(m*k),w(size_t(n)*k);std::vector<uint8_t> bf(w.size()*2);
        for(unsigned i=0;i<x.size();++i)x[i]=float(int((i*19+i/11)%63)-31)/32.0f;
        for(unsigned i=0;i<w.size();++i){w[i]=float(int((i*11+i/17)%31)-15)/16.0f;uint16_t b=nc_dq::f32_to_bf16_rn(w[i]);bf[i*2]=uint8_t(b);bf[i*2+1]=uint8_t(b>>8);}
        std::vector<double> truth(size_t(m)*n);for(unsigned r=0;r<m;++r)for(unsigned c=0;c<n;++c)for(unsigned d=0;d<k;++d)truth[size_t(r)*n+c]+=double(x[r*k+d])*w[c*k+d];
        std::string err;
        for(unsigned type:{0u,30u}){
            GgufTensorInfo t{};t.dims={k,n};t.gguf_type=type;t.nbytes=uint64_t(n)*k*(type==30?2:4);
            const uint8_t* src=type==30?bf.data():reinterpret_cast<const uint8_t*>(w.data());
            const std::vector<float> sentinel{123.0f,456.0f};std::vector<float> baseline,out;
            for(unsigned group:{1u,2u,4u,8u}){
                NcPixtralLinearPlan plan;if(!nc_pixtral_linear_plan(t,m,tile,64ull<<20,plan,err,group))return 3;
                uint64_t next=0;unsigned read_count=0;
                auto read=[&](uint64_t off,void* dst,size_t bytes,std::string& e){if(off!=next||off>t.nbytes||bytes>t.nbytes-off){e="fixture invalid slice";return false;}std::memcpy(dst,src+off,bytes);next+=bytes;++read_count;return true;};
                NcPixtralTiming tm;out=sentinel;
                if(!nc_pixtral_mps_linear_tiles(plan,type,read,dev,queue,x,out,err,{},&tm,group)||out.size()!=truth.size()||next!=t.nbytes)return 3;
                auto gp=nc_pixtral_linear_group_plan(m,k,n,tile,group);if(!gp||tm.commands!=gp->commands||tm.linear_groups!=gp->commands||tm.linear_tiles!=gp->tiles||read_count!=gp->tiles)return 3;
                if(group==1)baseline=out;
                double max_abs=0,rmse=0,base_abs=0;
                for(size_t i=0;i<out.size();++i){if(!std::isfinite(out[i]))return 4;double e=double(out[i])-truth[i];max_abs=std::max(max_abs,std::abs(e));rmse+=e*e;base_abs=std::max(base_abs,std::abs(double(out[i])-baseline[i]));}
                rmse=std::sqrt(rmse/out.size());std::printf("type=%u group=%u cols=%u CB=%llu tiles=%llu max_abs_FP64=%.17g RMSE_FP64=%.17g max_abs_vs_group1=%.17g\n",type,group,n,(unsigned long long)tm.commands,(unsigned long long)tm.linear_tiles,max_abs,rmse,base_abs);
                if(max_abs>2e-5||rmse>2e-6||base_abs>2e-5)return 4;
            }
            NcPixtralLinearPlan p;if(!nc_pixtral_linear_plan(t,m,tile,64ull<<20,p,err,2))return 5;
            for(unsigned stop_at=1;stop_at<=6;++stop_at){
                unsigned calls=0;auto read=[&](uint64_t off,void* dst,size_t bytes,std::string& e){if(off>t.nbytes||bytes>t.nbytes-off){e="invalid fixture read";return false;}std::memcpy(dst,src+off,bytes);return true;};
                NcPixtralTiming tm;out=sentinel;err.clear();
                if(nc_pixtral_mps_linear_tiles(p,type,read,dev,queue,x,out,err,[&](){return ++calls==stop_at;},&tm,2)||out!=sentinel||err!="stopped"||tm.commands!=(stop_at==6?1u:0u)||tm.linear_groups!=0)return 5;
            }
            unsigned reads=0;auto fault_read=[&](uint64_t off,void* dst,size_t bytes,std::string& e){if(++reads==2){e="fixture read failure";return false;}std::memcpy(dst,src+off,bytes);return true;};
            NcPixtralTiming fault_tm;out=sentinel;err.clear();if(nc_pixtral_mps_linear_tiles(p,type,fault_read,dev,queue,x,out,err,{},&fault_tm,2)||out!=sentinel||fault_tm.commands||err!="fixture read failure")return 6;
            auto nan_read=[&](uint64_t off,void* dst,size_t bytes,std::string&){std::memcpy(dst,src+off,bytes);if(off==0){if(type==30){auto b=static_cast<uint8_t*>(dst);b[0]=0xc0;b[1]=0x7f;}else *static_cast<float*>(dst)=std::numeric_limits<float>::quiet_NaN();}return true;};
            NcPixtralTiming nan_tm;out=sentinel;err.clear();if(nc_pixtral_mps_linear_tiles(p,type,nan_read,dev,queue,x,out,err,{},&nan_tm,2)||out!=sentinel||nan_tm.commands!=1||err!="Pixtral linear group nonfinite result")return 7;
            printf("type=%u cancelled 6 points, read fault, nonfinite fault, unchanged public output PASS\n",type);
        }
        puts("PASS isolated production linear group FP64 synthetic; actual model/physical peak/quality NOT_VERIFIED");return 0;
    }
}
