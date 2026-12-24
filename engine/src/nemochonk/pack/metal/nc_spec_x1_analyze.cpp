// CPU-only offline analyzer for R4 X1. Replays the actual Nano Metal
// candidate selection and temperature/min_p/top_p order (not CUDA sampler).
#include "nc_spec_x1_capture.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <map>
#include <numeric>
#include <vector>
#include <string>
#include <stdexcept>
using namespace ncx1;
struct Config{int top_k=0;double top_p=1,min_p=.005;};
struct Dist {
    std::vector<int> ids;std::vector<double> weights;double sum=0;
    double at(uint32_t id)const{
        for(size_t j=0;j<ids.size();++j)if(uint32_t(ids[j])==id)return weights[j]/sum;
        return 0;
    }
    int sample(double u)const {
        double r=u*sum;for(size_t j=0;j<ids.size();++j){r-=weights[j];if(r<=0)return ids[j];}return ids.back();
    }
};
static Dist distribution(const std::vector<float>& lg,const std::vector<int>& ordered,double T,Config c) {
    const int nc=int(ordered.size());
    const double lmax=lg[ordered[0]];
    std::vector<double> p(nc);
    for(int i=0;i<nc;++i)p[i]=std::exp((double(lg[ordered[i]])-lmax)/T);
    int keep=nc;
    for(int i=0;i<nc;++i)if(p[i]/p[0]<c.min_p){keep=i;break;}
    keep=std::max(keep,1);
    double ksum=0;
    for(int i=0;i<keep;++i)ksum+=p[i];
    if(c.top_p<1.0){
        double acc=0;
        for(int i=0;i<keep;++i){acc+=p[i]/ksum;if(acc>=c.top_p){keep=i+1;break;}}
        ksum=0;for(int i=0;i<keep;++i)ksum+=p[i];
    }
    if(!std::isfinite(ksum)||ksum<=0)throw std::runtime_error("invalid sampler sum");
    p.resize(keep);
    return {std::vector<int>(ordered.begin(),ordered.begin()+keep),std::move(p),ksum};
}
static std::vector<int> sorted(const std::vector<float>& lg,Config c){
    if(lg.size()!=vocab||std::any_of(lg.begin(),lg.end(),[](float x){return !std::isfinite(x);}))throw std::runtime_error("invalid/nonfinite full logits");
    const int nc=c.top_k>0?std::min(c.top_k,4096):2048;
    std::vector<int> ids(vocab);std::iota(ids.begin(),ids.end(),0);
    std::partial_sort(ids.begin(),ids.begin()+nc,ids.end(),[&](int a,int b){return lg[a]>lg[b]||(lg[a]==lg[b]&&a<b);});
    ids.resize(nc);return ids;
}
// Independent literal of production Metal sampler, using given u rather than
// touching RNG. This checks sample choices and tie/candidate semantics.
static int legacy(const std::vector<float>& lg,Config c,double T,double u){
    const int ncand=(c.top_k>0)?std::min(c.top_k,4096):2048;
    std::vector<int> idx(vocab);for(uint32_t i=0;i<vocab;++i)idx[i]=int(i);
    std::partial_sort(idx.begin(),idx.begin()+ncand,idx.end(),[&](int a,int b){return lg[a]>lg[b]||(lg[a]==lg[b]&&a<b);});
    const double lmax=lg[idx[0]];
    std::vector<double> p(ncand);double sum=0;
    for(int i=0;i<ncand;++i){p[i]=std::exp((double(lg[idx[i]])-lmax)/T);sum+=p[i];}
    (void)sum;
    int keep=ncand;for(int i=0;i<ncand;++i)if(p[i]/p[0]<c.min_p){keep=i;break;}
    keep=std::max(keep,1);
    double ksum=0;for(int i=0;i<keep;++i)ksum+=p[i];
    if(c.top_p<1.0){double acc=0;for(int i=0;i<keep;++i){acc+=p[i]/ksum;if(acc>=c.top_p){keep=i+1;break;}}ksum=0;for(int i=0;i<keep;++i)ksum+=p[i];}
    double r=u*ksum;for(int i=0;i<keep;++i){r-=p[i];if(r<=0.0)return idx[i];}return idx[keep-1];
}
static bool read(FILE* f,void* p,size_t n){return std::fread(p,1,n,f)==n;}
struct Stat {
    unsigned count=0, retained=0;double sum=0,lo=1,hi=0;
    void add(double p){++count;retained+=p>0;sum+=p;lo=std::min(lo,p);hi=std::max(hi,p);}
};
static void inspect(FILE* f,Config c) {
    char magic[8];uint32_t info[2];
    if(!read(f,magic,8)||std::memcmp(magic,"NCX1V001",8)||!read(f,info,sizeof(info))||info[0]!=vocab||info[1]!=cap)throw std::runtime_error("invalid capture header");
    const std::array<double,3> temps{.3,.7,1.0};
    std::array<Stat,4> stats{};
    std::map<uint32_t,std::array<Stat,4>> byprompt;
    uint32_t rows=0,prev_prompt=0,prev_round=0,prev_pos=0,prev_advance=0;
    while(true){
        char tag[4];if(!read(f,tag,4))throw std::runtime_error("missing complete trailer");
        if(!std::memcmp(tag,"END1",4)){
            uint32_t counts[2];if(!read(f,counts,sizeof(counts))||counts[0]!=rows||counts[1]<rows||!rows||std::fgetc(f)!=EOF||std::ferror(f))throw std::runtime_error("incomplete/invalid trailer");
            std::printf("capture seen=%u recorded=%u omitted=%u; greedy-path conditional estimate only\n",counts[1],rows,counts[1]-rows);
            break;
        }
        RowMeta m{};
        if(rows>=cap||std::memcmp(tag,"ROW1",4)||!read(f,&m,sizeof(m))||!m.prompt||m.draft>=vocab||m.greedy>=vocab)throw std::runtime_error("bad capture row");
        if((prev_prompt==m.prompt&&(m.round!=prev_round+1||m.pos!=prev_pos+prev_advance))||
           (prev_prompt!=m.prompt&&(m.prompt<=prev_prompt||m.round!=0)))throw std::runtime_error("bad row order/position; no same-prefix evidence");
        prev_prompt=m.prompt;prev_round=m.round;prev_pos=m.pos;prev_advance=(m.draft==m.greedy?2:1);
        std::vector<float> logits(vocab);if(!read(f,logits.data(),size_t(vocab)*4))throw std::runtime_error("truncated logits");
        auto ordered=sorted(logits,c);
        if(uint32_t(ordered[0])!=m.greedy)throw std::runtime_error("captured target argmax disagrees with logits");
        auto& ps=byprompt[m.prompt];const double g=m.draft==m.greedy?1.0:0.0;stats[0].add(g);ps[0].add(g);
        for(size_t i=0;i<temps.size();++i){auto d=distribution(logits,ordered,temps[i],c);const double p=d.at(m.draft);stats[i+1].add(p);ps[i+1].add(p);}
        ++rows;
    }
    const double ts[4]={0,.3,.7,1.0};
    auto report=[&](const char* scope,uint32_t id,const auto& values){
        for(size_t i=0;i<values.size();++i){const auto& a=values[i];std::printf("%s prompt=%u T=%.1f rows=%u alpha=%.9f min=%.9f max=%.9f nonzero=%u\n",scope,id,ts[i],a.count,a.sum/a.count,a.lo,a.hi,a.retained);}
    };
    std::printf("sampler top_k=%d top_p=%.17g min_p=%.17g\n",c.top_k,c.top_p,c.min_p);
    report("all",0,stats);for(const auto& [id,a]:byprompt)report("prompt",id,a);
}
int main(int argc,char**argv){
    if(argc!=2&&argc!=5){std::fprintf(stderr,"usage: %s CAPTURE [top_k top_p min_p]\n",argv[0]);return 2;}
    Config c;
    if(argc==5){
        char* end=nullptr;
        long k=std::strtol(argv[2],&end,10);if(!end||*end||k<0||k>2147483647L)return 2;c.top_k=int(k);
        c.top_p=std::strtod(argv[3],&end);if(!end||*end||!std::isfinite(c.top_p)||c.top_p<=0||c.top_p>1)return 2;
        c.min_p=std::strtod(argv[4],&end);if(!end||*end||!std::isfinite(c.min_p)||c.min_p<0||c.min_p>1)return 2;
    }
    if(std::string(argv[1])=="--selftest"){
        try {
            unsigned count=0;
            for(int pattern=0;pattern<3;++pattern){
                std::vector<float> lg(vocab,-40);
                for(uint32_t i=0;i<4097;++i)lg[i]=pattern==0?float(i%17)/4:pattern==1?0.0f:float(i%37)/3;
                for(Config s: {Config{},Config{40,.8,.005},Config{4096,1,0},Config{0,.5,0}}){
                    const auto o=sorted(lg,s);
                    for(double t:{.3,.7,1.0}){
                        auto d=distribution(lg,o,t,s);
                        for(double u:{0.,.125,.5,.999999999}){if(d.sample(u)!=legacy(lg,s,t,u))throw std::runtime_error("sample parity mismatch");++count;}
                    }
                }
            }
            // Greedy rank alone cannot identify sampled acceptance.
            std::vector<float> peak(vocab,-40),flat(vocab,0);peak[0]=10;
            const auto p=distribution(peak,sorted(peak,{}),.7,{}).at(0);
            const auto q=distribution(flat,sorted(flat,{}),.7,{}).at(0);
            if(!(p>.99&&q<.001))throw std::runtime_error("greedy nonidentifiability control failed");
            std::printf("PASS %u fixed-uniform exact parity samples; same greedy draft accepted but T=.7 p %.9f vs %.9f\n",count,p,q);
            return 0;
        }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
    }
    FILE* f=std::fopen(argv[1],"rb");if(!f)return 1;
    try{inspect(f,c);std::fclose(f);return 0;}catch(const std::exception&e){std::fprintf(stderr,"invalid X1: %s\n",e.what());std::fclose(f);return 1;}
}
