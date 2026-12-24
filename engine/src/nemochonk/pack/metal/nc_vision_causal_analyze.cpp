// CPU-only trace comparison and independent FP64 attention oracle (one recorded head/query).
#include "nc_vision_causal.hpp"
#include <fstream>
#include <map>
#include <tuple>
#include <iostream>
#include <iomanip>
#include <stdexcept>
using namespace ncvcausal;
using Key=std::tuple<uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t>;
using TraceMap=std::map<Key,std::vector<uint32_t>>;
static TraceMap load(const char* path){
 std::ifstream f(path,std::ios::binary);char m[8];if(!f.read(m,8)||memcmp(m,"NCVTRC01",8))throw std::runtime_error("invalid magic");
 TraceMap out;uint32_t count=0;uint64_t bytes=8;
 while(true){TraceRecord r{};if(!f.read(reinterpret_cast<char*>(&r),sizeof(r)))throw std::runtime_error("incomplete trace");
 if(r.section==UINT32_MAX){if(r.layer!=count||r.pos||r.row||r.width||r.type||f.peek()!=EOF)throw std::runtime_error("invalid trace end");return out;}
 if(++count>512||!r.width||r.width>12288||r.type>1||(bytes+=sizeof(r)+uint64_t(r.width)*4)>(16ull<<20))throw std::runtime_error("invalid record");
 std::vector<uint32_t> a(r.width);if(!f.read(reinterpret_cast<char*>(a.data()),a.size()*4))throw std::runtime_error("missing payload");
 if(r.type==0)for(auto v:a){float x;std::memcpy(&x,&v,4);if(!std::isfinite(x))throw std::runtime_error("nonfinite payload");}
 if(!out.emplace(Key{r.section,r.layer,r.pos,r.row,r.width,r.type},std::move(a)).second)throw std::runtime_error("duplicate key");
 }
}
static double fl(uint32_t x){float f;memcpy(&f,&x,4);return f;}
static void metrics(const std::vector<double>& a,const std::vector<double>& b){
 if(a.size()!=b.size()||a.empty())throw std::runtime_error("bad shape");
 double ss=0,aa=0,bb=0,ab=0,max=0;size_t diff=0;
 for(size_t i=0;i<a.size();++i){double d=a[i]-b[i];ss+=d*d;aa+=a[i]*a[i];bb+=b[i]*b[i];ab+=a[i]*b[i];max=std::max(max,std::abs(d));diff+=a[i]!=b[i];}
 std::cout<<" diff="<<diff<<"/"<<a.size()<<" max_abs="<<max<<" rel_l2="<<(aa?std::sqrt(ss/aa):(ss?INFINITY:0))<<" cos="<<(aa&&bb?ab/std::sqrt(aa*bb):(aa==bb?1:0))<<"\n";
}
static void oracle(const TraceMap& m,const char* label){
 uint32_t N=0;std::vector<double> q,k,v,out;
 for(auto&[key,x]:m){auto[s,l,p,r,w,t]=key;if(s<10||s>13)continue;if(l||t||p>12100||!p)throw std::runtime_error("bad oracle record");
 if(!N)N=p;if(N!=p)throw std::runtime_error("oracle N mismatch");
 auto& z=s==10?q:s==11?k:s==12?v:out;
 if(s==10||s==13){if(r||w!=128||!z.empty())throw std::runtime_error("oracle query/output shape");}
 else if(w%128||z.size()!=size_t(r)*128)throw std::runtime_error("oracle tile gap");
 for(uint32_t b:x)z.push_back(fl(b));}
 if(!N){std::cout<<label<<" oracle NOT_VERIFIED: no complete head fixture\n";return;}
 if(q.size()!=128||out.size()!=128||k.size()!=size_t(N)*128||v.size()!=k.size())throw std::runtime_error("incomplete oracle");
 std::vector<double> score(N),truth(128,0); double mx=-INFINITY;
 for(uint32_t j=0;j<N;++j){double d=0;for(uint32_t i=0;i<128;++i)d+=q[i]*k[size_t(j)*128+i];score[j]=d/std::sqrt(128.0);mx=std::max(mx,score[j]);}
 double sum=0;for(auto& p:score){p=std::exp(p-mx);sum+=p;}if(!std::isfinite(sum)||sum<=0)throw std::runtime_error("oracle softmax");
 for(uint32_t j=0;j<N;++j)for(uint32_t i=0;i<128;++i)truth[i]+=(score[j]/sum)*v[size_t(j)*128+i];
 std::cout<<label<<" FP64 QK-softmax-PV oracle layer0 head0 query0 N="<<N;metrics(truth,out);
}
int main(int argc,char**argv){try{if(argc!=3)throw std::runtime_error("usage: analyzer A.trace B.trace");auto a=load(argv[1]),b=load(argv[2]);if(a.size()!=b.size())throw std::runtime_error("record set differs");
 std::cout<<std::setprecision(10);
 for(auto&[key,x]:a){auto it=b.find(key);if(it==b.end())throw std::runtime_error("record missing");auto[s,l,p,r,w,t]=key;auto& y=it->second;
 if(s>=10&&s<=13)continue; // compare via independent oracle below
 std::cout<<"section="<<s<<" layer="<<l<<" pos="<<p<<" row="<<r<<" width="<<w;
 if(t==1){if(s!=21||w!=10)throw std::runtime_error("unknown integer record");unsigned same=0,overlap=0;for(unsigned i=0;i<w;++i){same+=x[i]==y[i];overlap+=std::find(y.begin(),y.end(),x[i])!=y.end();}std::cout<<" route_order_match="<<same<<"/10 route_set_overlap="<<overlap<<"/10\n";}
 else{std::vector<double> u,v;for(auto p:x)u.push_back(fl(p));for(auto p:y)v.push_back(fl(p));metrics(u,v);}
 }oracle(a,"A");oracle(b,"B");return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
