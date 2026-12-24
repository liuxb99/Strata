// Independent synthetic numerical oracle. No model access or Metal invocation.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <vector>
namespace ncvisoracle {
constexpr unsigned HEAD_DIM=128, MAX_N=12100, MAX_M=9;
constexpr std::array<unsigned,9> direct_n{1,31,128,256,257,1024,2000,5476,12100};
constexpr std::array<unsigned,6> chain_n{31,257,1024,2000,5476,12100};
inline bool shape(unsigned m,unsigned n){return m&&m<=MAX_M&&n&&n<=MAX_N;}
template<class T> bool finite(std::span<const T> a){for(T v:a)if(!std::isfinite(v))return false;return true;}
// Exact original host arithmetic sequence from nc_pixtral_forward.mm.
inline bool cpu_original(std::span<const float> a,unsigned m,unsigned n,std::vector<float>& y){
    if(!shape(m,n)||a.size()!=size_t(m)*n||!finite(a))return false;
    y.assign(a.begin(),a.end());
    for(unsigned r=0;r<m;++r){auto row=y.data()+size_t(r)*n;float mx=*std::max_element(row,row+n);double sum=0;
        for(unsigned i=0;i<n;++i){row[i]=std::exp(row[i]-mx);sum+=row[i];}
        if(!(sum>0)||!std::isfinite(sum))return false;
        for(unsigned i=0;i<n;++i)row[i]/=float(sum);
    }return true;
}
// FP64 reference: exact stored float logits promoted to double *before* subtraction;
// FP64 exp, compensated FP64 summation, FP64 division. Never cast result to float here.
template<class T> bool softmax64(std::span<const T> a,unsigned m,unsigned n,std::vector<double>& y){
    if(!shape(m,n)||a.size()!=size_t(m)*n||!finite(a))return false;y.resize(a.size());
    for(unsigned r=0;r<m;++r){auto in=a.data()+size_t(r)*n;auto out=y.data()+size_t(r)*n;const double mx=double(*std::max_element(in,in+n));double sum=0, correction=0;
        for(unsigned i=0;i<n;++i){out[i]=std::exp(double(in[i])-mx);const double z=out[i]-correction,t=sum+z;correction=(t-sum)-z;sum=t;}
        if(!(sum>0)||!std::isfinite(sum))return false;
        for(unsigned i=0;i<n;++i)out[i]/=sum;
    }return true;
}
inline uint32_t ordered(float v){uint32_t u=std::bit_cast<uint32_t>(v);return (u&0x80000000u)?~u:u^0x80000000u;}
struct Metrics {
    uint64_t n=0,relative_n=0,near_zero=0,nonfinite=0,max_ulp=0,rounded_zero=0,negative=0;std::array<uint64_t,6> ulp_hist{};
    double abs_max=0,rel_max=0,rmse=0,cos=0;
};
inline Metrics compare(std::span<const float> got,std::span<const double> ref,double rel_floor=1e-12){
    Metrics m;m.n=ref.size();if(got.size()!=ref.size()||!m.n){m.nonfinite=1;return m;}
    double sse=0,dot=0,aa=0,bb=0;
    for(size_t i=0;i<got.size();++i){double a=got[i],b=ref[i];if(!std::isfinite(a)||!std::isfinite(b)){++m.nonfinite;continue;}
        double e=std::abs(a-b);m.abs_max=std::max(m.abs_max,e);sse+=e*e;dot+=a*b;aa+=a*a;bb+=b*b;
        if(a<0)++m.negative;
        if(std::abs(b)>=rel_floor){++m.relative_n;m.rel_max=std::max(m.rel_max,e/std::abs(b));}else ++m.near_zero;
        float rounded=float(b);if(b!=0&&rounded==0)++m.rounded_zero;
        if(!std::isfinite(rounded)){++m.nonfinite;continue;}
        uint64_t u=0;if(!(got[i]==0&&rounded==0)){auto akey=ordered(got[i]),bkey=ordered(rounded);u=akey>bkey?uint64_t(akey)-bkey:uint64_t(bkey)-akey;}
        m.max_ulp=std::max(m.max_ulp,u);++m.ulp_hist[u==0?0:u==1?1:u<=4?2:u<=16?3:u<=256?4:5];
    }
    m.rmse=std::sqrt(sse/double(m.n));m.cos=aa>0&&bb>0?std::clamp(dot/std::sqrt(aa*bb),-1.0,1.0):(aa==0&&bb==0?1:0);return m;
}
inline void print(const char* tag,unsigned n,unsigned m,const Metrics& x){
    std::printf("%s N=%u rows=%u elements=%llu max_abs=%.17g max_rel=%.17g rel_count=%llu near_zero=%llu rmse=%.17g cosine=%.17g max_ulp=%llu hist_0_1_2to4_5to16_17to256_gt256=%llu,%llu,%llu,%llu,%llu,%llu ref_rounds_zero=%llu nonfinite=%llu negative=%llu\n",tag,n,m,(unsigned long long)x.n,x.abs_max,x.rel_max,(unsigned long long)x.relative_n,(unsigned long long)x.near_zero,x.rmse,x.cos,(unsigned long long)x.max_ulp,(unsigned long long)x.ulp_hist[0],(unsigned long long)x.ulp_hist[1],(unsigned long long)x.ulp_hist[2],(unsigned long long)x.ulp_hist[3],(unsigned long long)x.ulp_hist[4],(unsigned long long)x.ulp_hist[5],(unsigned long long)x.rounded_zero,(unsigned long long)x.nonfinite,(unsigned long long)x.negative);
}
inline double sumerr(std::span<const float> p,unsigned m,unsigned n){double err=0;for(unsigned r=0;r<m;++r){double s=0;for(unsigned i=0;i<n;++i)s+=p[size_t(r)*n+i];err=std::max(err,std::abs(s-1));}return err;}
inline bool prob_gate(const Metrics& m,double sum_error){return !m.nonfinite&&!m.negative&&m.abs_max<=2e-6&&m.rmse<=2e-6&&m.cos>=0.999999&&sum_error<=2e-6;}
inline bool pv_gate(const Metrics& m){return !m.nonfinite&&m.abs_max<=2e-5&&m.rmse<=2e-6&&m.cos>=0.99999;}
inline std::vector<float> logits(unsigned n){std::vector<float> x(size_t(MAX_M)*n);
    for(unsigned r=0;r<MAX_M;++r)for(unsigned i=0;i<n;++i){float a=float(int((i*137u+r*11u)%201u)-100)*0.0625f;
        switch(r){case 0:a+=1000;break;case 1:a-=1000;break;case 2:a=0;break;case 3:a=i?-1000.0f:1000.0f;break;
        case 4:a=float(i%9)*1e-5f;break;case 5:a=i?-float(80+i%45):0;break;case 6:a=i?-std::numeric_limits<float>::max():std::numeric_limits<float>::max();break;
        case 7:a=float(int(i%3)-1)*1e-30f;break;default:a*=8;break;}x[size_t(r)*n+i]=a;
    }
    return x;
}
inline std::vector<float> matrix(unsigned r,unsigned c,unsigned salt){std::vector<float> a(size_t(r)*c);for(unsigned i=0;i<r;++i)for(unsigned j=0;j<c;++j){uint32_t x=(i+salt+1)*0x9e3779b9u^(j+salt)*0x85ebca6bu;x^=x>>16;x*=0x7feb352du;x^=x>>15;a[size_t(i)*c+j]=float(int(x%127)-63)/64.0f;}return a;}
inline std::vector<double> qk64(std::span<const float> q,std::span<const float> k,unsigned m,unsigned n){if(!shape(m,n)||q.size()!=size_t(m)*HEAD_DIM||k.size()!=size_t(n)*HEAD_DIM||!finite(q)||!finite(k))return {};std::vector<double> s(size_t(m)*n);for(unsigned r=0;r<m;++r)for(unsigned c=0;c<n;++c){double z=0;for(unsigned d=0;d<HEAD_DIM;++d)z+=double(q[size_t(r)*HEAD_DIM+d])*k[size_t(c)*HEAD_DIM+d];s[size_t(r)*n+c]=z/std::sqrt(double(HEAD_DIM));}return s;}
inline std::vector<double> pv64(std::span<const double> p,std::span<const float> v,unsigned m,unsigned n){if(!shape(m,n)||p.size()!=size_t(m)*n||v.size()!=size_t(n)*HEAD_DIM||!finite(p)||!finite(v))return {};std::vector<double> out(size_t(m)*HEAD_DIM);for(unsigned r=0;r<m;++r)for(unsigned d=0;d<HEAD_DIM;++d){double s=0,correction=0;for(unsigned i=0;i<n;++i){double z=p[size_t(r)*n+i]*v[size_t(i)*HEAD_DIM+d]-correction,t=s+z;correction=(t-s)-z;s=t;}out[size_t(r)*HEAD_DIM+d]=s;}return out;}
}
