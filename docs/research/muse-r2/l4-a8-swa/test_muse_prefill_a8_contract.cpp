#include "muse_prefill_a8_contract.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <random>
using namespace strata::glimmer;
using namespace strata::glimmer::research;
template<class F> void reject(F f){bool ok=false;try{f();}catch(const std::exception&){ok=true;}assert(ok);}
int main(){
  assert(!wants_a8(false,Pass::prefill,512,true,12,6656));
  assert(wants_a8(true,Pass::prefill,128,true,12,6656));
  assert(wants_a8(true,Pass::prefill,512,true,14,19968));
  assert(wants_a8(true,Pass::prefill,512,true,8,6656));
  for(auto p:{Pass::decode,Pass::verify,Pass::lm_head}) assert(!wants_a8(true,p,512,true,8,6656));
  assert(!wants_a8(true,Pass::prefill,127,true,8,6656));
  assert(!wants_a8(true,Pass::prefill,128,false,8,6656));
  assert(!wants_a8(true,Pass::prefill,128,true,12,65));
  assert(!wants_a8(true,Pass::prefill,128,true,30,6656));
  std::mt19937 rng(347);std::uniform_real_distribution<float> dis(-3,3);
  size_t tests=0;double worst_codec=0,worst_act_ratio=0;
  for(int qt:{8,12,14}) for(int n:{256,512,6656,19968}) for(int trial=0;trial<18;trial++){
    size_t sz=qt==8?n/32*34:qt==12?n/256*144:n/256*210;
    std::vector<uint8_t> w(sz);for(auto&v:w)v=uint8_t(rng());
    size_t bs=qt==8?34:qt==12?144:210;
    // Controlled valid fp16 scales. Mixed signs and min corrections.
    for(size_t i=0;i<sz;i+=bs){
      size_t s=i+(qt==14?208:0);
      w[s]=uint8_t(rng());w[s+1]=uint8_t((rng()&3)|0x30);
      if(qt==12){w[i+2]=uint8_t(rng());w[i+3]=0x30;}
    }
    auto wc=w;
    std::vector<float>x(n),dw(n);for(auto&v:x)v=trial==0?0.f:dis(rng);
    if(trial==1)x[n/2]=30;
    auto a=stage_a(x);
    assert(dequant_row(qt,w.data(),dw.data(),n));
    double ref=0,orig=0,abs_bound=0,abs_sum=0;
    for(int i=0;i<n;i++){
      double ax=a.scale[i/32]*a.code[i];ref+=double(dw[i])*ax;orig+=double(dw[i])*x[i];
      abs_bound+=std::abs(double(dw[i]))*a.scale[i/32]/2;
      abs_sum+=std::abs(double(dw[i])*ax);
      assert(std::abs(double(x[i])-ax)<=a.scale[i/32]/2+1e-12);
    }
    double got=dot_a8(qt,w,a);
    // Compare exact packed dot to independent existing codec on identical A8.
    double err=std::abs(got-ref);
    assert(err<=1e-7*std::max(1.,abs_sum));
    assert(std::abs(orig-got)<=abs_bound+err+1e-7);
    assert(w==wc);
    worst_codec=std::max(worst_codec,err/std::max(1.,abs_sum));
    worst_act_ratio=std::max(worst_act_ratio,std::abs(orig-got)/std::max(1e-9,abs_bound));
    ++tests;
  }
  std::vector<float> bad(32);bad[5]=std::numeric_limits<float>::quiet_NaN();
  reject([&]{stage_a(bad);});reject([&]{stage_a(std::span(bad).first(31));});
  std::vector<float> zero(32);auto a=stage_a(zero);std::vector<uint8_t> w(34);
  reject([&]{dot_a8(8,std::span(w).first(33),a);});
  w[1]=0x7c;reject([&]{dot_a8(8,w,a);});
  assert(safe_ring(2048,2048,4096));assert(!safe_ring(2048,2048,4094));
  size_t spans=0,ring_checks=0;
  for(auto pos:{0,1,2047,2048,2049,4095,4096,8191,65535,131071,260096,262143})
    for(auto T:{1,4,16,128,512,2048}) {
      if(pos+T>262144) continue;
      for(int win:{0,2048}) for(bool causal:{false,true}) for(int i=0;i<T;i++){
        auto s=span_row(pos,i,T,win,causal);int end=causal?pos+i+1:pos;
        // Independent dense mask predicate and exact boundary checks.
        auto allowed=[&](int key){return key>=0&&key<end&&(!win||end-key<=win);};
        for(int k:{int(s.begin)-1,int(s.begin),int(s.end)-1,int(s.end),0,pos,pos+i,T+pos})
          assert((k>=s.begin&&k<s.end)==allowed(k));
        assert(s.end==end&&s.end-s.begin==(win?std::min(win,end):end));
        // Whole-chunk write cannot overwrite the live oldest key if ring capacity >= window+T-1.
        if(win&&causal&&s.begin<s.end){
          int64_t newest=pos+T-1;
          assert(newest-s.begin<4096);
          for(int slot=0;slot<4;slot++){
            auto q=phys(s.begin,4096,slot,4);
            assert(q>=slot*4096&&q<(slot+1)*4096);
            if(newest!=s.begin)assert(q!=phys(newest,4096,slot,4));
            ++ring_checks;
          }
        }
        ++spans;
      }
    }
  reject([&]{span_row(262143,0,2,2048,true);});
  reject([&]{phys(0,4096,4,4);});
  printf("A8 packed GGUF codec fixtures %zu PASS; max relative codec error %.3e; max activation error/bound %.6f\n",tests,worst_codec,worst_act_ratio);
  printf("Window boundary rows %zu PASS; slot/ring controls %zu PASS; no model/GPU, activation differs, default OFF\n",spans,ring_checks);
}
