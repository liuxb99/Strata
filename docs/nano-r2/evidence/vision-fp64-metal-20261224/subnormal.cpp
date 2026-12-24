#include "nc_pixtral_fp64_oracle.hpp"
using namespace ncvisoracle;
int main(){for(unsigned n:direct_n){auto x=logits(n);std::vector<double> gold;if(!softmax64<float>(x,MAX_M,n,gold))return 2;
for(unsigned r:{5u,8u}){std::vector<float> flush;unsigned count=0;for(unsigned i=0;i<n;++i){float a=float(gold[size_t(r)*n+i]);if(std::fpclassify(a)==FP_SUBNORMAL){a=0;++count;}flush.push_back(a);}
auto e=compare(flush,{gold.data()+size_t(r)*n,n});printf("N=%u row=%u subnormal_count=%u max_ulp=%llu max_abs=%.17g rmse=%.17g hist=%llu,%llu,%llu,%llu,%llu,%llu\n",n,r,count,(unsigned long long)e.max_ulp,e.abs_max,e.rmse,(unsigned long long)e.ulp_hist[0],(unsigned long long)e.ulp_hist[1],(unsigned long long)e.ulp_hist[2],(unsigned long long)e.ulp_hist[3],(unsigned long long)e.ulp_hist[4],(unsigned long long)e.ulp_hist[5]);}}}
