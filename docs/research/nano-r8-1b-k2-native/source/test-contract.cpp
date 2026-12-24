#include "nc_k2_split_contract.hpp"
#include <cassert>
#include <cstdio>
int main(){
 unsigned passed=0;
 for(unsigned t=1;t<=8;++t)for(unsigned st=1;st<=2;++st){
  nc_k2::Plan p{};assert(nc_k2::plan(t,st,st==1?4096:3072,st==1?3072:4096,p));
  assert(p.shoff==uint64_t(t)*10*4096*4);
  assert(p.shared_weight==13369344);
  assert(p.route_tg==10*t*(st==1?256:96));assert(p.shared_tg==(st==1?512:384));
  const uint64_t len=(uint64_t(t)*10+8)*4096*4;
  assert(nc_k2::span(len,p.shoff,st==1?p.shared_output:p.shared_input));
  assert(!nc_k2::span(p.shoff+(st==1?p.shared_output:p.shared_input)-1,p.shoff,st==1?p.shared_output:p.shared_input));
  assert(nc_k2::span(p.route_output,0,p.route_output));assert(!nc_k2::span(p.route_output-1,0,p.route_output));
  ++passed;
 }
 nc_k2::Plan p{};assert(!nc_k2::plan(0,1,4096,3072,p));assert(!nc_k2::plan(9,1,4096,3072,p));assert(!nc_k2::plan(8,3,4096,3072,p));assert(!nc_k2::plan(8,1,4095,3072,p));
 assert(!nc_k2::span(1,2,0));assert(!nc_k2::span(UINT64_MAX,UINT64_MAX,1));
 printf("K2_HOST_CONTRACT PASS %u width-stage cases and 6 invalid controls\n",passed);
}
