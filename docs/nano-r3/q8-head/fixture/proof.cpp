#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
int main(){
 constexpr unsigned K=3072,R=32;
 auto q=[](unsigned r,unsigned j){return int((r*19+(j/32)*7+(j%32)*3)%31)-15;};
 unsigned old_diff=0,new_diff=0;
 for(unsigned i=0;i<4;i++){
  std::vector<float> old(K),fix(K);std::vector<int> n(K);
  for(unsigned j=0;j<K;j++){old[j]=float((int(j%13)-6)*(i+1)+int(i*3))/16;n[j]=(int(j%13)-6)*(int(i)+1)+int(i)*3;fix[j]=float(n[j])/16;assert(std::abs(n[j])<=33&&fix[j]*16==float(n[j]));}
  assert(old[0]==268435456.0f&&fix[0]<0);
  auto grouped=[&](const std::vector<float>& x,unsigned r){std::array<float,32> lane{};
    for(unsigned l=0;l<32;l++)for(unsigned sb=0;sb<K/256;sb++){unsigned b=sb*256+l*8;float a=0,c=0;for(unsigned k=0;k<4;k++){a+=float(q(r,b+k))*x[b+k];c+=float(q(r,b+k+4))*x[b+k+4];}lane[l]=std::fma(1.0f/32,a+c,lane[l]);}
    for(unsigned n=32;n>1;n/=2)for(unsigned j=0;j<n/2;j++)lane[j]=lane[2*j]+lane[2*j+1];
    return lane[0];};
  unsigned old_here=0,new_here=0;
  for(unsigned r=0;r<R;r++){double oldscalar=0,scalar=0;int64_t integer=0;for(unsigned j=0;j<K;j++){oldscalar+=double(q(r,j))*old[j]/32;scalar+=double(q(r,j))*fix[j]/32;integer+=int64_t(q(r,j))*n[j];}
   float exact=float(integer)/512, ref=float(scalar), actual=grouped(fix,r);
   assert(std::abs(integer)<=int64_t(K)*15*33&&int64_t(K)*15*33<(1<<24));
   assert(std::memcmp(&exact,&ref,4)==0);
   old_here+=grouped(old,r)!=float(oldscalar);new_here+=std::memcmp(&exact,&actual,4)!=0;
  }
  old_diff+=old_here;new_diff+=new_here;
  std::cout<<"slot="<<i<<" unsigned_bug_first="<<old[0]<<" signed_first="<<fix[0]<<" grouped_old_diff="<<old_here<<" grouped_new_diff="<<new_here<<"\n";
 }
 assert(old_diff>0&&new_diff==0);std::cout<<"PASS CPU arithmetic proof corrected 128/128 bitwise; old grouped vs scalar differs "<<old_diff<<"/128; not hardware Metal proof\n";
}
