// Synthetic full-width controls of the wire format, not model inference.
#include "nc_spec_x1_capture.hpp"
#include <cassert>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include <limits>
using namespace ncx1;
int main(int argc,char**argv){
    if(argc!=2)return 2;const std::string p=argv[1];
    std::vector<float> x(vocab,-40);
    {Capture c;assert(c.open_new((p+"/good.bin").c_str()));x[0]=10;
     assert(c.record({1,0,10,0,0},x.data())); // identical argmax, peaked
     std::fill(x.begin(),x.end(),0);assert(c.record({1,1,12,0,0},x.data())); // identical argmax, flat
     x[1]=8;assert(c.record({1,2,14,0,1},x.data())); // greedy rejects, sampled p may nonzero
     assert(c.finish());Capture other;assert(!other.open_new((p+"/good.bin").c_str()));}
    {Capture c;assert(c.open_new((p+"/incomplete.bin").c_str()));assert(c.record({1,0,1,0,1},x.data()));} // no complete trailer
    {Capture c;assert(c.open_new((p+"/wrongargmax.bin").c_str()));assert(c.record({1,0,1,0,0},x.data()));assert(c.finish());}
    {Capture c;assert(c.open_new((p+"/wrongoffset.bin").c_str()));assert(c.record({1,0,1,0,1},x.data()));assert(c.record({1,1,3,0,1},x.data()));assert(c.finish());}
    {Capture c;assert(c.open_new((p+"/nonfinite.bin").c_str()));x[10]=std::numeric_limits<float>::quiet_NaN();assert(c.record({1,0,1,0,1},x.data()));assert(c.finish());}
    puts("PASS synthetic capture controls, refusing overwrite, complete/incomplete/argmax/offset/nonfinite fixtures");
}
