#include "nc_dsa_q4_host.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace strata::nemochonk::metal_dsa_q4;
static double cosine(const std::vector<float>& a,const std::vector<float>& b) {
    double aa=0,bb=0,ab=0; for(size_t i=0;i<a.size();++i){aa+=double(a[i])*a[i];bb+=double(b[i])*b[i];ab+=double(a[i])*b[i];}
    return ab/std::sqrt(aa*bb);
}
int main(){
    Block b{};
    std::array<float,32> x{},y{};
    assert(encode(x.data(),b));
    assert(b[0]==0 && b[1]==0x80); // -0 scale, CUDA signed max zero
    for(size_t i=2;i<18;++i) assert(b[i]==0x88);
    for(int i=0;i<32;++i) x[i]=float((i%16)-8);
    // vmax tie rule positive; +8/-8 example has scale -1, saturation/clamp.
    x[16]=8;
    assert(encode(x.data(),b)); assert(b[0]==0 && b[1]==0xbc);
    assert((b[2]>>4)==0); assert((b[2]&15)==15); // -8 clamps to -7 with negative scale
    decode(b,y.data()); assert(y[0]==-7&&y[16]==8);
    assert(rne(8.5f)==8&&rne(9.5f)==10);
    auto saved=b;x[5]=std::numeric_limits<float>::quiet_NaN();assert(!encode(x.data(),b)&&b==saved);
    assert(range(262143,1,262144)&&!range(262144,1,262144)&&!range(262145,0,262144));
    assert(!range(0,1,std::numeric_limits<size_t>::max()));
    constexpr size_t rows=640;
    std::vector<float> k(rows*head_dim),v(k.size()),q(head_dim),packed_k(k.size()),packed_v(k.size());
    std::mt19937 rng(1234); std::normal_distribution<float> rnd(0,1);
    auto sample=[&](){return half_value(half_bits(rnd(rng)));};
    for(auto& z:q)z=sample();for(auto& z:k)z=sample();for(auto& z:v)z=sample();
    for(size_t d=0;d<head_dim;++d)k[314*head_dim+d]=half_value(half_bits(k[314*head_dim+d]+0.8f*q[d]));
    std::array<std::vector<uint8_t>,4> slots;for(auto& s:slots)s.assign(rows*row_bytes,0x5a);
    auto before=slots[1];std::vector<uint8_t> vv(rows*row_bytes,0);
    // Separate slots; append in two slices and page-adjacent row offsets.
    for(size_t start:{size_t(0),size_t(600)})for(size_t r=start;r<(start?rows:600);++r){
        assert(encode_row(k.data()+r*head_dim,slots[0].data(),rows,r));
        assert(encode_row(v.data()+r*head_dim,vv.data(),rows,r));
    }
    assert(slots[1]==before&&slots[2]==before&&slots[3]==before);
    auto origin=slots[0];assert(!encode_row(k.data(),slots[0].data(),rows,rows));assert(slots[0]==origin);
    for(size_t r=0;r<rows;++r){assert(decode_row(slots[0].data(),packed_k.data()+r*head_dim,rows,r));assert(decode_row(vv.data(),packed_v.data()+r*head_dim,rows,r));}
    auto attention=[&](const std::vector<float>& kk,const std::vector<float>& value,bool sparse){
        std::vector<float> out(head_dim,0);std::vector<double> score;
        double max=-INFINITY;
        for(size_t r=0;r<rows;r+=sparse?2:1){double d=0;for(size_t i=0;i<head_dim;++i)d+=double(q[i])*kk[r*head_dim+i]/16.0;score.push_back(d);max=std::max(max,d);}
        double sum=0;for(auto& z:score){z=std::exp(z-max);sum+=z;}
        size_t s=0;for(size_t r=0;r<rows;r+=sparse?2:1,++s)for(size_t i=0;i<head_dim;++i)out[i]+=float(score[s]/sum*value[r*head_dim+i]);return out;
    };
    double cd=cosine(attention(k,v,false),attention(packed_k,packed_v,false));
    double cs=cosine(attention(k,v,true),attention(packed_k,packed_v,true));
    std::printf("CPU synthetic K/V cosine %.9f %.9f, dense/sparse attention %.9f %.9f\n",cosine(k,packed_k),cosine(v,packed_v),cd,cs);
    // Existing CUDA same-format test threshold, not a new model quality gate.
    assert(cd>0.985&&cs>0.985);
    std::puts("PASS CPU synthetic wire ABI/slot bounds/offset/attention; Metal and real model NOT_VERIFIED");
}
