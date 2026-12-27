#include "glimmer_host_dequant.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;

// Independent raw-superblock reader follows candidate's g8 access layout,
// while stock host dequant_row iterates the 32-value affine groups.
static void group8(const uint8_t* row,int g8,float* out) {
    const uint8_t* b=row+(g8/32)*144;
    const int sub=(g8%32)/4;
    const int pair=sub/2, high=sub&1, offset=8*(g8%4);
    uint8_t scale=0, min=0;
    decode_k4_scale_min(sub,b+4,scale,min);
    const float d=fp16_bits_to_f32(rd_u16_le(b))*scale;
    const float m=-fp16_bits_to_f32(rd_u16_le(b+2))*min;
    for(int i=0;i<8;++i) {
        const unsigned q=(b[16+32*pair+offset+i]>>(high?4:0))&15;
        out[i]=std::fma(d,float(q),m);
    }
}
// CPU simulation of the cooperative shuffle mapping. Independent ordinary
// g8/host decoder is oracle. Every logical lane receives owner values exactly.
static void group8_coop_model(const uint8_t* row,int g8,float* out,bool wrong=false) {
    const int lane=g8%32;
    const uint8_t* blk=row+(g8/32)*144;
    const uint32_t ds=rd_u32_le(blk);
    const float d=fp16_bits_to_f32(uint16_t(ds&65535u));
    const float dmin=fp16_bits_to_f32(uint16_t(ds>>16));
    const int owner=lane&~3;
    uint8_t sc=0,mn=0;
    decode_k4_scale_min(owner>>2,blk+4,sc,mn);
    const uint32_t sm=uint32_t(sc)|(uint32_t(mn)<<8);
    const float dl=d*float(sm&255u),dm=-dmin*float((sm>>8)&255u);
    const int qowner=lane&~4;
    const int qoff=16+(qowner>>3)*32+(qowner&3)*8;
    const uint32_t q0=rd_u32_le(blk+qoff),q1=rd_u32_le(blk+qoff+4);
    const unsigned shift=wrong?((lane&4)?0:4):((lane&4)?4:0);
    for(unsigned j=0;j<4;++j) {
        out[j]=std::fma(dl,float((q0>>(8*j+shift))&15),dm);
        out[j+4]=std::fma(dl,float((q1>>(8*j+shift))&15),dm);
    }
}
static float dot8(const float*w,const float*x) {
    float s=std::fma(w[0],x[0],std::fma(w[1],x[1],std::fma(w[2],x[2],w[3]*x[3])));
    return std::fma(w[4],x[4],std::fma(w[5],x[5],std::fma(w[6],x[6],std::fma(w[7],x[7],s))));
}
static float reduce(std::array<float,32> a) {
    for(int d=16;d>0;d/=2) for(int j=0;j<d;++j) a[j]+=a[j+d];
    return a[0];
}
int main(){
    constexpr int K=768,N=73,NT=16,RB=K/256*144;
    std::mt19937 rng(10331);
    std::vector<uint8_t> raw(N*RB);
    std::vector<float> W(N*K),X(NT*K);
    for(auto&b:raw)b=uint8_t(rng());
    for(int r=0;r<N;++r) for(int b=0;b<K/256;++b) {
        // Finite exact dyadic scales, including zero and subnormal.
        constexpr uint16_t scales[]={0x0000,0x0001,0x2c00,0x3000,0x3400,0x3800};
        uint16_t d=scales[rng()%6], m=scales[rng()%6];
        std::memcpy(raw.data()+r*RB+b*144,&d,2);
        std::memcpy(raw.data()+r*RB+b*144+2,&m,2);
    }
    for(float&v:X)v=float(int(rng()%2049)-1024)/2048.0f;
    size_t dec=0,rows=0,coop=0,negative=0; double maxerr=0;
    for(int r=0;r<N;++r){
        assert(dequant_row(12,raw.data()+r*RB,W.data()+r*K,K));
        for(int g=0;g<K/8;++g){
            float v[8],c[8],bad[8];
            group8(raw.data()+r*RB,g,v);
            group8_coop_model(raw.data()+r*RB,g,c);
            group8_coop_model(raw.data()+r*RB,g,bad,true);
            for(int j=0;j<8;++j){
                assert(v[j]==W[r*K+8*g+j]);++dec;
                assert(std::memcmp(&v[j],&c[j],sizeof(float))==0);++coop;
                if(v[j]!=bad[j])++negative;
            }
        }
        for(int t=5;t<=NT;++t){
            std::array<std::array<float,32>,NT> tile{};
            for(int lane=0;lane<32;++lane) for(int g=lane;g<K/8;g+=32){
                float v[8];group8(raw.data()+r*RB,g,v);
                for(int a=0;a<t;++a) tile[a][lane]+=dot8(v,X.data()+a*K+8*g);
            }
            for(int a=0;a<t;++a) {
                std::array<float,32> one{};
                for(int lane=0;lane<32;++lane) for(int g=lane;g<K/8;g+=32)
                    one[lane]+=dot8(W.data()+r*K+8*g,X.data()+a*K+8*g);
                float f=reduce(tile[a]), f1=reduce(one);
                assert(std::memcmp(&f,&f1,sizeof(f))==0);
                double d=0,wn=0,xn=0;
                for(int k=0;k<K;++k){double w=W[r*K+k],x=X[a*K+k];d+=w*x;wn+=w*w;xn+=x*x;}
                maxerr=std::max(maxerr,std::abs(double(f)-d)/std::max(1.0,std::sqrt(wn*xn)));
                ++rows;
            }
        }
    }
    // NR2 analogue: load each X group once for both valid output rows,
    // including last odd row. Compare against independent stock-style
    // single-row evaluation with exact same per-lane FMA/reduction.
    size_t nr2rows=0;
    for(int r=0;r<N;r+=2) for(int t=5;t<=NT;++t) {
        std::array<std::array<float,32>,NT> pair0{}, pair1{};
        for(int lane=0;lane<32;++lane) for(int g=lane;g<K/8;g+=32) {
            float a[8], b[8];
            group8_coop_model(raw.data()+r*RB,g,a);
            if (r+1<N) group8_coop_model(raw.data()+(r+1)*RB,g,b);
            for(int j=0;j<t;++j) {
                const float* x=X.data()+j*K+8*g;
                pair0[j][lane]+=dot8(a,x);
                if (r+1<N) pair1[j][lane]+=dot8(b,x);
            }
        }
        for(int a=0;a<t;++a) for(int p=0;p<2 && r+p<N;++p) {
            std::array<float,32> one{};
            for(int lane=0;lane<32;++lane) for(int g=lane;g<K/8;g+=32)
                one[lane]+=dot8(W.data()+(r+p)*K+8*g,X.data()+a*K+8*g);
            const float got=reduce(p?pair1[a]:pair0[a]), expect=reduce(one);
            assert(std::memcmp(&got,&expect,sizeof(float))==0);
            ++nr2rows;
        }
    }
    assert(negative>0);
    std::printf("cooperative affine decode exact=%zu; mutated low/high mismatch=%zu; paired T1 exact=%zu; odd N=%d\n",coop,negative,nr2rows,N);
    assert(maxerr<1e-5);
    std::printf("CPU Q4_K decode=%zu exact values; shared rows=%zu bitwise same CPU reduction; normalized FP64 error=%.9g\n",dec,rows,maxerr);
}
