// R8.1b K1 research fragment, append after reviewed base nc_kernels.metal.
// New symbols only; no existing dispatch or library change. Real GPU NOT_VERIFIED.
// FP32 full-width M=NT. Arithmetic for each (row,t) mirrors original Q8 T1:
// d * (dot(w_a,a)+dot(w_b,b)) through fma, same superblock order, same simd_sum.
template <int NT, int RL>
inline void nc_k1_q8_dot(device const uchar* W, uint row0, uint rows, uint K,
                         device const float* x, uint ldx, uint lane,
                         thread float (&acc)[RL][NT]) {
    const uint nsb=K>>8;
    const ulong rb=ulong(nsb)*272ul;
    const uint ib=lane>>2,l=lane&3u,boff=ib*34u,qoff=2u+l*8u,xo=lane*8u;
#pragma clang loop unroll(full)
    for(int r=0;r<RL;r++)
#pragma clang loop unroll(full)
        for(int t=0;t<NT;t++)acc[r][t]=0.0f;

    // Row tails clamp reads to a known present row; invalid outputs discarded.
    // Every group has >=1 valid row by caller guard. No extra padded weight.
    for(uint sb=0;sb<nsb;sb++){
        float d[RL];float4 wa[RL],wb[RL];
#pragma clang loop unroll(full)
        for(int r=0;r<RL;r++){
            const uint row=min(row0+uint(r),rows-1u);
            device const uchar* b=W+ulong(row)*rb+ulong(sb)*272ul+boff;
            d[r]=nc_f16_2b(b);
            device const char2* q=(device const char2*)(b+qoff);
            wa[r]=float4(float2(q[0]),float2(q[1]));
            wb[r]=float4(float2(q[2]),float2(q[3]));
        }
        const uint xbase=sb*256u+xo;
#pragma clang loop unroll(full)
        for(int t=0;t<NT;t++){
            device const float4* xp=(device const float4*)(x+ulong(t)*ldx+xbase);
            const float4 a=xp[0],b=xp[1];
#pragma clang loop unroll(full)
            for(int r=0;r<RL;r++)
                acc[r][t]=fma(d[r],dot(wa[r],a)+dot(wb[r],b),acc[r][t]);
        }
    }
#pragma clang loop unroll(full)
    for(int r=0;r<RL;r++)
#pragma clang loop unroll(full)
        for(int t=0;t<NT;t++)acc[r][t]=simd_sum(acc[r][t]);
}

template <int NT,int RL>
kernel void nc_gemv_q8_rb(device const uchar* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],constant GemvP& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    if(p.code!=NC_Q8_0||p.M!=uint(NT)||tg.y!=0u||!p.rows||!p.K||(p.K&255u)||
       p.ldx<p.K||p.ldy<p.rows||p.acc>1u||p.pad>1u)return;
    const uint row0=(tg.x*4u+sg)*uint(RL);
    if(row0>=p.rows)return;
    float acc[RL][NT];
    nc_k1_q8_dot<NT,RL>(W,row0,p.rows,p.K,x,p.ldx,lane,acc);
    if(lane==0u){
#pragma clang loop unroll(full)
        for(int r=0;r<RL;r++){
            const uint row=row0+uint(r);
            if(row>=p.rows)continue;
#pragma clang loop unroll(full)
            for(int t=0;t<NT;t++){
                device float* o=y+ulong(t)*p.ldy+row;
                const float v=p.pad?nc_relu2(acc[r][t]):acc[r][t];
                o[0]=p.acc?(o[0]+v):v;
            }
        }
    }
}
template <int NT,int RL>
kernel void nc_multi_gemv6_q8_rb(device const uchar* W [[buffer(0)]],
                          device const float* x0 [[buffer(1)]],device const float* x1 [[buffer(2)]],
                          device float* y [[buffer(3)]],constant MultiP6& p [[buffer(4)]],
                          device const uchar* e8p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    (void)e8p; // ABI-compatible only; Q8 does not consume IQ lookup tables.
    if(p.M!=uint(NT)||tg.y!=0u||p.njobs<1u||p.njobs>6u||p.jobs[0].tile0!=0u)return;
    uint j=0u;
    for(uint i=1u;i<p.njobs;i++)if(tg.x>=p.jobs[i].tile0)j=i;
    const MJob jb=p.jobs[j];
    if(jb.code!=NC_Q8_0||jb.xsel>1u||!jb.rows||!jb.K||(jb.K&255u)||jb.pad0!=0u||
       jb.ldy<jb.rows||jb.y_off>jb.ldy-jb.rows)return;
    const uint ldx=jb.xsel?p.ldx1:p.ldx0;
    if(ldx<jb.K||tg.x<jb.tile0)return;
    const uint row0=((tg.x-jb.tile0)*4u+sg)*uint(RL);
    if(row0>=jb.rows)return;
    device const float* x=jb.xsel?x1:x0;
    device const uchar* w=W+(ulong(jb.w_hi)<<32|ulong(jb.w_lo));
    float acc[RL][NT];nc_k1_q8_dot<NT,RL>(w,row0,jb.rows,jb.K,x,ldx,lane,acc);
    if(lane==0u){
#pragma clang loop unroll(full)
        for(int r=0;r<RL;r++){
            const uint row=row0+uint(r);
            if(row>=jb.rows)continue;
#pragma clang loop unroll(full)
            for(int t=0;t<NT;t++)y[ulong(t)*jb.ldy+jb.y_off+row]=acc[r][t];
        }
    }
}
// Explicit widths and row blocking. No generic NT8 partial-width fallback.
#define NC_K1_EXPORT(N,R) \
template [[host_name("nc_gemv_q8_rb" #R "_m" #N)]] kernel void nc_gemv_q8_rb<N,R>(device const uchar*,device const float*,device float*,constant GemvP&,uint2,uint,uint); \
template [[host_name("nc_multi_gemv6_q8_rb" #R "_m" #N)]] kernel void nc_multi_gemv6_q8_rb<N,R>(device const uchar*,device const float*,device const float*,device float*,constant MultiP6&,device const uchar*,uint2,uint,uint);
#define NC_K1_WIDTHS(R) NC_K1_EXPORT(1,R) NC_K1_EXPORT(2,R) NC_K1_EXPORT(3,R) NC_K1_EXPORT(4,R) NC_K1_EXPORT(5,R) NC_K1_EXPORT(6,R) NC_K1_EXPORT(7,R) NC_K1_EXPORT(8,R)
NC_K1_WIDTHS(2)
NC_K1_WIDTHS(4)
NC_K1_WIDTHS(8)
#undef NC_K1_WIDTHS
#undef NC_K1_EXPORT
