// Experimental standalone Q4_0 KV primitives; not wired into production QSA.
kernel void kv4_rotate(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float a[256];
    a[i]=src[row*256+i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=1;h<256;h*=2){
        float x=a[i], y=a[i^h];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[i]=(i&h)?y-x:x+y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    dst[row*256+i]=a[i]/16.0f;
}
kernel void kv4_pack(device const float* src [[buffer(0)]], device uchar* dst [[buffer(1)]], uint b [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float a[32];
    a[i]=src[b*32+i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m=a[0];
    for(uint j=1;j<32;j++) if(abs(a[j])>abs(m)||(abs(a[j])==abs(m)&&a[j]>m)) m=a[j];
    float d=m/-8.0f, inv=d!=0?1.0f/d:0;
    if(i==0){ushort bits=as_type<ushort>(half(d)); dst[b*18]=uchar(bits);dst[b*18+1]=uchar(bits>>8);}
    if(i<16){uint lo=uint(clamp(int(a[i]*inv+8.5f),0,15)); uint hi=uint(clamp(int(a[i+16]*inv+8.5f),0,15));dst[b*18+2+i]=uchar(lo|(hi<<4));}
}
kernel void kv4_unpack(device const uchar* src [[buffer(0)]], device float* dst [[buffer(1)]], uint b [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    ushort bits=ushort(src[b*18])|(ushort(src[b*18+1])<<8);
    uchar q=src[b*18+2+(i%16)];
    int v=int(i<16?q&15:q>>4)-8;
    dst[b*32+i]=float(as_type<half>(bits))*float(v);
}
// Reference sparse attention: rotated queries, packed K/V, rotated output.
// One group per query; bounded threadgroup scratch, never expands the cache.
static inline float kv4_load(device const uchar* p,uint i){
    uint b=i/32,j=i%32;
    ushort bits=ushort(p[b*18])|(ushort(p[b*18+1])<<8);
    uchar q=p[b*18+2+j%16];
    return float(as_type<half>(bits))*float(int(j<16?q&15:q>>4)-8);
}
kernel void kv4_attn_ref(device const float* q [[buffer(0)]],device const uchar* k [[buffer(1)]],device const uchar* v [[buffer(2)]],device const uint* ids [[buffer(3)]],device float* out [[buffer(4)]],constant uint& count [[buffer(5)]],uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    threadgroup float scratch[256];
    float m=-INFINITY,l=0,acc=0;
    for(uint t=0;t<count;t++){
        uint cell=ids[t];
        scratch[i]=q[row*256+i]*kv4_load(k+cell*144,i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint h=128;h>0;h/=2){
            if(i<h)scratch[i]+=scratch[i+h];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float s=scratch[0]/16.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm=max(m,s),alpha=exp(m-nm),beta=exp(s-nm);
        acc=acc*alpha+beta*kv4_load(v+cell*144,i);l=l*alpha+beta;m=nm;
    }
    out[row*256+i]=count?acc/l:0;
}
// SIMD reduction variant: one group per query, eight SIMD groups.
kernel void kv4_attn_simd(device const float* q [[buffer(0)]],device const uchar* k [[buffer(1)]],device const uchar* v [[buffer(2)]],device const uint* ids [[buffer(3)]],device float* out [[buffer(4)]],constant uint& count [[buffer(5)]],uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[8];
    float m=-INFINITY,l=0,acc=0,qi=q[row*256+i];
    for(uint t=0;t<count;t++){
        uint cell=ids[t];
        float z=simd_sum(qi*kv4_load(k+cell*144,i));
        if(lane==0)partial[sg]=z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s=0;for(uint j=0;j<8;j++)s+=partial[j];s/=16.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm=max(m,s),alpha=exp(m-nm),beta=exp(s-nm);
        acc=acc*alpha+beta*kv4_load(v+cell*144,i);l=l*alpha+beta;m=nm;
    }
    out[row*256+i]=count?acc/l:0;
}
// Split-K prototype: independent sparse chunks and stable softmax merge.
kernel void kv4_attn_split(device const float* q [[buffer(0)]],device const uchar* k [[buffer(1)]],device const uchar* v [[buffer(2)]],device const uint* ids [[buffer(3)]],device float* out [[buffer(4)]],constant uint& count [[buffer(5)]],uint2 g [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]],ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]){
    threadgroup float partial[8];
    uint chunks=(count+63)/64;
    float m=-INFINITY,l=0,acc=0,qi=q[g.x*256+i];
    for(uint t=g.y*64;t<min(count,(g.y+1)*64);t++){
        uint cell=ids[t];float z=simd_sum(qi*kv4_load(k+cell*144,i));
        if(lane==0)partial[sg]=z;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float s=0;for(uint j=0;j<8;j++)s+=partial[j];s/=16;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nm=max(m,s),alpha=exp(m-nm),beta=exp(s-nm);
        acc=acc*alpha+beta*kv4_load(v+cell*144,i);l=l*alpha+beta;m=nm;
    }
    uint off=(g.x*chunks+g.y)*258;
    out[off+i]=acc;if(i==0){out[off+256]=m;out[off+257]=l;}
}
kernel void kv4_attn_merge(device const float* part [[buffer(0)]],device float* out [[buffer(1)]],constant uint& chunks [[buffer(2)]],uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    float m=-INFINITY,l=0,acc=0;
    for(uint c=0;c<chunks;c++){
        uint off=(row*chunks+c)*258;float cm=part[off+256],nm=max(m,cm),a=exp(m-nm),b=exp(cm-nm);
        acc=acc*a+part[off+i]*b;l=l*a+part[off+257]*b;m=nm;
    }
    out[row*256+i]=chunks?acc/l:0;
}
