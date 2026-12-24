// Offline, single-threaded GGUF v3 BF16 matrix -> Q8_0 conversion.
// Uses Strata's existing ggml-derived scalar reference quantizer, not activation SIMD.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/fp16.hpp"
#include <array>
#include <bit>
#include <cerrno>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
using namespace strata;
using namespace strata::quant;
using U=uint64_t;
constexpr U kHeaderCap=4*1024*1024, kChunk=1*1024*1024;
void require(bool b,const char* e){if(!b) throw std::runtime_error(e);}
U plus(U a,U b){require(a<=UINT64_MAX-b,"addition overflow");return a+b;}
U mul(U a,U b){require(!a||b<=UINT64_MAX/a,"multiplication overflow");return a*b;}
U alignup(U a,U b){return plus(a,b-1)/b*b;}
template<class T> void put(std::vector<uint8_t>& v,size_t p,T x){require(p<=v.size()&&sizeof(T)<=v.size()-p,"header patch bounds");memcpy(v.data()+p,&x,sizeof x);}
template<class T> void append(std::vector<uint8_t>&v,T x){const size_t p=v.size();v.resize(p+sizeof(T));put(v,p,x);}
void kv_u32(std::vector<uint8_t>&v,const std::string& k,uint32_t x){append(v,U(k.size()));v.insert(v.end(),k.begin(),k.end());append(v,uint32_t(4));append(v,x);}
struct F{FILE* f;F(const char* p,const char* m):f(fopen(p,m)){require(f,"cannot open file (output must not exist)");}~F(){if(f) fclose(f);}F(const F&)=delete; void finish(){require(fflush(f)==0,"flush failed");require(fsync(fileno(f))==0,"fsync failed");int r=fclose(f);f=nullptr;require(r==0,"close failed");}};
void readn(F&f,void*p,size_t n){require(fread(p,1,n,f.f)==n,"short read");}
void writen(F&f,const void*p,size_t n){require(fwrite(p,1,n,f.f)==n,"short write");}
void seek(F&f,U p){require(p<=INT64_MAX&&fseeko(f.f,p,SEEK_SET)==0,"seek failed");}
struct T {std::string name;std::vector<U> shape;uint32_t type; U off,inbytes,outbytes,outoff;size_t typepos,offsetpos;};
struct Plan {std::vector<uint8_t> header;std::vector<T> ts;U src_start,dst_start,bytes,align;unsigned nbf=0,nf=0;};
Plan plan(F&src,U filesize){
    std::vector<uint8_t> h(std::min(kHeaderCap,filesize));readn(src,h.data(),h.size());
    Cursor c(h.data(),h.size());
    require(c.read<uint32_t>()==0x46554747u&&c.read<uint32_t>()==3,"requires little-endian GGUF v3");
    U nt=c.read<U>(), nk=c.read<U>();require(nt>0&&nt<=4096&&nk<=4096,"header count bounds");
    U al=32; size_t ftype=0,qver=0; std::set<std::string> keys;
    for(U i=0;i<nk;i++){
        std::string k=c.str();require(keys.insert(k).second,"duplicate metadata key");
        auto type=(MetaType)c.read<uint32_t>();size_t p=c.pos();auto val=read_value(c,type);
        if(k=="general.alignment"){require(type==MetaType::U32,"alignment metadata type");al=val.u;}
        if(k=="general.file_type"){require(type==MetaType::U32&&val.u==32,"expected BF16 file type");ftype=p;}
        if(k=="general.quantization_version"){require(type==MetaType::U32&&val.u<=2,"unsupported quant version");qver=p;}
        require(k.rfind("split.",0)!=0,"split inputs not supported");
    }
    require(al>=1&&al<=4096&&(al&(al-1))==0,"invalid alignment");
    size_t directory=c.pos();Plan p{};p.align=al;U next=0;std::set<std::string> names;
    for(U i=0;i<nt;i++){
        T t{};t.name=c.str();require(names.insert(t.name).second,"duplicate tensor name");uint32_t nd=c.read<uint32_t>();require(nd>=1&&nd<=4,"bad dimensions");U n=1;for(unsigned j=0;j<nd;j++){U d=c.read<U>();require(d,"zero dimension");t.shape.push_back(d);n=mul(n,d);}
        t.typepos=c.pos();t.type=c.read<uint32_t>();t.offsetpos=c.pos();t.off=c.read<U>();
        require(t.off%al==0,"unaligned input tensor");
        if(t.type==0){t.inbytes=t.outbytes=mul(n,4);p.nf++;}
        else if(t.type==30){require(nd==2&&t.shape[0]%32==0,"BF16 tensor not a valid Q8_0 matrix");t.inbytes=mul(n,2);t.outbytes=mul(n/32,34);p.nbf++;}
        else require(false,"unsupported input tensor type");
        t.outoff=alignup(next,al);next=plus(t.outoff,t.outbytes);p.ts.push_back(t);
    }
    p.src_start=alignup(c.pos(),al);require(p.src_start<=filesize,"source header outside file");
    std::vector<std::pair<U,U>> ranges;
    for(auto&t:p.ts){U end=plus(t.off,t.inbytes);require(end<=filesize-p.src_start,"tensor outside file");ranges.push_back({t.off,end});}
    std::sort(ranges.begin(),ranges.end());for(size_t i=1;i<ranges.size();i++)require(ranges[i-1].second<=ranges[i].first,"overlapping tensors");
    require(p.nbf,"no BF16 matrices");
    // Copy raw metadata including all arrays, unchanged except canonical file type and quantization version.
    p.header.assign(h.begin(),h.begin()+directory);
    if(ftype) put(p.header,ftype,uint32_t(7)); else {kv_u32(p.header,"general.file_type",7);nk++;}
    if(qver) put(p.header,qver,uint32_t(2)); else {kv_u32(p.header,"general.quantization_version",2);nk++;}
    put(p.header,16,nk);
    size_t shift=p.header.size()-directory;
    p.header.insert(p.header.end(),h.begin()+directory,h.begin()+c.pos());
    for(auto&t:p.ts){if(t.type==30)put(p.header,t.typepos+shift,uint32_t(8));put(p.header,t.offsetpos+shift,t.outoff);}
    p.dst_start=alignup(p.header.size(),al);p.header.resize(p.dst_start,0);p.bytes=plus(p.dst_start,alignup(next,al));return p;
}
void convert(F&src,F&dst,const Plan&p){
    writen(dst,p.header.data(),p.header.size());
    std::vector<uint8_t> raw(kChunk),q(kChunk/64*34);std::vector<float> f(kChunk/2);
    std::array<uint8_t,4096> zero{};U out=0;
    for(const auto&t:p.ts){
        writen(dst,zero.data(),t.outoff-out);seek(src,plus(p.src_start,t.off));
        U remain=t.inbytes;
        while(remain){size_t n=std::min(remain,kChunk);readn(src,raw.data(),n);
            if(t.type==0)writen(dst,raw.data(),n);
            else {
                require(n%64==0,"bad block chunk");
                for(size_t i=0;i<n/2;i++){uint16_t b;memcpy(&b,raw.data()+i*2,2);f[i]=f32_from_bits(uint32_t(b)<<16);require(std::isfinite(f[i]),"nonfinite BF16 source");}
                for(size_t j=0;j<n/2;j+=32){float a=0;for(size_t k=j;k<j+32;k++)a=std::max(a,std::fabs(f[k]));float d=a/127.0f;require(std::isfinite(fp16_to_fp32(fp32_to_fp16(d)))&&(!d||std::isfinite(1.0f/d)),"unsafe Q8 scale");}
                quantize_q8_0_ref(f.data(),q.data(),n/2);writen(dst,q.data(),n/64*34);
            }
            remain-=n;
        }
        out=plus(t.outoff,t.outbytes);fprintf(stdout,"tensor %s %u->%u bytes %llu->%llu\n",t.name.c_str(),t.type,t.type==30?8:t.type,(unsigned long long)t.inbytes,(unsigned long long)t.outbytes);
    }
    writen(dst,zero.data(),p.bytes-p.dst_start-out);dst.finish();
}
int main(int argc,char**argv){
 try{
    require(std::endian::native==std::endian::little,"little endian only");
    require(argc==3||argc==4,"usage: convert --plan INPUT | convert --convert INPUT NEW_OUTPUT");
    bool planning=std::string(argv[1])=="--plan";require((planning&&argc==3)||(!planning&&std::string(argv[1])=="--convert"&&argc==4),"invalid arguments");
    F src(argv[2],"rb");struct stat before{},after{};require(fstat(fileno(src.f),&before)==0&&S_ISREG(before.st_mode)&&before.st_size>0,"input must be nonempty regular file");
    Plan p=plan(src,before.st_size);
    printf("PLAN F32=%u BF16->Q8_0=%u input=%llu output=%llu header=%llu->%llu alignment=%llu\n",p.nf,p.nbf,(unsigned long long)before.st_size,(unsigned long long)p.bytes,(unsigned long long)p.src_start,(unsigned long long)p.dst_start,(unsigned long long)p.align);
    if(!planning){
        std::string path=argv[3];size_t slash=path.rfind('/');std::string dir=slash==std::string::npos?".":(slash==0?"/":path.substr(0,slash));struct statvfs v{};require(statvfs(dir.c_str(),&v)==0&&mul(v.f_bavail,v.f_frsize)>=plus(p.bytes,4ULL*1024*1024*1024),"output disk space + 4GiB reserve unavailable");
        F dst(argv[3],"wbx");convert(src,dst,p);
        require(fstat(fileno(src.f),&after)==0&&before.st_size==after.st_size&&before.st_mtime==after.st_mtime,"source changed during conversion");
        puts("CONVERT_COMPLETE: candidate only; verify independently before use");
    }
    return 0;
 }catch(const std::exception&e){fprintf(stderr,"FAIL %s; any partial output remains unaccepted\n",e.what());return 1;}
}
