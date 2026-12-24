// R4 X1 research only: bounded offline greedy verify row0 capture.
// Existing completion fence precedes every record; no sampling changes.
#pragma once
#include <cstdio>
#include <cstdint>
#include <bit>
#include <limits>
#include <fcntl.h>
#include <unistd.h>
namespace ncx1 {
constexpr uint32_t vocab=262144, cap=64;
static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
struct RowMeta {uint32_t prompt,round,pos,draft,greedy;};
static_assert(sizeof(RowMeta)==20);
class Capture {
    FILE* f_=nullptr;
    uint32_t rows_=0,seen_=0;
    bool write(const void* p,size_t n){return f_&&std::fwrite(p,1,n,f_)==n;}
public:
    Capture()=default;
    Capture(const Capture&)=delete;
    Capture& operator=(const Capture&)=delete;
    ~Capture(){if(f_)std::fclose(f_);} // incomplete file never gets trailer
    bool open_new(const char* path){
        if(f_||!path||!*path)return false;
        const int fd=::open(path,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
        if(fd<0)return false;
        f_=::fdopen(fd,"wb");
        if(!f_){::close(fd);return false;}
        const uint32_t info[2]={vocab,cap};
        return write("NCX1V001",8)&&write(info,sizeof(info));
    }
    bool record(RowMeta meta,const float* logits){
        if(!f_||!meta.prompt||meta.draft>=vocab||meta.greedy>=vocab||!logits||seen_==UINT32_MAX)return false;
        ++seen_;
        if(rows_==cap)return true;
        if(!write("ROW1",4)||!write(&meta,sizeof(meta))||!write(logits,size_t(vocab)*4))return false;
        ++rows_;return true;
    }
    bool finish(){
        if(!f_||!rows_)return false;
        const uint32_t end[2]={rows_,seen_};
        bool ok=write("END1",4)&&write(end,sizeof(end))&&std::fflush(f_)==0;
        if(std::fclose(f_)!=0)ok=false;
        f_=nullptr;return ok;
    }
};
}
