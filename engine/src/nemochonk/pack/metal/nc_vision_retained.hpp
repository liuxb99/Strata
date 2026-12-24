// Track only the independent host BF16 rows retained after shared GPU staging fences.
// The encoder is serialized elsewhere; concurrent slots may release rows independently.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
namespace ncslot {
class VisionRetained {
    std::atomic<uint64_t> total_{0};
public:
    uint64_t used() const {return total_.load(std::memory_order_acquire);}
    uint64_t remaining(uint64_t budget) const {auto n=used();return n<budget?budget-n:0;}
    bool hold(uint64_t bytes,uint64_t budget) {
        auto n=used();
        do {if(n>budget||bytes>budget-n)return false;}
        while(!total_.compare_exchange_weak(n,n+bytes,std::memory_order_acq_rel));
        return true;
    }
    void release(uint64_t bytes) {
        auto n=used();
        do {if(bytes>n)std::abort();}
        while(!total_.compare_exchange_weak(n,n-bytes,std::memory_order_acq_rel));
    }
};
class VisionRowsLease {
    VisionRetained* pool_;
    uint64_t bytes_=0;
public:
    explicit VisionRowsLease(VisionRetained* pool):pool_(pool){}
    VisionRowsLease(const VisionRowsLease&)=delete;
    VisionRowsLease& operator=(const VisionRowsLease&)=delete;
    ~VisionRowsLease(){release();}
    bool hold(uint64_t bytes,uint64_t budget) {
        if(bytes_||(!pool_&&bytes>budget))return false;
        if(pool_&&!pool_->hold(bytes,budget))return false;
        bytes_=bytes;return true;
    }
    void release(){if(pool_&&bytes_)pool_->release(bytes_);bytes_=0;}
    uint64_t bytes()const{return bytes_;}
};
}
