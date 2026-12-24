// Native bounded CPU row-parallel softmax. Exact same per-row exp/division
// types and double accumulation order as the legacy Pixtral forward path.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cfenv>
#include <cstddef>
#include <dispatch/dispatch.h>
#include <limits>
#include <string_view>
namespace strata::nemochonk {
enum class NcCpuSoftmaxError : uint8_t { None, BadShape, Nonfinite, InvalidTotal, RoundingMismatch };
inline bool nc_cpu_softmax_threads(const char* env,unsigned& count) {
    if(!env||std::string_view(env)=="1"){count=1;return true;}
    if(std::string_view(env)=="2"){count=2;return true;}
    if(std::string_view(env)=="4"){count=4;return true;}
    return false;
}
inline NcCpuSoftmaxError nc_cpu_softmax_row(float* row,uint32_t N) {
    float mx=-INFINITY;for(uint32_t c=0;c<N;++c){if(!std::isfinite(row[c]))return NcCpuSoftmaxError::Nonfinite;mx=std::max(mx,row[c]);}
    double total=0;for(uint32_t c=0;c<N;++c){row[c]=std::exp(row[c]-mx);total+=row[c];}
    if(!(total>0)||!std::isfinite(total))return NcCpuSoftmaxError::InvalidTotal;
    for(uint32_t c=0;c<N;++c)row[c]/=float(total);
    return NcCpuSoftmaxError::None;
}
inline NcCpuSoftmaxError nc_cpu_softmax_tile(float* score,uint32_t m,uint32_t N,unsigned workers) {
    if(!score||!m||m>128||!N||N>12100||size_t(m)>std::numeric_limits<size_t>::max()/N||(workers!=1&&workers!=2&&workers!=4))
        return NcCpuSoftmaxError::BadShape;
    if(workers==1||m==1){
        for(uint32_t r=0;r<m;++r){auto err=nc_cpu_softmax_row(score+size_t(r)*N,N);if(err!=NcCpuSoftmaxError::None)return err;}
        return NcCpuSoftmaxError::None;
    }
    struct Task {
        float* score;uint32_t rows,cols,workers;int round;
        std::array<NcCpuSoftmaxError,4> errors{};
    } task{score,m,N,std::min<unsigned>(workers,m),std::fegetround(),{}};
    // Synchronous join; exactly <=4 shards, one writer per disjoint contiguous
    // row range, no data race. Queue cannot overlap PV or score-buffer reuse.
    dispatch_apply_f(task.workers,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),&task,
        [](void* ptr,size_t i){
            auto& t=*static_cast<Task*>(ptr);
            if(std::fegetround()!=t.round){t.errors[i]=NcCpuSoftmaxError::RoundingMismatch;return;}
            const uint32_t begin=uint32_t(i*t.rows/t.workers),end=uint32_t((i+1)*t.rows/t.workers);
            for(uint32_t r=begin;r<end;++r) {
                auto err=nc_cpu_softmax_row(t.score+size_t(r)*t.cols,t.cols);
                if(err!=NcCpuSoftmaxError::None){t.errors[i]=err;return;}
            }
        });
    // Original row order determines earliest error among contiguous shards.
    for(unsigned i=0;i<task.workers;++i)if(task.errors[i]!=NcCpuSoftmaxError::None)return task.errors[i];
    return NcCpuSoftmaxError::None;
}
}
