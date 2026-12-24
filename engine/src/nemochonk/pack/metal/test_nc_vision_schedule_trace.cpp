// CPU only: synthetic seconds, not evidence of actual Metal scheduling.
#include "nc_vision_schedule_trace.hpp"
#include <cassert>
#include <cmath>
#include <limits>
using namespace strata::nemochonk;
int main(){
    VisionScheduleTrace t;
    t.add({0,VisionCBStage::Linear,1.000,1.001,1.002,1.008,1.005,1.007,4});
    auto& s=t.stats[0];assert(s.count==1&&s.bad_axis==0);
    auto eq=[](double a,double b){return std::abs(a-b)<1e-7;};
    assert(eq(s.encode.sum_us,1000)&&eq(s.commit.sum_us,1000)&&eq(s.queue_lower.sum_us,3000)&&eq(s.gpu.sum_us,2000)&&eq(s.wake_after_commit.sum_us,1000));
    assert(eq(s.queue_lower.sum_us+s.gpu_remaining.sum_us+s.wake_after_commit.sum_us,s.post_commit_wait.sum_us));
    t.add({0,VisionCBStage::Linear,2,2.001,2.004,2.008,2.002,2.003,4}); // GPU finishes inside commit()
    assert(eq(s.commit_gpu_overlap.sum_us,1000)&&eq(s.gpu_remaining.sum_us,2000));
    assert(eq(s.queue_lower.sum_us+s.gpu_remaining.sum_us+s.wake_after_commit.sum_us,s.post_commit_wait.sum_us));
    t.add({0,VisionCBStage::Linear,3,4,5,6,2,3,4}); // invalid axis
    t.add({0,VisionCBStage::Linear,3,4,5,6,0,0,4}); // missing timestamps
    t.add({0,VisionCBStage::Linear,3,2,5,6,4,5,4}); // invalid CPU order
    t.add({0,VisionCBStage::Linear,3,4,5,6,4,5,5}); // CB error
    assert(s.count==6&&s.bad_axis==3&&s.bad_cpu==1&&s.bad_gpu==1&&s.failed==1);
    for(int i=0;i<10000;++i)t.add({0,VisionCBStage::AttentionFused,1,2,3,5,3,4,4});
    assert(t.kept==128&&t.count==10006&&t.stats[size_t(VisionCBStage::AttentionFused)].count==10000);
    for(size_t i=0;i<t.kept;++i){assert(t.samples[i].seq>=1&&t.samples[i].seq<=t.count);for(size_t j=0;j<i;++j)assert(t.samples[i].seq!=t.samples[j].seq);}
    TextScheduleTrace a,b;a.reset(99);b.reset(100);
    a.add(1,2,2.2,4);a.add(1.5,3,3.1,4);a.add(4,5,5.1,4);
    assert(a.count==3&&a.overlap==1&&eq(a.union_us,3e6)&&a.gap.n==1&&eq(a.gap.sum_us,1e6));
    a.add(0,0,0,4);a.add(2,3,3.1,4);assert(a.bad==1&&a.out_of_order==1&&b.count==0);
    a.reset(101);assert(a.count==0&&a.rid==101);
    ScheduleHist h;h.add(0);h.add(1.5);h.add(7.1);h.add(std::numeric_limits<double>::infinity());assert(h.n==3&&h.upper(.5)==2&&h.upper(.95)==8);
    puts("PASS CPU-only schedule ledger: queue/wake partition, commit/GPU overlap, invalid clocks/status, 128-sample bound, text RID union/gap/reset, histogram");
}
