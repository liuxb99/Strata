#include "nc_cpu_vision_prepared.hpp"
#include <cassert>
#include <cstdio>
#include <memory>
int main(){using namespace ncslot;VisionRetained pool;std::string err;bool stop=false;unsigned n=0;
 auto probe=[](const std::string&p,uint64_t,CpuVisionPlan& g,std::string&){g={p=="a"?2u:3u,p=="a"?3u:4u,28,56};return true;};
 auto encode=[&](const std::string&p,uint64_t b,std::vector<uint16_t>& rows,CpuVisionPlan& g,std::string&e){++n;probe(p,b,g,e);rows.assign(size_t(g.embeddings)*3072,uint16_t(p[0]));return true;};
 constexpr uint64_t budget=6*3072*2;
 auto a=prepare_cpu_vision(11,{1,10,2,10,3},{"a","b"},100,pool,budget,probe,encode,[&]{return stop;},err);
 assert(a&&n==2&&pool.used()==5*3072*2&&a->ids==std::vector<int>({1,10,10,13,2,10,10,10,13,3}));
 assert(a->spans[0].start==1&&a->spans[1].start==5&&a->spans[1].rows[0]=='b');
 auto b=prepare_cpu_vision(12,{1,10},{"a"},100,pool,budget,probe,encode,[&]{return stop;},err);
 assert(!b&&n==2&&pool.used()==5*3072*2); // retained budget cannot double charge
 auto target=std::move(a);assert(!a&&target->rid==11&&pool.used()==5*3072*2);
 target->release_rows_after_prefill();assert(!pool.used()&&target->spans.empty());target.reset();
 stop=true;b=prepare_cpu_vision(13,{1,10},{"a"},100,pool,budget,probe,encode,[&]{return stop;},err);assert(!b&&!pool.used());stop=false;
 auto bad=[&](const std::string&p,uint64_t m,std::vector<uint16_t>&r,CpuVisionPlan&g,std::string&e){encode(p,m,r,g,e);g.width++;return true;};
 b=prepare_cpu_vision(14,{10},{"a"},100,pool,budget,probe,bad,[&]{return stop;},err);assert(!b&&!pool.used());
 auto cancel=[&](const std::string&p,uint64_t m,std::vector<uint16_t>&r,CpuVisionPlan&g,std::string&e){encode(p,m,r,g,e);stop=true;return true;};
 b=prepare_cpu_vision(15,{10},{"a"},100,pool,budget,probe,cancel,[&]{return stop;},err);assert(!b&&!pool.used());stop=false;
 b=prepare_cpu_vision(16,{1,10},{"a"},4,pool,budget,probe,encode,[&]{return stop;},err);assert(!b&&!pool.used());
 b=prepare_cpu_vision(17,{10},{"a"},100,pool,budget,probe,encode,[&]{return stop;},err);assert(b&&pool.used());b.reset();assert(!pool.used());
 puts("PASS prepared CPU payload: exact multi-image ID10/13 expansion, row offsets/data; one move-only RID lease; blocked over-budget, cancellation before/after encoder, changed geometry/context; release after prefill or destruction");
}
