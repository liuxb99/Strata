#include "glimmer_gguf.hpp"
#include "metal/glimmer_mapped_view.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <memory>
#include <unordered_set>
#include <unordered_map>
#include <new>
#include <chrono>
#include <unistd.h>
using namespace strata::glimmer;
using namespace strata::glimmer::metal;
template<class T> void v(std::ofstream& s,T a){s.write(reinterpret_cast<const char*>(&a),sizeof(a));}
void txt(std::ofstream& s,const std::string& x){v<uint64_t>(s,x.size());s.write(x.data(),x.size());}
struct FaultMap {
    std::unordered_map<int,int> inner; bool fail=false;
    auto emplace(int k,int v) {
        if (fail) throw std::bad_alloc();
        return inner.emplace(k,v);
    }
};
struct FaultSet {
    std::unordered_set<int> inner; bool fail=false;
    auto insert(int k) {
        if (fail) throw std::bad_alloc();
        return inner.insert(k);
    }
    void erase(std::unordered_set<int>::iterator i){inner.erase(i);}
};
int main(int argc,char** argv){
    assert(argc==4);
    // Own inert FIFO with no writer. O_NONBLOCK on the mapped-mode open
    // ensures a regular-file->FIFO substitution cannot hang the loader.
    assert(::mkfifo(argv[3],0600)==0);
    detail::MappedFile fifo;
    std::string ferr;
    auto before=std::chrono::steady_clock::now();
    assert(!fifo.open(argv[3],true,ferr,true));
    assert(std::chrono::steady_clock::now()-before<std::chrono::seconds(1));
    assert(!fifo.is_mapped() && !fifo.sealed_identity_valid());
    std::cout<<"OWNED_FIFO_NONBLOCK_REJECT_PASS\n";
    size_t checked=9;
    assert(checked_size_add(1,2,checked) && checked==3);
    assert(!checked_size_add(SIZE_MAX,1,checked) && checked==3);
    FaultSet live; FaultMap ranges;
    // CPU no-leak controls: local strong owner is released on throw; neither
    // registry may keep an owner key before native bridge-retain.
    for (int phase=0;phase<2;++phase) {
        auto held=std::make_shared<int>(12);std::weak_ptr<int> weak=held;
        live.fail=(phase==0); ranges.fail=(phase==1);
        bool denied=false;
        try { (void)insert_mapped_registration(live,ranges,5,7); }
        catch (const std::bad_alloc&){denied=true;}
        held.reset();assert(denied && weak.expired() && live.inner.empty() && ranges.inner.empty());
    }
    live.fail=false;ranges.fail=false;
    ranges.inner.emplace(5,9);assert(!insert_mapped_registration(live,ranges,5,7));
    assert(live.inner.empty() && ranges.inner.at(5)==9);
    assert(insert_mapped_registration(live,ranges,6,7));
    assert(!insert_mapped_registration(live,ranges,6,9) && ranges.inner.at(6)==7);
    assert(live.inner.size()==1&&ranges.inner.size()==2);
    const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    assert(page>=4096);
    MappedTensorSpan a;
    assert(mapped_tensor_span(8*page, page+32,page*2+64,page,8*page,a));
    assert(a.begin==page && a.offset==32 && a.length==3*page);
    assert(mapped_tensor_span(8*page,page,page,page,8*page,a) && a.length==page && a.offset==0);
    assert(!mapped_tensor_span(8*page,page+1,page,page,8*page,a));
    assert(!mapped_tensor_span(8*page,page,0,page,8*page,a));
    assert(!mapped_tensor_span(8*page,page,page,0,8*page,a));
    assert(!mapped_tensor_span(8*page,page,page,3000,8*page,a));
    assert(!mapped_tensor_span(8*page,page,page,page,page-1,a));
    assert(!mapped_tensor_span(8*page-1,7*page,32,page,8*page,a));
    assert(!mapped_tensor_span(UINT64_MAX,UINT64_MAX-31,64,page,8*page,a));
    assert(mapped_ranges_overlap(page,page,2*page-1,page));
    assert(!mapped_ranges_overlap(page,page,2*page,page));
    assert(mapped_ranges_overlap(2*page-1,page,page,page));
    assert(!mapped_ranges_overlap(page,0,page,page));
    // Self-generated tiny, padded GGUF; never touches actual user weights.
    constexpr uint64_t payload=64*128*4;
    {
        std::ofstream f(argv[1],std::ios::binary|std::ios::trunc);
        f.write("GGUF",4);v<uint32_t>(f,3);v<uint64_t>(f,1);v<uint64_t>(f,1);
        txt(f,"general.alignment");v<uint32_t>(f,4);v<uint32_t>(f,32);
        txt(f,"toy.weight");v<uint32_t>(f,2);v<uint64_t>(f,64);v<uint64_t>(f,128);
        v<uint32_t>(f,0);v<uint64_t>(f,32);
        auto pos=static_cast<size_t>(f.tellp());while(pos%32){f.put(0);++pos;}
        for(int i=0;i<32;++i){f.put(0);++pos;}
        for(uint64_t i=0;i<payload;++i){f.put(static_cast<char>(i%251));++pos;}
        while(pos%page){f.put(0);++pos;}
        assert(f.good());
    }
    auto gm=std::make_shared<GgufReader>(GgufReader::open(argv[1],true,true));
    const auto& sh=gm->shard(0);const auto* t=gm->find_tensor("toy.weight");
    assert(t && sh.mapped_base() && gm->tensor_in_bounds(*t,0) && sh.sealed_identity_valid());
    std::vector<uint8_t> header(sh.data_start());
    assert(sh.read_sealed_header(header.data(),header.size()));
    assert(std::memcmp(header.data(),sh.mapped_base(),header.size())==0);
    assert(!sh.read_sealed_header(header.data(),header.size()-1));
    int writer=::open(argv[1],O_RDWR);assert(writer>=0);
    assert(::flock(writer,LOCK_EX|LOCK_NB)!=0);::close(writer);
    assert(mapped_tensor_span(sh.file_size(),sh.data_start()+t->offset,payload,page,8*page,a));
    auto* direct=gm->tensor_data_ptr("toy.weight");assert(direct==sh.mapped_base()+a.begin+a.offset);
    std::vector<uint8_t> copy;gm->read_tensor_bytes("toy.weight",copy);
    assert(copy.size()==payload && std::memcmp(copy.data(),direct,payload)==0);
    std::weak_ptr<GgufReader> life=gm;std::shared_ptr<const void> retained=gm;gm.reset();
    assert(!life.expired() && direct[1234]==1234%251);
    retained.reset();assert(life.expired());
    auto no_map=GgufReader::open(argv[1],false,true);assert(!no_map.shard(0).mapped_base() && !no_map.tensor_data_ptr("toy.weight"));
    std::vector<uint8_t> fallback;no_map.read_tensor_bytes("toy.weight",fallback);assert(fallback==copy);
    { std::ifstream in(argv[1],std::ios::binary);std::ofstream out(argv[2],std::ios::binary);out<<in.rdbuf();assert(out.good()); }
    auto mutable_fixture=GgufReader::open(argv[2],true,true);
    assert(mutable_fixture.shard(0).sealed_identity_valid());
    // Only a self-owned negative fixture; demonstrates advisory flock is
    // not a guarantee against a writer who does not cooperate.
    int uncooperative=::open(argv[2],O_WRONLY);assert(uncooperative>=0);
    const char b='X';assert(::pwrite(uncooperative,&b,1,0)==1);assert(::fsync(uncooperative)==0);::close(uncooperative);
    assert(!mutable_fixture.shard(0).sealed_identity_valid());
    assert(!mutable_fixture.shard(0).read_sealed_header(header.data(),header.size()));
    std::cout<<"TRANSACTION_FAILURE_INJECTION_AND_HELD_IDENTITY_NEGATIVE_PASS\n";
    std::cout<<"CPU_SPAN_AND_REAL_TINY_GGUF_PARITY_PASS; map lifetime, alignment, overflow, overlap, no-map copy\n";
}
