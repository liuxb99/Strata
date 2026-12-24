#include "nc_slot_row_abi.hpp"
#include <cassert>
#include <iostream>
int main() {
    using namespace ncslot;
    for(uint32_t ctx:{32768u,65536u,131072u,262144u}) {
        for(unsigned n:{1u,2u,4u}) {
            Geometry g{n,ctx,32};
            const auto a=arena_layout(g);assert(a&&a->bytes_k_per_layer==uint64_t(n)*ctx*512u);
            std::vector<SlotView> views;std::vector<RowRequest> req;
            // Unequal positions with distinct session generations. Reverse request order.
            for(unsigned i=0;i<n;++i) views.push_back({i,71,100u+i,ctx-1u-i,ctx,Phase::PlainDecode,true,true});
            for(unsigned i=n;i>0;--i) req.push_back({i-1,50u+i,ctx-i,99u+i});
            const auto rows=make_decode_rows(g,views,req);assert(rows&&rows->size()==n);
            for(size_t i=0;i<rows->size();++i) {
                const auto& r=(*rows)[i];
                assert(r.slot==n-1u-i&&r.position==ctx-1u-r.slot);
                assert(r.k_base==uint64_t(r.slot)*a->k_slot_stride);
                assert(r.indexer_base==uint64_t(r.slot)*a->indexer_slot_stride);
                assert(r.conv_base==uint64_t(r.slot)*a->conv_slot_stride);
                assert(r.recurrent_base==uint64_t(r.slot)*a->recurrent_slot_stride);
                assert(r.k_base+uint64_t(r.position+1)*512u<=a->bytes_k_per_layer);
            }
            std::vector<RowReceipt> receipts;
            for(const auto& r:*rows) receipts.push_back({r.slot,r.position,r.token+1,r.lease_generation,true});
            std::reverse(receipts.begin(),receipts.end()); // transport may report independently
            assert(classify_completion(*rows,FenceStatus::Completed,receipts)==BatchDisposition::CommitRows);
            assert(classify_completion(*rows,FenceStatus::Unknown,receipts)==BatchDisposition::PoisonRows);
            assert(classify_completion(*rows,FenceStatus::ErrorFenced,receipts)==BatchDisposition::InvalidateRows);
            auto bad=receipts;bad[0].lease_generation++;assert(classify_completion(*rows,FenceStatus::Completed,bad)==BatchDisposition::InvalidateRows);
            bad=receipts;bad[0].output_valid=false;assert(classify_completion(*rows,FenceStatus::Completed,bad)==BatchDisposition::InvalidateRows);
            bad=receipts;bad.pop_back();assert(classify_completion(*rows,FenceStatus::Completed,bad)==BatchDisposition::InvalidateRows);
            auto rbad=req;rbad[0].position++;assert(!make_decode_rows(g,views,rbad));
            rbad=req;rbad[0].lease_generation++;assert(!make_decode_rows(g,views,rbad));
            rbad=req;rbad[0].token=VOCAB;assert(!make_decode_rows(g,views,rbad));
            if(n>1){rbad=req;rbad[1]=rbad[0];assert(!make_decode_rows(g,views,rbad));
                auto dup=*rows;dup[1]=dup[0];assert(classify_completion(dup,FenceStatus::Completed,receipts)==BatchDisposition::InvalidateRows);}
            for(Phase p:{Phase::Prefill,Phase::Draft,Phase::Verify,Phase::Error}) {
                auto vv=views;vv[req[0].slot].phase=p;assert(!make_decode_rows(g,vv,req));
            }
            auto vv=views;vv[0].fence_complete=false;assert(!make_decode_rows(g,vv,req));
            vv=views;vv[0].ready=false;assert(!make_decode_rows(g,vv,req));
            if(n>1){vv=views;vv[0].owner_id++;assert(!make_decode_rows(g,vv,req));}
        }
    }
    const std::array<uintptr_t,3> weights{100,200,300};
    const std::array<uintptr_t,4> a{10,11,12,0}, b{20,21,0,22};
    assert(disjoint_writable(weights,a,b));
    auto bad=b;bad[3]=a[0];assert(!disjoint_writable(weights,a,bad)); // cross-field alias
    bad=b;bad[3]=weights[1];assert(!disjoint_writable(weights,a,bad)); // weight as writable
    bad=b;bad[3]=bad[0];assert(!disjoint_writable(weights,a,bad)); // internal alias
    std::cout<<"PASS row ABI 1/2/4 x 32/64/128/256K, independent positions and strides, request/receipt rejection, alias inventory\n";
}
