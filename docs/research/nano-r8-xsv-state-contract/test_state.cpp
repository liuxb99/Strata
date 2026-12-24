// Reduced deterministic state fixture: no model weights/Metal/GPU. It tests
// row ownership, ordering, publish/rollback and actual physical ring semantics.
#include "nc_xsv_state_contract.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <limits>
#include <algorithm>
using U=uint32_t;using H=uint64_t;
using namespace xsvstate;
H mix(H x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
struct Weight {std::array<H,4> row{1,17,31,101};};
struct Pair {H k,v,ik;bool operator==(const Pair&)const=default;};
struct GDP {H rec=0;std::array<H,3> conv{};bool operator==(const GDP&)const=default;};
struct State {
    U slot=0,pos=0,cur=0,Lm=0,Tc=1,next=0,mbuf=UINT32_MAX;
    H rid=0,gen=1,rng=43;bool valid=true;
    GDP gdp;std::array<GDP,8> hist{};
    std::map<U,Pair> kv;
    std::vector<std::vector<U>> selected;
    std::vector<U> out,cached,draftPending;
    std::vector<H> hrows,proxy;
    bool operator==(const State&)const=default;
};
struct Row {H q,k,v,ik;};
struct Window {std::vector<U> ids;bool spec=true;U remaining=32,eos=UINT32_MAX;};
Row row(const Weight&w,U tok,U pos){return {mix(tok^w.row[0]),mix(tok+pos+w.row[1]),mix(tok*3+pos+w.row[2]),mix(tok+7ull*pos+w.row[3])};}
State initial(U slot,U pos){
    State s;s.slot=slot;s.rid=100+slot;s.pos=s.next=pos;s.cur=1000+slot;s.Lm=pos-1;s.rng=43+slot;
    s.gdp.rec=mix(slot);s.gdp.conv={mix(slot+1),mix(slot+2),mix(slot+3)};
    // Sparse earlier cache rows: original context sizes are represented by
    // their real positions, state values are reduced toy data.
    for(U p:{0u,1u,pos-5,pos-4,pos-3,pos-2,pos-1})s.kv[p]={mix(p+slot),mix(p+2*slot),mix(p+3*slot)};
    return s;
}
void serial_verify(State&s,const Weight&w,const Window&win){
    const auto start=s.pos;const U T=U(win.ids.size());
    s.out.clear();s.hrows.clear();s.selected.clear();
    // Native fast_dsa writes all segment K/V/ikc first; each query reads only p<=own p.
    for(U i=0;i<T;i++){auto a=row(w,win.ids[i],start+i);s.kv[start+i]={a.k,a.v,a.ik};}
    for(U i=0;i<T;i++){
      const U p=start+i;const auto a=row(w,win.ids[i],p);
      std::vector<std::pair<H,U>> candidates;
      for(auto [key,v]:s.kv)if(key<=p)candidates.push_back({mix(v.ik^a.q),key});
      if(p+1>2048){std::sort(candidates.begin(),candidates.end(),[](auto x,auto y){return x.first!=y.first?x.first>y.first:x.second<y.second;});if(candidates.size()>3)candidates.resize(3);}
      std::vector<U> sel;for(auto x:candidates)sel.push_back(x.second);std::sort(sel.begin(),sel.end());s.selected.push_back(sel);
      H att=0;for(auto j:sel)att=mix(att^s.kv.at(j).v);
      s.gdp.conv={s.gdp.conv[1],s.gdp.conv[2],mix(a.q^att)};
      s.gdp.rec=mix(s.gdp.rec^s.gdp.conv[0]^s.gdp.conv[1]^s.gdp.conv[2]);
      if(win.spec)s.hist[i]=s.gdp;
      H h=mix(s.gdp.rec^a.k^att);s.hrows.push_back(h);s.out.push_back(U(h%8192));
    }
}
enum Mutation {None,WrongRow,WrongPos,GlobalHistory,FutureRead,CrossSlotCache};
void batch_verify(std::array<State,4>&s,const Weight&w,const std::array<Window,4>&windows,const xsv::Plan&p,Mutation mutate=None){
    std::vector<Row> projected(p.rows);
    // One shared immutable weight object, a gather into global rows and a
    // single row-only phase. CPU fixture does not prove GPU memory traffic.
    for(auto seg:p.seg)for(U i=0;i<seg.rows;i++)projected[seg.row0+i]=row(w,windows[seg.lease.slot].ids[i],seg.pos0+i);
    for(auto seg:p.seg){auto slot=seg.lease.slot;auto& st=s[slot];st.out.clear();st.hrows.clear();st.selected.clear();
      for(U i=0;i<seg.rows;i++){const auto& a=projected[(mutate==WrongRow)?i:seg.row0+i];const U pos=(mutate==WrongPos?s[0].pos:seg.pos0)+i;
        auto& cache=(mutate==CrossSlotCache?s[0]:st).kv;cache[pos]={a.k,a.v,a.ik};}
      for(U i=0;i<seg.rows;i++){
        const U pos=seg.pos0+i;const auto&a=projected[(mutate==WrongRow)?i:seg.row0+i];
        std::vector<std::pair<H,U>> cand;
        auto& cache=(mutate==CrossSlotCache?s[0]:st).kv;
        for(auto it=cache.begin();it!=cache.end();++it){if(it->first>pos&&mutate!=FutureRead)break;cand.emplace_back(mix(it->second.ik^a.q),it->first);}
        if(pos+1>2048){std::stable_sort(cand.begin(),cand.end(),[](auto a,auto b){return a.first!=b.first?a.first>b.first:a.second<b.second;});cand.resize(std::min<size_t>(3,cand.size()));}
        std::vector<U> sel;for(auto c:cand)sel.push_back(c.second);std::sort(sel.begin(),sel.end());st.selected.push_back(sel);
        H att=0;for(auto j:sel)att=mix(att^cache.at(j).v);
        st.gdp.conv[0]=st.gdp.conv[1];st.gdp.conv[1]=st.gdp.conv[2];st.gdp.conv[2]=mix(a.q^att);
        st.gdp.rec=mix(st.gdp.rec^st.gdp.conv[0]^st.gdp.conv[1]^st.gdp.conv[2]);
        if(windows[slot].spec)st.hist[(mutate==GlobalHistory)?seg.row0+i:i]=st.gdp;
        const H h=mix(st.gdp.rec^a.k^att);st.hrows.push_back(h);st.out.push_back(U(h%8192));
      }
    }
}
Window draft(const State&s,const Weight&w,U rows,U accept,U remaining,bool eos){
    Window win;win.spec=rows>1;win.remaining=remaining;win.ids.push_back(s.cur);
    // Construct deterministic reports with exactly known accepted depth.
    for(U i=1;i<rows;i++){
        auto probe=s;serial_verify(probe,w,win);U predicted=probe.out.back();
        win.ids.push_back(i<=accept?predicted:(predicted+1)%8192);
    }
    if(eos){auto probe=s;serial_verify(probe,w,win);win.eos=probe.out[0];}
    return win;
}
// Independent acceptance oracle: e means emitted rows, not matched drafts m.
U publish_serial(State&s,const Window&w){
    U T=U(w.ids.size()),ak=T-1,m=0;
    if(!w.spec){s.rng=mix(s.rng);s.cur=U((s.out[0]+s.rng)%8192);s.cached.push_back(w.ids[0]);s.pos++;s.next=s.pos;s.Tc=0;return 1;}
    while(m<ak&&w.ids[m+1]==s.out[m])++m;
    std::vector<U> emitted;
    for(U i=0;i<=m&&emitted.size()<w.remaining;i++){U tok=i<m?w.ids[i+1]:s.out[m];emitted.push_back(tok);if(tok==w.eos)break;}
    assert(!emitted.empty());U e=U(emitted.size());
    s.cached.push_back(s.cur);
    for(U j=0;j+1<e;j++)s.cached.push_back(emitted[j]);
    s.Lm=s.pos;s.Tc=e;s.pos+=e;s.next=s.pos;s.cur=emitted.back();
    s.draftPending=emitted;for(U x:emitted)s.proxy.push_back(mix(x));
    s.mbuf=(e-1<ak)?e-1:UINT32_MAX;if(s.mbuf!=UINT32_MAX)s.gdp=s.hist[s.mbuf];
    return e;
}
U publish_batch(State&s,const Window&w){
    const U n=U(w.ids.size());if(!w.spec){auto rng=mix(s.rng);s.cached.push_back(w.ids[0]);s.rng=rng;s.next=++s.pos;s.cur=U((s.out[0]+rng)%8192);s.Tc=0;return 1;}
    std::array<U,8>E{};U m=0;while(m+1<n&&w.ids[m+1]==s.out[m]){E[m]=w.ids[m+1];m++;}E[m]=s.out[m];
    U e=0;while(e<=m&&e<w.remaining){++e;if(E[e-1]==w.eos)break;}
    assert(e>0&&e<=n);
    const U oldPos=s.pos;s.cached.push_back(s.cur);
    s.cached.insert(s.cached.end(),E.begin(),E.begin()+e-1);
    s.Lm=oldPos;s.Tc=e;s.pos=oldPos+e;s.next=s.pos;s.cur=E[e-1];
    s.draftPending.assign(E.begin(),E.begin()+e);for(U j=0;j<e;j++)s.proxy.push_back(mix(E[j]));
    s.mbuf=e<n?e-1:UINT32_MAX;if(s.mbuf!=UINT32_MAX)s.gdp=s.hist[s.mbuf];
    return e;
}
std::array<Slot,4> views(const std::array<State,4>&s,const std::array<Window,4>&w){
    std::array<Slot,4>v{};for(U i=0;i<4;i++)v[i]={s[i].rid,s[i].gen,1,s[i].pos,262144,true,true,w[i].spec?ncslot::Phase::Verify:ncslot::Phase::PlainDecode};return v;
}
std::vector<xsv::Intent> intents(const std::array<State,4>&s,const std::array<Window,4>&w){std::vector<xsv::Intent>v;for(U i=0;i<4;i++)v.push_back({{i,s[i].rid,s[i].gen},s[i].pos,U(w[i].ids.size()),w[i].spec});return v;}
void round_test(bool ragged){
    Weight w;std::array<State,4>s={initial(0,2046),initial(1,32768),initial(2,131072),initial(3,261700)},ref=s;
    uint64_t verified=0,emitted=0;U cursor=0;
    for(U turn=0;turn<64;turn++){
      std::array<Window,4>wins;
      for(U i=0;i<4;i++){U n=ragged?std::array<U,4>{4,1,2,3}[(i+turn)%4]:2;wins[i]=draft(s[i],w,n,(i+turn)%n,1+(turn+i)%n,turn%7==0);}
      auto plan=guarded_plan(intents(s,wins),views(s,wins),cursor);assert(plan&&plan->rows<=8);
      batch_verify(s,w,wins,*plan);
      for(auto seg:plan->seg){U i=seg.lease.slot;serial_verify(ref[i],w,wins[i]);assert(s[i]==ref[i]);auto e=publish_batch(s[i],wins[i]);assert(e==publish_serial(ref[i],wins[i])&&s[i]==ref[i]);verified+=seg.rows;emitted+=e;}
      assert(s==ref);cursor=plan->deferred.empty()?(cursor+1)%4:plan->deferred.front();
    }
    printf("PASS %s 64 rounds verified_rows=%llu emitted=%llu complete state equality incl committed+speculative KV/indexer, GDP histories, accepted e, local RNG/proxy pending\n",ragged?"ragged/mixed plain+spec":"four serial T2 vs grouped8",(unsigned long long)verified,(unsigned long long)emitted);
}
struct Ring {U W,lo=0;std::vector<U> tags;explicit Ring(U n):W(n),tags(n,UINT32_MAX){}
 void append(U pos,bool commit){tags[pos&(W-1)]=pos;if(commit&&pos+1>W)lo=std::max(lo,pos+1-W);}
 bool valid(U pos)const{U eff=std::max(lo,pos+1>W?pos+1-W:0);for(U j=eff;j<=pos;j++)if(tags[j&(W-1)]!=j)return false;return true;}
};
// Reduced R9 draft state: actual per-slot circular write/tag + causal range
// semantics, per-slot proxy pending flush/modified vocabulary, hidden output,
// token ID. It models W=32 for many wraps, not numerical MTP attention.
struct RingCell {U tag=UINT32_MAX;H k=0,v=0,ks=0,vs=0;bool operator==(const RingCell&)const=default;};
struct DraftState {
    U lo=0,end=0,nsplit=0,reply=0,draft=0;
    std::array<RingCell,32> ring{};
    std::array<U,8> proxy{};
    std::vector<std::pair<U,U>> pending;
    std::vector<H> hidden;
    bool operator==(const DraftState&)const=default;
};
struct DraftInput {U pos=0;std::vector<U> ids;std::vector<H> h;};
struct DraftRow {H k,v,q,ks,vs;};
DraftRow pair_project(const Weight&w,U token,H h){return {mix(token^h^w.row[0]),mix(h+w.row[1]),mix(token+h+w.row[2]),mix(token^w.row[3]),mix(h^w.row[3])};}
void note(DraftState&s,U token){
    const U slot=4+(s.reply++&3);s.pending.emplace_back(slot,token);
}
void flush(DraftState&s){for(auto [slot,t]:s.pending)s.proxy[slot]=t;s.pending.clear();}
H query(const DraftState&s,U p,H q){
    H h=q;for(U i=s.lo;i<=p;i++){auto& cell=s.ring[i&31];assert(cell.tag==i);h=mix(h^cell.k^cell.v^cell.ks^cell.vs);}return h;
}
void draft_serial(DraftState&s,const Weight&w,const DraftInput&in){
    flush(s);U T=U(in.ids.size()),end=in.pos+T;
    s.lo=std::max(s.lo,end>32?end-32:0u);s.end=end;
    U len=std::max(1u,std::min(32u,end-s.lo));s.nsplit=(T<=4?(len<=128?1:std::min(32u,(len+63)/64)):1);
    std::vector<DraftRow> rows;
    for(U i=0;i<T;i++){auto a=pair_project(w,in.ids[i],in.h[i]);rows.push_back(a);s.ring[(in.pos+i)&31]={in.pos+i,a.k,a.v,a.ks,a.vs};}
    s.hidden.clear();for(U i=0;i<T;i++)s.hidden.push_back(query(s,in.pos+i,rows[i].q));
    s.draft=U(mix(s.hidden.back()^s.proxy[4])%8192);note(s,s.draft);
}
void draft_batched(std::array<DraftState,4>& s,const Weight&w,const std::array<DraftInput,4>& in,bool wrong=false){
    std::vector<DraftRow> rows;std::array<U,4> start{};
    for(U i=0;i<4;i++){
        start[i]=U(rows.size());flush(s[i]);
        for(U j=0;j<in[i].ids.size();j++)rows.push_back(pair_project(w,in[i].ids[j],in[i].h[j]));
    }
    assert(rows.size()<=8);
    for(U i=0;i<4;i++){
        auto& st=s[i];const auto& x=in[i];U T=U(x.ids.size());st.end=x.pos+T;
        st.lo=std::max(st.lo,st.end>32?st.end-32:0u);U len=std::max(1u,std::min(32u,st.end-st.lo));
        st.nsplit=(T<=4?(len<=128?1:std::min(32u,(len+63)/64)):1);
        for(U j=0;j<T;j++){auto a=rows[(wrong?2*i:start[i])+j<rows.size()?(wrong?2*i:start[i])+j:0];st.ring[(x.pos+j)&31]={x.pos+j,a.k,a.v,a.ks,a.vs};}
        st.hidden.clear();for(U j=0;j<T;j++){auto a=rows[(wrong?2*i:start[i])+j<rows.size()?(wrong?2*i:start[i])+j:0];st.hidden.push_back(query(st,x.pos+j,a.q));}
        st.draft=U(mix(st.hidden.back()^st.proxy[4])%8192);note(st,st.draft);
    }
}
void draft_test(){
    Weight w;std::array<DraftState,4>s{},ref{};
    for(U i=0;i<4;i++){U end=32+i*7;s[i].end=end;s[i].lo=end-32;
      for(U p=s[i].lo;p<end;p++)s[i].ring[p&31]={p,mix(p+i),mix(p+2*i),mix(p+3*i),mix(p+4*i)};
      note(s[i],100+i);ref[i]=s[i];}
    uint64_t rows=0;
    for(U r=0;r<64;r++){
      std::array<DraftInput,4> in;
      for(U i=0;i<4;i++){U T=1+(r+i)%2;in[i].pos=s[i].end;for(U t=0;t<T;t++){in[i].ids.push_back(U(mix(r*41+i*13+t)%8192));in[i].h.push_back(mix(r*97+i*7+t));}rows+=T;}
      if(r==0){auto bad=s;draft_batched(bad,w,in,true);auto expected=ref;for(U i=0;i<4;i++)draft_serial(expected[i],w,in[i]);assert(bad!=expected);}
      draft_batched(s,w,in);for(U i=0;i<4;i++)draft_serial(ref[i],w,in[i]);assert(s==ref);
    }
    printf("PASS R9 64 ragged draft rounds rows=%llu, physical wrapped ring tags/K/V/scales, lo, per-slot nsplit, proxy pending/vocab, hidden/draft IDs equal serial; wrong verify-row stride negative caught\n",(unsigned long long)rows);
}
int main(){
    round_test(false);round_test(true);draft_test();
    Weight w;std::array<State,4> s={initial(0,2047),initial(1,2048),initial(2,32768),initial(3,131072)};
    std::array<Window,4>wins;for(U i=0;i<4;i++)wins[i]=draft(s[i],w,2,i%2,2,false);
    auto v=views(s,wins);auto in=intents(s,wins);auto p=guarded_plan(in,v,0);assert(p&&p->rows==8);
    auto ref=s;for(U i=0;i<4;i++)serial_verify(ref[i],w,wins[i]);
    for(auto m:{WrongRow,WrongPos,GlobalHistory,FutureRead,CrossSlotCache}){auto bad=s;batch_verify(bad,w,wins,*p,m);assert(bad!=ref);}
    puts("PASS 5 negative binding controls: row0, pos, local GDP hist, causal future, slot KV alias");
    auto stale=in;stale[0].lease.gen=0;auto filtered=guarded_plan(stale,v,0);assert(filtered&&filtered->rows==6);
    std::vector<xsv::Intent> duplicate={stale[0],in[0]};
    xsv::LiveTable cl;cl.rid[0]=s[0].rid;cl.gen[0]=s[0].gen;
    assert(xsv::plan_round(duplicate,cl,0).rows==2); // actual upstream stale-first duplicate negative
    assert(!guarded_plan(duplicate,v,0));
    auto bad=in;bad[0].lease.slot=4;assert(!guarded_plan(bad,v,0));
    bad=in;bad[0].spec=false;assert(!guarded_plan(bad,v,0));
    bad=in;bad[0].pos0++;assert(!guarded_plan(bad,v,0));
    auto vv=v;vv[0].limit=vv[0].next+1;assert(!guarded_plan(in,vv,0));vv=v;vv[0].owner=2;assert(!guarded_plan(in,vv,0));vv=v;vv[0].fenced=false;assert(!guarded_plan(in,vv,0));
    puts("PASS planner guard stale drop and duplicate/slot/spec/position/actual ctx/owner/fence rejects");
    std::vector<Completion> receipts;for(auto seg:p->seg)receipts.push_back({seg.lease,seg.pos0,seg.rows,true});
    using F=ncslot::FenceStatus;assert(classify_verify(*p,F::Completed,receipts)==Tx::Complete);
    auto wrong=receipts;wrong[1].lease.gen++;assert(classify_verify(*p,F::Completed,wrong)==Tx::Invalidate);
    wrong=receipts;wrong[1]=wrong[0];assert(classify_verify(*p,F::Completed,wrong)==Tx::Invalidate);
    assert(classify_verify(*p,F::ErrorFenced,receipts)==Tx::Invalidate&&classify_verify(*p,F::Unknown,receipts)==Tx::Poison);
    for(auto a:{F::Completed,F::ErrorFenced,F::Unknown})for(auto b:{F::Completed,F::ErrorFenced,F::Unknown}){
      auto want=(a==F::Unknown||b==F::Unknown)?Tx::Poison:(a==F::ErrorFenced||b==F::ErrorFenced)?Tx::Invalidate:Tx::Complete;
      assert(classify_two(a,b)==want);
    }
    auto gate=acquire_gate(*p,v);assert(gate);
    auto pc=publish_gate(*gate,v,F::Completed,receipts,4);
    assert(pc.tx==Tx::Complete&&pc.publish_mask==11&&pc.reset_mask==4);
    auto stale_current=v;stale_current[2].gen++;stale_current[2].rid++;
    auto ps=publish_gate(*gate,stale_current,F::Completed,receipts,0);
    assert(ps.tx==Tx::Invalidate&&!ps.publish_mask&&!ps.reset_mask);
    auto stale_error=publish_gate(*gate,stale_current,F::ErrorFenced,receipts,0);
    assert(stale_error.tx==Tx::Invalidate&&!stale_error.publish_mask&&!stale_error.reset_mask);
    auto pe=publish_gate(*gate,v,F::ErrorFenced,receipts,0);
    assert(pe.tx==Tx::Invalidate&&!pe.publish_mask&&pe.reset_mask==15);
    auto pu=publish_gate(*gate,v,F::Unknown,receipts,0);
    assert(pu.tx==Tx::Poison&&!pu.publish_mask&&!pu.reset_mask);
    auto invalid_plan=*p;invalid_plan.seg[1].row0=0;assert(!acquire_gate(invalid_plan,v));
    auto duplicate_rid=v;duplicate_rid[1].rid=duplicate_rid[0].rid;assert(!guarded_plan(in,duplicate_rid,0));
    puts("PASS lease acquire/revalidate gate, exact cancel mask, stale reuse no reset, unknown no publish/reset");
    ncslot::Lifecycle lifetime;auto g=lifetime.acquire();assert(g&&!lifetime.finish(*g,false)&&!lifetime.acquire());
    std::array<uintptr_t,1> weights{reinterpret_cast<uintptr_t>(&w)};
    std::array<uintptr_t,1> wa{reinterpret_cast<uintptr_t>(&s[0])},wb{reinterpret_cast<uintptr_t>(&s[1])};
    assert(ncslot::disjoint_writable(weights,wa,wb)&&!ncslot::disjoint_writable(weights,wa,wa));
    // Cancel after known completion: only cancelled slot reset, peers publish identical state.
    auto cancelled=s;batch_verify(cancelled,w,wins,*p);
    for(U i=0;i<4;i++)if(i!=2){publish_batch(cancelled[i],wins[i]);publish_serial(ref[i],wins[i]);assert(cancelled[i]==ref[i]);}
    cancelled[2].valid=false;cancelled[2].cached.clear();cancelled[2].gdp={};
    puts("PASS receipt/fence 9 combinations, unknown sticky lease, shared/read-only owner + disjoint slot state, cancellation peer invariance");
    auto nb=bounds(262144,16384);assert(nb&&nb->k_per_layer==37748736&&nb->index_per_layer==67108864&&nb->rhist==201326592&&nb->chist==51904512&&nb->ring_kv_each==4194304);
    assert(!bounds(262145,16384)&&!bounds(262144,16383));
    puts("PASS native Q4/history/ring bounds, not old FP16 arena");
    // Model exact physical write rule of nc_mtp_kv_ring_append_i8 and host eff_lo.
    // Actual width W=16384: k1 has no speculative append. For k3, pos and
    // pos+1 speculative writes overwrite old cells; rejection e=1 catches up
    // at pos only, still needing pos+1-W. This is a source-semantic negative.
    Ring r(16384);for(U p0=0;p0<16384;p0++)r.append(p0,true);
    const U pos=16384;
    Ring k1=r;k1.append(pos,true);assert(k1.valid(pos));
    Ring k2=r;k2.append(pos,false);k2.append(pos,true);assert(k2.valid(pos));
    Ring k3=r;k3.append(pos,false);k3.append(pos+1,false);k3.append(pos,true);
    assert(!k3.valid(pos)&&k3.tags[(pos+1-k3.W)&(k3.W-1)]==pos+1);
    puts("NEGATIVE REPRODUCED: existing k3 uncommitted ring physical overwrite at W=16384/e=1; k1/k2 control clean; require shadow rows/undo before mixed-depth R9/R10");
}
