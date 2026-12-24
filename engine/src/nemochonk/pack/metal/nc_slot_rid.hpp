#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <limits>
#include <set>

// Caller serializes all methods under the controller mutex. Never route an
// unscoped STOP to a worker; a completed RID cannot acquire a later lease.
namespace ncslot {
class RidTable {
    std::vector<uint64_t> busy_;
    uint64_t last_ = 0; std::set<uint64_t> seen_, pending_; static constexpr uint64_t window_=4096;
    unsigned cursor_ = 0;
    bool fresh(uint64_t rid) const {
        return rid && !(last_>=window_ && rid<=last_-window_) && !seen_.count(rid) && !pending_.count(rid);
    }
    void remember(uint64_t rid) {
        if(rid>last_)last_=rid;
        seen_.insert(rid);
        if(last_>=window_)seen_.erase(seen_.begin(),seen_.upper_bound(last_-window_));
    }
    std::optional<unsigned> claim_slot(uint64_t rid) {
        for(unsigned j=0;j<busy_.size();++j){
            unsigned i=(cursor_+j)%busy_.size();
            if(!busy_[i]){busy_[i]=rid;cursor_=(i+1)%busy_.size();return i;}
        }
        return {};
    }
public:
    explicit RidTable(unsigned n): busy_(n,0) {}
    std::optional<unsigned> lookup(uint64_t rid) const {
        if (!rid) return {};
        for (unsigned i=0;i<busy_.size();++i) if(busy_[i]==rid) return i;
        return {};
    }
    std::optional<unsigned> claim(uint64_t rid) {
        if(!fresh(rid))return {};
        auto slot=claim_slot(rid);
        if(slot)remember(rid);
        return slot;
    }
    // CPU stage admission consumes RID freshness but no Metal slot. Only the
    // controller may call these methods under the same mutex as claim/finish.
    bool reserve(uint64_t rid,size_t capacity) {
        if(!fresh(rid)||busy_.empty()||pending_.size()>=capacity)return false;
        remember(rid);pending_.insert(rid);return true;
    }
    bool pending(uint64_t rid) const {return pending_.count(rid)!=0;}
    bool stale_or_owned(uint64_t rid) const {
        return rid && (lookup(rid).has_value() || pending(rid) || seen_.count(rid) || (last_>=window_ && rid<=last_-window_));
    }
    std::optional<unsigned> claim_reserved(uint64_t rid) {
        if(!pending(rid))return {};
        auto slot=claim_slot(rid);
        if(slot)pending_.erase(rid); // no mutation if all slots occupied
        return slot;
    }
    // Caller proves queued removal or joined CPU completion before cancellation.
    bool cancel_reserved(uint64_t rid) {return pending_.erase(rid)==1;}
    size_t pending_count() const {return pending_.size();}
    uint64_t current(unsigned slot) const { return busy_.at(slot); }
    bool finish(unsigned slot,uint64_t rid) {
        if(!rid || slot>=busy_.size() || busy_[slot]!=rid) return false;
        busy_[slot]=0;return true;
    }
};
inline std::optional<uint64_t> parse_rid(const std::string& s) {
    if(s.empty() || (s.size()>1 && s[0]=='0')) return {};
    uint64_t n=0;
    for(char c:s) { if(c<'0'||c>'9'||n>(std::numeric_limits<uint64_t>::max()-unsigned(c-'0'))/10) return {};n=n*10+unsigned(c-'0'); }
    return n ? std::optional<uint64_t>(n) : std::nullopt;
}
}

#include <sstream>
#include <cstdlib>
#include <cmath>
namespace ncslot {
inline bool valid_text_gen(const std::string& line,uint32_t ctx,bool images=false) {
    std::istringstream ss(line);std::string cmd,arg,ids;
    if(!(ss>>cmd>>arg)||cmd!="GEN"||arg.empty())return false;
    char* end=nullptr;
    long max=std::strtol(arg.c_str(),&end,10);
    if(!end||*end||max<0||max>ctx)return false;
    std::set<std::string> keys;
    while(ss>>arg) {
        const auto eq=arg.find('=');
        if(eq==std::string::npos){ids=arg;break;}
        const auto key=arg.substr(0,eq),val=arg.substr(eq+1);
        if(val.empty()||(key!="image"&&!keys.insert(key).second))return false;
        if(key=="temperature"||key=="temp"||key=="top_p"||key=="min_p") {
            double v=std::strtod(val.c_str(),&end);
            if(!end||*end||!std::isfinite(v)||v<0||(key!="temperature"&&key!="temp"&&v>1))return false;
            if((key=="temp"&&keys.count("temperature"))||(key=="temperature"&&keys.count("temp")))return false;
        } else if(key=="top_k"||key=="prefill") {
            long v=std::strtol(val.c_str(),&end,10);
            if(!end||*end||v<0||v>(key=="prefill"?1:262144))return false;
        } else if(key=="seed") {
            if(!parse_rid(val))return false;
        } else if(key=="image"&&images) { if(val.size()>4096)return false; }
        else return false; // unsupported image/predict must not silently become text
    }
    if(ids.empty()||ss>>arg)return false;
    uint64_t n=0,t=0;bool digits=false;
    for(char c:ids) {
        if(c==','){if(!digits)return false;digits=false;t=0;++n;continue;}
        if(c<'0'||c>'9')return false;
        digits=true;t=t*10+unsigned(c-'0');if(t>=262144)return false;
    }
    return digits&&n+2<ctx;
}
}
