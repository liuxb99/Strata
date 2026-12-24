#include "nc_gguf.hpp"
#include <iostream>
#include <array>
#include <stdexcept>
using namespace strata::nemochonk;
int main(int argc,char**argv){
 if(argc!=2)return 2;NcGgufDir d;std::string e;if(!d.open(argv[1],e)){std::cerr<<e<<"\n";return 3;}
 if(d.shard_paths().size()!=1||d.tensors().size()!=1048){std::cerr<<"unexpected directory\n";return 4;}
 auto a=d.get_meta("general.architecture");if(!a||a->str!="nemochonk"){std::cerr<<"architecture mismatch\n";return 4;}
 const std::array<std::string,6> parts={"attn_q.weight","attn_k.weight","attn_v.weight","attn_gate.weight","ssm_alpha.weight","ssm_beta.weight"};
 int g=-1,s=-1,f=-1;
 for(int b=0;b<40;b++){std::string p="blk."+std::to_string(b)+".";
 if(g<0&&d.has(p+"ssm_a.weight"))g=b;if(s<0&&d.has(p+"ffn_up_shexp.weight"))s=b;if(f<0&&d.has(p+"ffn_up.weight"))f=b;}
 if(g<0||s<0||f<0)return 5;
 auto ex=d.find("blk."+std::to_string(s)+".ffn_up_exps.weight");if(!ex||(ex->gguf_type!=18&&ex->gguf_type!=21))return 5;std::cout<<"shared routed companion type="<<ex->gguf_type<<" (metadata only)\n";uint64_t total=0;size_t count=0;
 auto show=[&](const std::string& name,uint32_t wantrows) {
   auto t=d.find(name);if(t){std::cout<<name<<" type="<<t->gguf_type<<" dims=";for(auto x:t->dims)std::cout<<x<<",";std::cout<<" bytes="<<t->nbytes<<"\n";}if(!t||t->dims.size()<2||t->dims.size()>4||!std::all_of(t->dims.begin()+2,t->dims.end(),[](auto x){return x==1;})||t->dims[0]!=3072||t->dims[1]!=wantrows||(t->gguf_type!=8&&t->gguf_type!=0)||!t->nbytes||t->shard_idx!=0)throw std::runtime_error("unexpected matrix "+name);
   uint64_t expected=uint64_t(wantrows)*(t->gguf_type==8?3072/32*34:3072*4);if(t->nbytes!=expected)throw std::runtime_error("byte mismatch");
   total+=t->nbytes;++count;std::cout<<name<<" rows="<<wantrows<<" cols=3072 gguf_type="<<t->gguf_type<<" offset="<<t->file_offset<<" bytes="<<t->nbytes<<"\n";
 };
 try{std::string p="blk."+std::to_string(g)+".";const uint32_t rows[6]={3072,9216,4608,1536,24,72};for(unsigned i=0;i<6;i++)show(p+parts[i],rows[i]);show("output.weight",262144);show("blk."+std::to_string(s)+".ffn_up_shexp.weight",4096);show("blk."+std::to_string(f)+".ffn_up.weight",12288);}
 catch(const std::exception& x){std::cerr<<x.what()<<"\n";return 6;}
 std::cout<<"HEADER_ONLY candidates="<<count<<" total_logical_bytes="<<total<<" gdp_layer="<<g<<" shared_layer="<<s<<" dense_layer="<<f<<"\n";
}
