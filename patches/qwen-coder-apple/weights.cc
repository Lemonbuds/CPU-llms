// Inventory logical weights accessed by ordinary dense decode. No inference.
#include "gguf.h"
#include "ggml.h"
#include <cassert>
#include <string>
#include <iostream>
#include <map>
using namespace std;
int main(int argc,char **argv){
    assert(argc==2);
    auto ctx=gguf_init_from_file(argv[1],{true,nullptr});
    assert(ctx);
    map<string,uint64_t> counts,bytes;
    for(int i=0;i<gguf_get_n_tensors(ctx);i++){
        string name=gguf_get_tensor_name(ctx,i);
        auto type=gguf_get_tensor_type(ctx,i);
        string who="norm_or_bias";
        if(name=="token_embd.weight")who="embedding";
        else if(name=="output.weight")who="head";
        else if(type==GGML_TYPE_Q4_K||type==GGML_TYPE_Q6_K){
            assert(name.substr(0,4)=="blk.");
            who=name.find(".ffn_")!=string::npos?"feed_forward":"attention";
        }else assert(type==GGML_TYPE_F32);
        string key=who+","+ggml_type_name(type);
        counts[key]++;bytes[key]+=gguf_get_tensor_size(ctx,i);
    }
    cout<<"role,type,tensors,bytes\n";
    for(auto &r:counts)cout<<r.first<<","<<r.second<<","<<bytes[r.first]<<"\n";
    gguf_free(ctx);
}
