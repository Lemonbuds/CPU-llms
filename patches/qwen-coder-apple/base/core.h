#include "llama.h"
#include "ggml-cpu.h"
#include <chrono>
#include <algorithm>
#include <fstream>
#include <vector>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cassert>
#include <cmath>
#include <string>
using namespace std;
using IDs=vector<int>;
long tick(){return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();}
string hextext(const string&s){
    ostringstream o;
    for(unsigned char c:s)o<<hex<<setfill('0')<<setw(2)<<(int)c;
    return o.str();
}
string unhex(string s){
    string y;
    assert(s.size()%2==0);
    for(size_t i=0;i<s.size();i+=2)y+=char(stoi(s.substr(i,2),nullptr,16));
    return y;
}
struct Engine{
    llama_model*model;
    llama_context*ctx;
    llama_memory_t mem;
    const llama_vocab*vocab;
    ggml_threadpool_t pool=nullptr;
    llama_batch b;
    int D,V;
    Engine(const char*file,int n,bool gpu,int seq=1,bool emb=false){
        llama_backend_init();
        auto mp=llama_model_default_params();
        ggml_backend_dev_t none[]={nullptr};
        if(!gpu && string(file)=="3.gguf")mp.use_extra_bufts=false;
        mp.n_gpu_layers=gpu?99:0;if(!gpu)mp.devices=none;
        model=llama_model_load_from_file(file,mp);assert(model);
        vocab=llama_model_get_vocab(model);V=llama_vocab_n_tokens(vocab);
        D=llama_model_n_embd(model);
        auto cp=llama_context_default_params();
        cp.n_ctx=seq==1?512:256*seq;cp.n_batch=seq==1?512:seq*128;
        cp.n_ubatch=128;cp.n_seq_max=seq;cp.n_threads=cp.n_threads_batch=n;
        cp.offload_kqv=cp.op_offload=gpu;cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
        cp.embeddings=emb;
        ctx=llama_init_from_model(model,cp);assert(ctx);
        if(!gpu){
            auto p=ggml_threadpool_params_default(n);
            pool=ggml_threadpool_new(&p);assert(pool);
            llama_attach_threadpool(ctx,pool,nullptr);
        }
        b=llama_batch_init(cp.n_batch,0,1);mem=llama_get_memory(ctx);
    }
    ~Engine(){
        if(pool){llama_detach_threadpool(ctx);ggml_threadpool_free(pool);}
        llama_batch_free(b);llama_free(ctx);llama_model_free(model);llama_backend_free();
    }
    IDs encode(const string&s){
        IDs x(512);
        int n=llama_tokenize(vocab,s.data(),s.size(),x.data(),x.size(),false,true);
        assert(n>0&&n<400);x.resize(n);return x;
    }
    string piece(int id){
        char buf[2048];
        int n=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);assert(n>=0);
        return string(buf,n);
    }
    void add(int tok,int pos,int seq,bool out){
        int k=b.n_tokens++;
        b.token[k]=tok;b.pos[k]=pos;b.n_seq_id[k]=1;b.seq_id[k][0]=seq;b.logits[k]=out;
    }
    void decode(){if(llama_decode(ctx,b)!=0)abort();}
    int greedy(int k){
        auto z=llama_get_logits_ith(ctx,k);assert(z);
        auto best=max_element(z,z+V);assert(isfinite(*best));
        return best-z;
    }
    float* feature(int k){auto a=llama_get_embeddings_ith(ctx,k);assert(a&&isfinite(a[0]));return a;}
};
