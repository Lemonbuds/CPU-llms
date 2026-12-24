#include "engine.h"
#include <sys/resource.h>
#include <pthread.h>
#include <cstring>
#include <dlfcn.h>
using Config=void(*)(int,int,uint64_t*);
static Config config=nullptr;
double ms(long a){return (tick()-a)*1.e-6;}
template<class T>void show(const vector<T> &x){
    cout<<"[";
    for(size_t j=0;j<x.size();++j)cout<<(j?",":"")<<x[j];
    cout<<"]";
}
void request(Engine &e,int count,const string& prompt){
    auto t=tick();
    auto input=e.encode(prompt);
    assert(count>0&&input.size()+count<=2048);
    llama_memory_clear(e.mem,false);
    e.b.n_tokens=0;
    int pos=0;
    for(int tok:input){e.add(tok,pos,0,pos+1==int(input.size()));++pos;}
    string text; IDs ids; vector<uint64_t> sums;
    double ttft=0;
    for(int step=0;step<count;step++){
        e.decode();
        int tok=e.greedy(-1);
        auto z=llama_get_logits_ith(e.ctx,-1);
        uint64_t h=14695981039346656037ULL;
        for(int j=0;j<e.V;j++){
            uint32_t word;memcpy(&word,z+j,4);
            h=(h^word)*1099511628211ULL;
        }
        ids.push_back(tok);sums.push_back(h);
        if(step==0)ttft=ms(t);
        if(llama_vocab_is_eog(e.vocab,tok))break;
        text+=e.piece(tok);
        e.b.n_tokens=0;e.add(tok,pos++,0,true);
    }
    auto total=ms(t);
    rusage ru{};getrusage(RUSAGE_SELF,&ru);
    cout<<"{\"n\":"<<input.size()<<",\"ttft\":"<<ttft<<",\"ms\":"<<total<<",\"rss\":"<<ru.ru_maxrss<<",\"faults\":"<<ru.ru_majflt<<",\"ids\":";
    show(ids);
    if(config){
        vector<uint64_t>stats(4);
        config(0,0,stats.data());
        cout<<",\"blas\":";show(stats);
    }cout<<",\"hashes\":";show(sums);
    cout<<",\"hex\":\""<<hextext(text)<<"\"}"<<endl;
}
int main(int argc,char**argv){
    assert(argc==8);cout<<setprecision(10);
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
    config=(Config)dlsym(RTLD_DEFAULT,"qdecode_config");
    auto start=tick();
    Engine e(argv[1],atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7]));
    cout<<"{\"load_ms\":"<<ms(start)<<",\"i8mm\":"<<ggml_cpu_has_matmul_int8()<<",\"vocab\":"<<e.V<<"}"<<endl;
    int n;string s;
    auto dots=(void(*)(int))dlsym(RTLD_DEFAULT,"qdecode_dot");int tile=0,workers=1;
    while(cin>>n>>s){
        if(n==-1){assert(dots);dots(stoi(s));continue;}
        if(!n){assert(config);tile=stoi(s);cin>>workers;continue;}
        if(config)config(tile,workers,nullptr);
        request(e,n,unhex(s));
    }
}
