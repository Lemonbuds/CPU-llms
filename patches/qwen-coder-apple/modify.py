"""Generate a CPU-only driver header from the existing native Qwen implementation."""
from pathlib import Path
s=(Path(__file__).resolve().parent/'base/core.h').read_text()
s=s.replace('int n,bool gpu,int seq=1,bool emb=false','bool pack,int lock,int ub,int flash,int d,int p')
s=s[:s.index('        if(!gpu')] + '''        mp.devices=none;mp.n_gpu_layers=0;mp.use_extra_bufts=pack;
        mp.load_mode=lock?LLAMA_LOAD_MODE_MMAP_MLOCK:LLAMA_LOAD_MODE_MMAP;
''' +s[s.index('        model='):]
s=s[:s.index('        cp.n_ctx=')]+'''        cp.n_ctx=2048;cp.n_batch=1536;cp.n_ubatch=ub;
        cp.n_threads=d;cp.n_threads_batch=p;
        cp.offload_kqv=cp.op_offload=false;cp.pooling_type=LLAMA_POOLING_TYPE_NONE;
        if(flash>=0)cp.flash_attn_type=flash?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
        ctx=llama_init_from_model(model,cp);assert(ctx);
        auto params=ggml_threadpool_params_default(max(d,p));
        pool=ggml_threadpool_new(&params);assert(pool);
        llama_attach_threadpool(ctx,pool,nullptr);
''' +s[s.index('        b=llama_batch_init'):]
s=s.replace('x(512)','x(1536)').replace('n<400','n<1536')
Path('engine.h').write_text(s)
