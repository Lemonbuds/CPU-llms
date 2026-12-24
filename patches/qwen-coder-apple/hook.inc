    if(type!=GGML_TYPE_F32 && ne02==1 && ne03==1 && ne12==1 && ne13==1 &&
       ggml_is_contiguous(dst) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1)){
        q_ops++;q_full=std::max<uint64_t>(q_full,desired_wsize);q_bytes+=desired_wsize;
        if(q_rows!=0){
            const int64_t tile=std::min<int64_t>(ne01,std::abs(q_rows));
            const int64_t workers=std::min<int64_t>(std::max(1,q_workers),(ne01+tile-1)/tile);
            const size_t slab=tile*workers*ne00*sizeof(float);
            q_peak=std::max<uint64_t>(q_peak,slab);
            if(ctx->work_size<slab){
                ctx->work_data.reset(new char[slab]);
                ctx->work_size=slab;
            }
            Strip task{(const char*)src0->data,(const float*)src1->data,(float*)dst->data,
                       (float*)ctx->work_data.get(),(q_rows<0 && type==GGML_TYPE_Q4_K) ? unpack4 : (q_rows<0 && type==GGML_TYPE_Q6_K) ? unpack6 : ggml_get_type_traits(type)->to_float,
                       int64_t(nb01),ne00,ne01,ne1,tile,workers};
            if(workers==1)Strip::apply(&task,0);
            else dispatch_apply_f(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&task,Strip::apply);
            return;
        }
        q_peak=std::max<uint64_t>(q_peak,desired_wsize);
    }
