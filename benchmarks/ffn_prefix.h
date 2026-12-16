// Optional parallel work for MLX. Nothing upstream of QKV in layer 0
// is trainable here, so the next window can be prepared before Adam finishes.
static Kern *prefix_kernel;
static int prefix_calls;
static int prefix_programs=1;

void nf_prefix_load(const char *path, const char *corpus) {
    @autoreleasepool {
        model=story_model(path);
        work=checked_zero(sizeof(*work));
        scores=checked_zero(EvalWindows*sizeof(work->logits));
        rope_init(work);
        load_windows(batch,corpus);
        ane_init();
    }
}

double nf_prefix_program(void) {
    @autoreleasepool {
        double begin=ms();
        prefix_kernel=compile(gen_dyn_matmul_mil(DIM,3*DIM,SEQ),@{},DIM*(SEQ+3*DIM),3*Tokens);
        IOSurfaceRef s=prefix_kernel->ioIn;
        require_ok(!IOSurfaceLock(s,0,NULL),"QKV stage lock failed");
        _Float16 *dst=IOSurfaceGetBaseAddress(s);
        const float *weights[]={model->q[0],model->k[0],model->v[0]};
        for (int j=0;j<3;j++) for (int i=0;i<DIM;i++) for (int k=0;k<DIM;k++)
            dst[k*(SEQ+3*DIM)+SEQ+j*DIM+i]=(_Float16)weights[j][i*DIM+k];
        IOSurfaceUnlock(s,0,NULL);
        return ms()-begin;
    }
}

double nf_prefix_init(const char *path, const char *corpus) {
    nf_prefix_load(path,corpus);
    return nf_prefix_program();
}

static void nf_prefix_input(int window) {
    require_ok(window>=0 && window<TrainWindows,"Invalid prefix window");
    embed_lookup(work->tmp,model->embed,batch[window].ids,DIM,SEQ);
    rmsnorm(work->norm,work->tmp,model->att[0],DIM,SEQ);
    IOSurfaceRef s=prefix_kernel->ioIn;
    require_ok(!IOSurfaceLock(s,0,NULL),"QKV activation lock failed");
    _Float16 *dst=IOSurfaceGetBaseAddress(s);
    for (int i=0;i<DIM;i++)
        cvt_f32_f16(dst+i*(SEQ+3*DIM),work->norm+i*SEQ,SEQ);
    IOSurfaceUnlock(s,0,NULL);
}

void nf_prefix(int window, float *out, int check) {
    @autoreleasepool {
        nf_prefix_input(window);
        evaluate(prefix_kernel);
        prefix_calls++;
        io_read_fp16(prefix_kernel->ioOut,out,0,3*DIM,SEQ);
        if (check) {
            const float *weights[]={model->q[0],model->k[0],model->v[0]};
            for (int j=0;j<3;j++) {
                project(work->tmp,weights[j],work->norm,SEQ,DIM,DIM,false,0);
                double peak=0, rel=weight_error(out+j*Tokens,work->tmp,Tokens,&peak);
                fprintf(stderr,"prefix window=%d projection=%d l2=%.10g abs=%.10g\n",window,j,rel,peak);
                require_ok(rel<=limit,"Bad QKV projection");
            }
        }
    }
}

int nf_prefix_end(void) {
    @autoreleasepool {
        require_ok(g_compile_count==prefix_programs,"Unexpected QKV recompilation");
        free_kern(prefix_kernel);
        free_run(run);
        free(scores); free(work); free(model);
        return prefix_calls;
    }
}
