// In-process bridge for the serial MLX, Accelerate and ANE comparison.
// Reuse the exact ANE update and CPU validation from the archived experiment.
#include "ffn_reuse.m"

static StoryModel *model;
static Workspace *work;
static Window batch[Windows];
static Chain kernels;
static Run *run;
static Output *tape;
static float *scores;
static int backend;
#ifdef NF_ATTENTION
static int expected_programs=6;
#endif

double nf_prepare(const char *path, const char *corpus) {
    @autoreleasepool {
        model=story_model(path);
        work=checked_zero(sizeof(*work));
        tape=checked_zero(NLAYERS*sizeof(*tape));
        scores=checked_zero(EvalWindows*sizeof(work->logits));
        rope_init(work);
        load_windows(batch,corpus);
        ane_init();
        kernels=band_config("dyband16");
        double t=ms();
        init_chain(&kernels);
        return ms()-t;
    }
}

void nf_tokens(int index, uint16_t *out) {
    require_ok(index>=0 && index<TrainWindows,"Invalid sample");
    memcpy(out,batch[index].ids,sizeof(batch[index].ids));
}

static void cpu_forward_layer(int l, float *input, float *output) {
    reference(&run->w[l],model->ffn[l],input,&tape[l]);
    memcpy(output,tape[l].next,sizeof(tape[l].next));
}

// Cache all forward activations on the CPU. The model's standard FP32
// backward helper includes all three activation gradients.
static double cpu_step(int step) {
    model_forward(model,work,run,batch[step-1].ids,SEQ,true);
    Score score=classify(model,work,batch[step-1].ids+1,true);
    for (int l=Last;l>=0;l--) {
        Output *o=&tape[l];
        Weights *p=&run->w[l], *g=&run->s->b.sum;
        Grad *a=&run->s->out;
        backward_fp32(p,work->dy,o->h1,o->h3,a,run->s->scratch.dg);
        norm_back(work->dx,a->dx,work->a[l].mid,model->ffn[l],work->dy);
        float *src[]={a->dh1,work->dy,a->dh3};
        float *dest[]={g->w1,g->w2,g->w3};
        float *params[]={p->w1,p->w2,p->w3};
        for (int j=0;j<3;j++) {
            int m=j==1?DIM:HIDDEN, n=j==1?HIDDEN:DIM;
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,SEQ,
                        1,src[j],SEQ,j==1?o->gate:o->norm,SEQ,0,dest[j],n);
        }
        attention_back(model,work,l);
        for (int j=0;j<3;j++)
            adam_update(params[j],dest[j],&run->adam[l][j],step,rate,0.9f,0.999f,1e-8f,0);
    }
    return score.nll;
}

void nf_reset(int mode) {
    int maxMode=3;
#ifdef NF_ATTENTION
    maxMode=4;
#endif
    require_ok(mode>=0 && mode<=maxMode,"Unknown backend");
    if (run) free_run(run);
    backend=mode;
    run=start_variant(model,kernels,mode==3);
    if (mode==1) run->static_forward=cpu_forward_layer;
    // Fault in the initially zeroed moments outside the measured region.
    for (int l=0;l<NLAYERS;l++) for (int j=0;j<3;j++) {
        AdamState *a=&run->adam[l][j];
        memset(a->m,0,a->n*sizeof(float));
        memset(a->v,0,a->n*sizeof(float));
    }
}

double nf_native_step(int step) {
    @autoreleasepool {
        require_ok(backend && step>0 && step<=TrainWindows,"Unexpected native step");
        if (backend==1) return cpu_step(step);
        return update_ffn(model,work,run,batch+step-1,1,step,NULL).nll;
    }
}

// Transfer only for FP32 evaluation outside the timed MLX step.
void nf_copy_ffn(int idx, const char *bytes, size_t count) {
    require_ok(!backend && idx>=0 && idx<3*NLAYERS && count==W1_SZ*sizeof(float),"MLX weights");
    Weights *w=&run->w[idx/3];
    float *out[]={w->w1,w->w2,w->w3};
    memcpy(out[idx%3],bytes,count);
}

double nf_score(int *correct) {
    double elapsed;
    Score result=validation(model,work,run,batch,scores,false,&elapsed);
    *correct=result.correct;
    return result.nll;
}

void nf_done(void) {
    @autoreleasepool {
#ifdef NF_ATTENTION
        require_ok(g_compile_count==expected_programs,"Unexpected attention recompilation");
#else
        require_ok(g_compile_count==4,"Unexpected recompilation");
#endif
        release_chain(kernels);
        free_run(run);
        free(scores); free(tape); free(work); free(model);
    }
}
