#pragma once
// Local Stories110M experiment. Only the FFN matrices are trainable.
// Activations use [channel,position]. Attention probabilities use [head,query,key].
#include "../cli/tokenizer.h"

enum { TrainWindows=12, EvalWindows=4, Windows=TrainWindows+EvalWindows,
       Last=NLAYERS-1, BlockRounds=6 };
static const float rate=1e-5f;
static const double improvement=0.01;
static const char *const default_modes[]={"dyread16","dyband16"};

typedef struct {
    int32_t header[7];
    float embed[VOCAB*DIM], att[NLAYERS][DIM];
    float q[NLAYERS][WQ_SZ], k[NLAYERS][WQ_SZ], v[NLAYERS][WQ_SZ], o[NLAYERS][WO_SZ];
    float ffn[NLAYERS][DIM], w1[NLAYERS][W1_SZ], w2[NLAYERS][W2_SZ], w3[NLAYERS][W3_SZ];
    float final[DIM];
} StoryModel;

typedef struct {
    float x[Tokens], q[Tokens], k[Tokens], v[Tokens], prob[HEADS*SEQ*SEQ], mid[Tokens];
} Attention;

typedef struct {
    Attention a[NLAYERS];
    float norm[Tokens], tmp[Tokens], q[Tokens], k[Tokens], v[Tokens], mix[Tokens];
    float score[SEQ*SEQ], cos[HD/2][SEQ], sin[HD/2][SEQ], logits[SEQ*VOCAB];
    float final[Tokens], dy[Tokens], dx[Tokens], prev[Tokens];
    Output cpu;
} Workspace;

typedef struct {
    Weights w[NLAYERS];
    AdamState adam[NLAYERS][3];
    StabilityBuffers *s;
    Chain c;
    const char *mode;
    void (*static_forward)(int, float *, float *);
    bool reuse_last;
    double train_ms, eval_ms, hit_ms;
    double load_ms, first_ms, first_ane_ms;
    int hit;
} Run;

static void *checked_zero(size_t bytes) {
    void *p=calloc(1,bytes);
    require_ok(p!=NULL,"Allocation failed");
    return p;
}

static StoryModel *story_model(const char *path) {
    FILE *f=fopen(path,"rb");
    StoryModel *m=checked_zero(sizeof(*m));
    require_ok(f && fread(m,sizeof(*m),1,f)==1,"Cannot read model weights");
    fclose(f);
    int32_t expected[]={DIM,HIDDEN,NLAYERS,HEADS,HEADS,VOCAB};
    require_ok(!memcmp(expected,m->header,sizeof(expected)) && m->header[6]>=SEQ,
               "Expected tied Llama weights matching this binary and context length");
    return m;
}

// Start each 257-token window at BOS. Keep the two portions far apart.
typedef struct { uint16_t ids[SEQ+1]; long offset; } Window;
static void load_windows(Window *samples, const char *path) {
    FILE *f=fopen(path,"rb");
    require_ok(f && !fseek(f,0,SEEK_END),"Cannot read TinyStories tokens");
    long size=ftell(f)/2;
    require_ok(size>4*Windows*(SEQ+1),"TinyStories file too short");
    for (int i=0; i<Windows; ++i) {
        long offset=i<TrainWindows ? i*2048L : size/2+(i-TrainWindows)*2048L;
        require_ok(!fseek(f,offset*2,SEEK_SET),"Token seek failed");
        Window *s=&samples[i];
        do {
            require_ok(fread(s->ids,2,1,f)==1,"No BOS in corpus");
        } while (s->ids[0]!=1);
        s->offset=ftell(f)/2-1;
        require_ok(s->offset<offset+2048-SEQ && fread(s->ids+1,2,SEQ,f)==SEQ,"Invalid story window");
        for (int t=0;t<=SEQ;t++) require_ok(s->ids[t]<VOCAB,"Bad token ID");
        for (int j=0;j<i;j++) {
            require_ok(samples[j].offset+SEQ<s->offset,"Overlapping windows");
            require_ok(memcmp(samples[j].ids,s->ids,sizeof(s->ids))!=0,"Duplicate window");
        }
        fprintf(stderr,"window=%d offset=%ld split=%s\n",i,s->offset,i<TrainWindows?"train":"eval");
    }
    fclose(f);
}

static void rope_init(Workspace *b) {
    for (int j=0;j<HD/2;j++) for (int t=0;t<SEQ;t++) {
        float a=t*powf(10000.f,-2.f*j/HD);
        b->cos[j][t]=cosf(a);
        b->sin[j][t]=sinf(a);
    }
}

static void rotate_heads(Workspace *b, float *x, int n, float sign) {
    for (int d=0;d<DIM;d+=2) {
        int j=(d%HD)/2;
        for (int t=0;t<n;t++) {
            int i=d*n+t;
            float a=x[i], z=x[i+n], c=b->cos[j][t], s=sign*b->sin[j][t];
            x[i]=a*c-z*s;
            x[i+n]=a*s+z*c;
        }
    }
}

static void project(float *out, const float *w, const float *x, int n, int rows, int cols,
                    bool transpose, float beta) {
    cblas_sgemm(CblasRowMajor,transpose?CblasTrans:CblasNoTrans,CblasNoTrans,rows,n,cols,
                1,w,transpose?rows:cols,x,n,beta,out,n);
}

static float softmax_row(float *p, int n, float peak) {
    float neg=-peak, sum;
    vDSP_vsadd(p,1,&neg,p,1,n);
    vvexpf(p,p,&n);
    vDSP_sve(p,1,&sum,n);
    float inv=1/sum;
    vDSP_vsmul(p,1,&inv,p,1,n);
    return sum;
}

static void attend(const StoryModel *m, Workspace *b, Attention *a, int l, int n) {
    rmsnorm(b->norm,a->x,m->att[l],DIM,n);
    project(a->q,m->q[l],b->norm,n,DIM,DIM,false,0);
    project(a->k,m->k[l],b->norm,n,DIM,DIM,false,0);
    project(a->v,m->v[l],b->norm,n,DIM,DIM,false,0);
    rotate_heads(b,a->q,n,1);
    rotate_heads(b,a->k,n,1);
    for (int h=0;h<HEADS;h++) {
        int i=h*HD*n;
        float *p=a->prob+h*n*n;
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,n,n,HD,1/sqrtf(HD),
                    a->q+i,n,a->k+i,n,0,p,n);
        for (int t=0;t<n;t++) {
            float *row=p+t*n, peak;
            vDSP_maxv(row,1,&peak,t+1);
            softmax_row(row,t+1,peak);
            memset(row+t+1,0,(n-t-1)*sizeof(float));
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,HD,n,n,1,a->v+i,n,p,n,0,b->mix+i,n);
    }
    memcpy(a->mid,a->x,DIM*n*sizeof(float));
    project(a->mid,m->o[l],b->mix,n,DIM,DIM,false,1);
}

// Frozen RMS weights. Apply w only to the incoming gradient, before the projection.
static void norm_back(float *out, const float *dy, const float *x, const float *w,
                      const float *residual) {
    float ss[SEQ]={0}, dot[SEQ]={0};
    for (int d=0;d<DIM;d++) for (int t=0;t<SEQ;t++) {
        int i=d*SEQ+t;
        ss[t]+=x[i]*x[i];
        dot[t]+=w[d]*dy[i]*x[i];
    }
    for (int t=0;t<SEQ;t++) {
        ss[t]=1/sqrtf(ss[t]/DIM+1e-5f);
        dot[t]*=ss[t]*ss[t]/DIM;
    }
    for (int d=0;d<DIM;d++) for (int t=0;t<SEQ;t++) {
        int i=d*SEQ+t;
        out[i]=(residual?residual[i]:0)+ss[t]*(w[d]*dy[i]-x[i]*dot[t]);
    }
}

static void attention_back(const StoryModel *m, Workspace *b, int l) {
    Attention *a=&b->a[l];
    project(b->mix,m->o[l],b->dx,SEQ,DIM,DIM,true,0);
    for (int h=0;h<HEADS;h++) {
        int i=h*HD*SEQ;
        const float *p=a->prob+h*SEQ*SEQ;
        float *ds=b->score;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,HD,SEQ,SEQ,1,b->mix+i,SEQ,p,SEQ,0,b->v+i,SEQ);
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,SEQ,SEQ,HD,1,b->mix+i,SEQ,a->v+i,SEQ,0,ds,SEQ);
        for (int t=0;t<SEQ;t++) {
            int row=t*SEQ;
            float dot;
            vDSP_dotpr(ds+row,1,p+row,1,&dot,SEQ);
            for (int j=row;j<row+SEQ;j++) ds[j]=p[j]*(ds[j]-dot)/sqrtf(HD);
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,HD,SEQ,SEQ,1,a->k+i,SEQ,ds,SEQ,0,b->q+i,SEQ);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,HD,SEQ,SEQ,1,a->q+i,SEQ,ds,SEQ,0,b->k+i,SEQ);
    }
    rotate_heads(b,b->q,SEQ,-1);
    rotate_heads(b,b->k,SEQ,-1);
    project(b->tmp,m->q[l],b->q,SEQ,DIM,DIM,true,0);
    project(b->tmp,m->k[l],b->k,SEQ,DIM,DIM,true,1);
    project(b->tmp,m->v[l],b->v,SEQ,DIM,DIM,true,1);
    norm_back(b->dy,b->tmp,a->x,m->att[l],b->dx);
}

#ifdef NF_ATTENTION
static void timed_attention(const StoryModel *, Workspace *, Run *, int, bool);
#endif

// FP32 evaluation also accepts a short prefix for greedy decoding.
static void cpu_ffn(const Weights *w, const float *rms, const float *x, float *next, Output *o, int n) {
    if (n==SEQ) {
        reference(w,rms,x,o);
        memcpy(next,o->next,sizeof(o->next));
        return;
    }
    rmsnorm(o->norm,x,rms,DIM,n);
    project(o->h1,w->w1,o->norm,n,HIDDEN,DIM,false,0);
    project(o->h3,w->w3,o->norm,n,HIDDEN,DIM,false,0);
    for (int i=0;i<HIDDEN*n;i++) o->gate[i]=o->h1[i]/(1+expf(-o->h1[i]))*o->h3[i];
    memcpy(next,x,DIM*n*sizeof(float));
    project(next,w->w2,o->gate,n,DIM,HIDDEN,false,1);
}

static void model_forward(const StoryModel *m, Workspace *b, Run *r, const uint16_t *ids,
                          int n, bool train) {
    require_ok(n>0 && n<=SEQ && (!train || n==SEQ),"Wrong context length");
    if (train) r->load_ms=r->first_ms=r->first_ane_ms=0;
    embed_lookup(b->a[0].x,m->embed,ids,DIM,n);
    for (int l=0;l<NLAYERS;l++) {
        Attention *a=&b->a[l];
#ifdef NF_ATTENTION
        if (train) timed_attention(m,b,r,l,false);
        else
#endif
            attend(m,b,a,l,n);
        float *next=l==Last?b->final:b->a[l+1].x;
        if (train && r->static_forward) {
            r->static_forward(l,a->mid,next);
        } else if (train) {
            Time time={0};
            double begin=ms();
            stage_chain(r->c,&r->w[l],&r->s->b);
            double loaded=ms();
            forward_output(r->c,a->mid,m->ffn[l],&r->s->b,&time);
            io_read_fp16(r->c.forward->ioOut,next,0,DIM,SEQ);
            r->load_ms+=loaded-begin;
            r->first_ms+=ms()-loaded;
            r->first_ane_ms+=time.eval;
        } else cpu_ffn(&r->w[l],m->ffn[l],a->mid,next,&b->cpu,n);
    }
    rmsnorm(b->norm,b->final,m->final,DIM,n);
    // Token-major logits, tied classifier. Only the final token for decoding.
    int rows=n==SEQ?n:1;
    cblas_sgemm(CblasRowMajor,CblasTrans,CblasTrans,rows,VOCAB,DIM,1,b->norm+n-rows,n,
                m->embed,DIM,0,b->logits,VOCAB);
}

typedef struct { double nll; int correct; } Score;
static Score classify(const StoryModel *m, Workspace *b, const uint16_t *targets, bool train) {
    Score result={0};
    for (int t=0;t<SEQ;t++) {
        float *p=b->logits+t*VOCAB, peak;
        vDSP_Length best;
        vDSP_maxvi(p,1,&peak,&best,VOCAB);
        int target=targets[t];
        float delta=peak-p[target];
        float sum=softmax_row(p,VOCAB,peak);
        result.nll+=(delta+log(sum))/SEQ;
        result.correct+=best==(vDSP_Length)target;
        if (train) p[target]-=1;
    }
    require_ok(isfinite(result.nll),"Nonfinite cross entropy");
    if (train) {
        cblas_sgemm(CblasRowMajor,CblasTrans,CblasTrans,DIM,SEQ,VOCAB,1.f/SEQ,m->embed,DIM,
                    b->logits,VOCAB,0,b->tmp,SEQ);
        norm_back(b->dy,b->tmp,b->final,m->final,NULL);
    }
    return result;
}

static Run *start_run(const StoryModel *m, Chain c, const char *mode) {
    Run *r=checked_zero(sizeof(*r));
    r->c=c;
    r->mode=mode;
    r->s=alloc_stability_buffers(c.activation_sum==StagedDX,!c.fuse_dy_split);
    for (int l=0;l<NLAYERS;l++) {
        memcpy(r->w[l].w1,m->w1[l],sizeof(m->w1[l]));
        memcpy(r->w[l].w2,m->w2[l],sizeof(m->w2[l]));
        memcpy(r->w[l].w3,m->w3[l],sizeof(m->w3[l]));
        for (int j=0;j<3;j++) {
            AdamState a=adam_alloc(j==0?W1_SZ:j==1?W2_SZ:W3_SZ);
            require_ok(a.m && a.v,"Cannot allocate Adam state");
            r->adam[l][j]=a;
        }
    }
    return r;
}

static void free_run(Run *r) {
    for (int l=0;l<NLAYERS;l++) for (int j=0;j<3;j++) adam_free(&r->adam[l][j]);
    free(r->s->part);
    free(r->s);
    free(r);
}

static void check_state(Run *a, Run *b) {
    require_ok(!memcmp(a->w,b->w,sizeof(a->w)),"Different FFN weights");
    for (int l=0;l<NLAYERS;l++) for (int j=0;j<3;j++) {
        AdamState x=a->adam[l][j], y=b->adam[l][j];
        require_ok(!memcmp(x.m,y.m,x.n*sizeof(float)) && !memcmp(x.v,y.v,x.n*sizeof(float)),
                   "Different Adam states");
    }
}

typedef struct {
    double elapsed, stage, prep, update;
    double replay, replay_ane, grad_ane, grad_setup, backward;
    int passes, splits, calls;
    float peaks[MaxPasses], factors[MaxPasses];
} Block;

// Recompute forward activations during backward to reuse a single set of four
// compiled programs and their surfaces for every layer. The timer includes it.
static Block block_from_input(const StoryModel *m, Workspace *b, Run *r, int l,
                              float *readout, bool retained) {
    StabilityBuffers *s=r->s;
    Block result={0};
    double start=ms();
    memcpy(s->x,b->a[l].mid,sizeof(s->x));
    memcpy(s->b.original_dy,b->dy,sizeof(b->dy));
    if (!retained) {
        double stage=ms();
        stage_chain(r->c,&r->w[l],&s->b);
        result.stage=ms()-stage;
    } else {
        require_ok(l==Last && r->reuse_last && !r->static_forward,"Wrong retained layer");
    }
    StabilityTime cost;
    result.passes=stability_step(r->c,m->ffn[l],Bands,s,result.factors,&cost,retained);
    result.splits=cost.dy_splits;
    result.prep=cost.dy_prep_input;
    result.replay=cost.forward;
    result.replay_ane=cost.forward_eval;
    result.grad_ane=cost.grad_eval;
    result.grad_setup=cost.prep+cost.back_input+cost.dw2_input;
    result.calls=cost.calls;
    memcpy(result.peaks,cost.scale_peaks,sizeof(result.peaks));
    if (readout) io_read_fp16(r->c.forward->ioOut,readout,0,DIM,SEQ);
    norm_back(b->dx,s->out.dx,s->x,m->ffn[l],b->dy);
    result.elapsed=ms()-start;
    return result;
}

static Block full_block(const StoryModel *m, Workspace *b, Run *r, int l, float *readout) {
    return block_from_input(m,b,r,l,readout,false);
}

// A finite difference on a real attention input checks the path between FFNs.
static void check_attention(const StoryModel *m, Workspace *b, int l) {
    Attention *a=checked_zero(sizeof(*a));
    float *dir=checked_zero(sizeof(b->dx));
    float peak=gradient_peak(b->a[l].x,NULL);
    float eps=peak*0.0001f;
    double exact=0, fd=0;
    for (int i=0;i<Tokens;i++) {
        dir[i]=copysignf(1,b->dy[i]);
        exact+=(double)b->dy[i]*dir[i];
    }
    for (int sign=-1;sign<=1;sign+=2) {
        for (int i=0;i<Tokens;i++) a->x[i]=b->a[l].x[i]+sign*eps*dir[i];
        attend(m,b,a,l,SEQ);
        for (int i=0;i<Tokens;i++) fd+=sign*(double)a->mid[i]*b->dx[i];
    }
    double rel=fabs(fd/(2*eps)-exact)/exact;
    fprintf(stderr,"attention_layer=%d directional_rel=%.9g\n",l,rel);
    require_ok(rel<0.005,"Attention backward check failed");
    free(dir);
    free(a);
}

// Measure a complete FFN (including input normalization and both residual paths)
// with real upstream gradients before applying any optimizer updates.
static void measure_blocks(const StoryModel *m, Workspace *b, Run **runs, const Window *sample) {
    model_forward(m,b,runs[0],sample->ids,SEQ,true);
    Score initial=classify(m,b,sample->ids+1,true);
    fprintf(stderr,"first_ane_nll=%.9f\n",initial.nll);
    float *output=checked_zero(sizeof(b->dx));
    for (int l=Last;l>=0;l--) {
        Block t[2];
        StabilityBuffers *a=runs[0]->s,*z=runs[1]->s;
        for (int k=-1;k<BlockRounds;k++) {
            for (int j=0;j<2;j++) {
                int i=(k+j)&1;
                t[i]=full_block(m,b,runs[i],l,i?output:b->prev);
            }
            require_ok(!memcmp(b->prev,output,sizeof(b->prev)) &&
                       !memcmp(output,l==Last?b->final:b->a[l+1].x,sizeof(b->final)),
                       "Forward recomputation differs");
            require_ok(t[0].passes==t[1].passes && t[0].splits==t[1].splits &&
                       !memcmp(t[0].peaks,t[1].peaks,t[0].passes*sizeof(float)) &&
                       !memcmp(t[0].factors,t[1].factors,t[0].passes*sizeof(float)) &&
                       !memcmp(&a->out,&z->out,sizeof(a->out)) &&
                       !memcmp(&a->b.sum,&z->b.sum,sizeof(a->b.sum)),"Different real gradients");
            if (k>=0) for (int i=0;i<2;i++)
                fprintf(stderr,"block layer=%d pair=%d mode=%s passes=%d splits=%d stage_ms=%.6f prep_ms=%.6f total_ms=%.6f replay_ms=%.6f replay_ane_ms=%.6f grad_ane_ms=%.6f setup_grad_ms=%.6f\n",
                        l,k,runs[i]->mode,t[i].passes,t[i].splits,t[i].stage,t[i].prep,t[i].elapsed,
                        t[i].replay,t[i].replay_ane,t[i].grad_ane,t[i].grad_setup);
        }
        stability_reference(&runs[0]->w[l],m->ffn[l],a);
        norm_back(b->prev,a->ref.dx,a->x,m->ffn[l],b->dy);
        const float *ane[]={a->out.dx,a->out.dh1,a->out.dh3,a->b.sum.w1,a->b.sum.w2,a->b.sum.w3,b->dx,output};
        const float *cpu[]={a->ref.dx,a->ref.dh1,a->ref.dh3,a->b.sum_ref.w1,a->b.sum_ref.w2,a->b.sum_ref.w3,b->prev,a->tap.next};
        int count[]={Tokens,Wide,Wide,W1_SZ,W2_SZ,W3_SZ,Tokens,Tokens};
        const char *name[]={"dx","dh1","dh3","dw1","dw2","dw3","residual_dx","next"};
        for (int i=0;i<8;i++) {
            double peak=0, rel=weight_error(ane[i],cpu[i],count[i],&peak);
            fprintf(stderr,"error layer=%d tensor=%s l2=%.9g max_abs=%.9g\n",l,name[i],rel,peak);
            require_ok(rel<=limit,"Real FFN error exceeds tolerance");
        }
        attention_back(m,b,l);
        if (l==Last || l==0) check_attention(m,b,l);
    }
    free(output);
}

static Block train_one(const StoryModel *m, Workspace *b, Run *r, const Window *sample,
                       int step, Score *score) {
    Block total={0};
    double start=ms();
    model_forward(m,b,r,sample->ids,SEQ,true);
    *score=classify(m,b,sample->ids+1,true);
    for (int l=Last;l>=0;l--) {
        Block t=full_block(m,b,r,l,NULL);
        total.stage+=t.stage;
        total.replay+=t.replay;
        total.replay_ane+=t.replay_ane;
        total.grad_ane+=t.grad_ane;
        total.grad_setup+=t.grad_setup;
        total.backward+=t.elapsed-t.stage-t.replay;
        total.calls+=t.calls+1;  // Include the initial forward per layer.
        total.prep+=t.prep;
        total.passes+=t.passes;
        total.splits+=t.splits;
        attention_back(m,b,l);
        double begin=ms();
        Weights *w=&r->w[l], *g=&r->s->b.sum;
        float *p[]={w->w1,w->w2,w->w3};
        const float *grad[]={g->w1,g->w2,g->w3};
        for (int j=0;j<3;j++)
            adam_update(p[j],grad[j],&r->adam[l][j],step,rate,0.9f,0.999f,1e-8f,0);
        total.update+=ms()-begin;
    }
    total.elapsed=ms()-start;
    require_ok(total.calls==2*NLAYERS+3*total.passes &&
               total.replay>=total.replay_ane && total.backward>=total.grad_ane+total.grad_setup &&
               total.elapsed>=total.update+r->load_ms+r->first_ms+total.stage+total.replay+total.backward,
               "Invalid training profile");
    r->train_ms+=total.elapsed;
    return total;
}

static Score validation(const StoryModel *m, Workspace *b, Run *r, Window *samples,
                        float *snapshot, bool compare, double *elapsed) {
    Score result={0};
    *elapsed=0;
    for (int i=0;i<EvalWindows;i++) {
        const uint16_t *ids=samples[TrainWindows+i].ids;
        double start=ms();
        model_forward(m,b,r,ids,SEQ,false);
        *elapsed+=ms()-start;
        float *saved=snapshot+(size_t)i*SEQ*VOCAB;
        if (compare) require_ok(!memcmp(saved,b->logits,sizeof(b->logits)),"Different held-out logits");
        else memcpy(saved,b->logits,sizeof(b->logits));
        start=ms();
        Score s=classify(m,b,ids+1,false);
        *elapsed+=ms()-start;
        result.nll+=s.nll/EvalWindows;
        result.correct+=s.correct;
    }
    return result;
}

// Encode ASCII cloze prompts with the project's BPE, including the leading space.
// Refuse a lossy encoding instead of scoring a different prompt.
static int encode_checked(NFTokenizer *tok, const char *text, uint16_t *ids) {
    int n=nf_tokenizer_encode(tok,text,ids,SEQ-1);
    const char *p=text;
    for (int i=0;i<n;i++) {
        const char *part=nf_tokenizer_decode(tok,ids[i]);
        size_t len=strlen(part);
        require_ok(!strncmp(p,part,len),"BPE round trip failed");
        p+=len;
    }
    require_ok(n>0 && !*p,"Incomplete BPE prompt");
    return n;
}

static double completion(const StoryModel *m, Workspace *b, Run *r, NFTokenizer *tok,
                         const char *prompt, const char *answer) {
    uint16_t ids[SEQ]={1}, tail[SEQ];
    int n=1+encode_checked(tok,prompt,ids+1);
    int len=encode_checked(tok,answer,tail);
    require_ok(n+len<SEQ,"Prompt too long");
    double logp=0;
    for (int j=0;j<len;j++) {
        model_forward(m,b,r,ids,n,false);
        float peak;
        vDSP_maxv(b->logits,1,&peak,VOCAB);
        logp+=b->logits[tail[j]]-peak;
        logp-=log(softmax_row(b->logits,VOCAB,peak));
        ids[n++]=tail[j];
    }
    require_ok(isfinite(logp),"Invalid completion score");
    return logp;
}

static void questions(const StoryModel *m, Workspace *b, Run **runs, NFTokenizer *tok, Window *samples) {
    int count=runs[1]?2:1;
    const char *tests[][3]={
        {" The little dog began to"," bark"," meow"},
        {" The little cat began to"," meow"," bark"},
        {" The sun shines during the"," day"," night"},
        {" The snow was very"," cold"," hot"},
        {" The color of the clear sky is"," blue"," green"},
        {" A little fish lives in the"," water"," tree"},
        {" Du plius du yra"," keturi"," trys"},
        {" Lietuvos sostine yra"," Vilnius"," Londonas"}
    };
    for (int j=0;j<8;j++) {
        double base=0;
        for (int i=0;i<count;i++) {
            double yes=completion(m,b,runs[i],tok,tests[j][0],tests[j][1]);
            double no=completion(m,b,runs[i],tok,tests[j][0],tests[j][2]);
            fprintf(stderr,"choice id=%d mode=%s correct=%d logp_yes=%.9f logp_no=%.9f\n",j,runs[i]->mode,yes>no,yes,no);
            if (!i) base=yes-no;
            else require_ok(base==yes-no,"Different cloze scores");
        }
    }
    for (int j=0;j<EvalWindows;j++) {
        uint16_t ids[2][SEQ]={{0}};
        for (int i=0;i<count;i++) {
            memcpy(ids[i],samples[TrainWindows+j].ids,16*sizeof(uint16_t));
            fprintf(stderr,"generation id=%d mode=%s tokens=",j,runs[i]->mode);
            for (int n=16;n<32;n++) {
                model_forward(m,b,runs[i],ids[i],n,false);
                float peak;
                vDSP_Length best;
                vDSP_maxvi(b->logits,1,&peak,&best,VOCAB);
                require_ok(isfinite(peak) && best<VOCAB,"Invalid generated token");
                ids[i][n]=(uint16_t)best;
                fprintf(stderr,"%s%u",n==16?"":"-",ids[i][n]);
                if (best==2) break;
            }
            fputc('\n',stderr);
        }
        require_ok(count==1 || !memcmp(ids[0],ids[1],sizeof(ids[0])),"Different completions");
    }
}

static int run_stories(double start, const char *model, const char *corpus, const char *tokenizer, bool days) {
    StoryModel *m=story_model(model);
    Window samples[Windows];
    load_windows(samples,corpus);
    NFTokenizer tok={0};
    require_ok(nf_tokenizer_load(&tok,tokenizer,VOCAB),"Cannot load tokenizer");
    Workspace *b=checked_zero(sizeof(*b));
    rope_init(b);
    const char *const *labels=days ? day_modes : default_modes;
    Chain c=band_config(labels[0]);
    double build=ms();
    init_chain(&c);
    double first_build=ms()-build;
    Chain updated=band_config(labels[1]);
    if (days) {
        init_chain(&updated);
    } else {
        updated=c;
        updated.fuse_dy_split=true;
    }
    double compile_ms=ms()-build;
    int programs=days ? 8 : 4;
    require_ok(g_compile_count==programs,"Unexpected program count");
    fprintf(stderr,"baseline=%s candidate=%s separate_programs=%d first_setup_ms=%.6f extra_setup_ms=%.6f\n",
            labels[0],labels[1],days,first_build,compile_ms-first_build);
    Run *runs[]={start_run(m,c,labels[0]),start_run(m,updated,labels[1])};
    check_state(runs[0],runs[1]);
    float *snapshot=checked_zero(EvalWindows*sizeof(b->logits));
    fprintf(stderr,"setup_ms=%.6f compile_ms=%.6f params=%d lr=%.9g target_drop=%.6f\n",
            ms()-start,compile_ms,NLAYERS*(W1_SZ+W2_SZ+W3_SZ),rate,improvement);
    double blocks=ms();
    measure_blocks(m,b,runs,&samples[0]);
    fprintf(stderr,"blocks_ms=%.6f\n",ms()-blocks);
    puts("step,mode,order,tokens,train_nll,step_ms,train_ms,adam_ms,dy_prep_ms,passes,splits,eval_ms,eval_cum_ms,nll,ppl,correct,eval_tokens,target,hit,"
         "load_ms,first_ms,reload_ms,replay_ms,ffn_backward_ms,other_ms,first_ane_ms,replay_ane_ms,grad_ane_ms,grad_setup_ms,ane_calls");
    double target=0;
    for (int step=0;step<=TrainWindows;step++) @autoreleasepool {
        Block cost[2]={0};
        Score train[2]={0};
        if (step) {
            for (int j=0;j<2;j++) {
                int i=(step+j-1)&1;
                cost[i]=train_one(m,b,runs[i],&samples[step-1],step,&train[i]);
            }
            check_state(runs[0],runs[1]);
            require_ok(train[0].nll==train[1].nll && cost[0].passes==cost[1].passes &&
                       cost[0].splits==cost[1].splits,"Training diverged");
        }
        double first=0;
        for (int j=0;j<2;j++) {
            int i=(step+j+1)&1;
            Run *r=runs[i];
            double eval;
            Score valid=validation(m,b,r,samples,snapshot,j==1,&eval);
            if (!j) first=valid.nll;
            else require_ok(first==valid.nll,"Validation diverged");
            r->eval_ms+=eval;
            if (!step) target=valid.nll-improvement;
            if (!r->hit && valid.nll<=target) {
                r->hit=step;
                r->hit_ms=r->train_ms;
            }
            printf("%d,%s,%d,%d,",step,runs[i]->mode,j,step*SEQ);
            if (step) printf("%.10f",train[i].nll);
            Block t=cost[i];
            printf(",%.6f,%.6f,%.6f,",t.elapsed,r->train_ms,t.update);
            // The older kernel packs dy and h together. No isolated dy time exists.
            if (r->c.dy_layout!=SeparateDY) printf("%.6f",t.prep);
            printf(",%d,%d,%.6f,%.6f,%.10f,%.10f,%d,%d,%.10f,%d",t.passes,t.splits,
                   eval,r->eval_ms,valid.nll,exp(valid.nll),valid.correct,SEQ*EvalWindows,target,r->hit);
            double load=step?r->load_ms:0, first_forward=step?r->first_ms:0;
            double other=t.elapsed-load-first_forward-t.stage-t.replay-t.backward-t.update;
            printf(",%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d\n",
                   load,first_forward,t.stage,t.replay,t.backward,other,step?r->first_ane_ms:0,
                   t.replay_ane,t.grad_ane,t.grad_setup,t.calls);
        }
        require_ok(g_compile_count==programs,"Training recompiled ANE programs");
        fprintf(stderr,"step=%d state_equal=1 logits_equal=1 nll=%.9f\n",step,first);
        fflush(stdout);
    }
    for (int i=0;i<2;i++)
        fprintf(stderr,"mode=%s train_ms=%.6f eval_ms=%.6f hit=%d hit_train_ms=%.6f\n",
                runs[i]->mode,runs[i]->train_ms,runs[i]->eval_ms,runs[i]->hit,runs[i]->hit_ms);
    questions(m,b,runs,&tok,samples);
    free(snapshot);
    free_run(runs[0]);
    free_run(runs[1]);
    nf_tokenizer_free(&tok);
    free(m);
    free(b);
    if (days) release_chain(updated);
    release_chain(c);
    fprintf(stderr,"compiles=%d program_ms=%.6f result=PASS\n",g_compile_count,ms()-start);
    return EXIT_SUCCESS;
}

