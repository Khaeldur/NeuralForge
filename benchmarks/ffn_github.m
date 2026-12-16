// Same real-text driver as --train-stories-days. Only the FFN path changes.
#include <CommonCrypto/CommonDigest.h>
#define main ffn_benchmark_entry
#include "ffn_backward.m"
#undef main

extern void source_init(void), source_release(void), source_close(void), source_wait(void);
extern int source_count(void);
extern void source_compile(int,float *,float *,float *,float *);
extern void source_forward(int,float *,float *);
extern void source_backward(int,float *,float *,float *,float *,float *,float *,float *,float *);

static void source_grads(Run *r, Workspace *b, int l) {
    Grad *g=&r->s->out;
    Weights *dw=&r->s->b.sum;
    memset(dw,0,sizeof(*dw)); // CLI SGEMM uses beta=1
    source_backward(l,b->dy,b->dx,g->dx,g->dh1,g->dh3,dw->w1,dw->w2,dw->w3);
}

// A matched block check with identical mid and dy from dyband16, outside training.
static void source_compare(StoryModel *m, Workspace *b, Run *old, Window *samples) {
    Chain c=band_config("dyband16");
    double begin=ms();
    init_chain(&c);
    fprintf(stderr,"comparison_dynamic_setup_ms=%.6f\n",ms()-begin);
    Run *now=start_run(m,c,"dyband16");
    model_forward(m,b,now,samples[0].ids,SEQ,true);
    classify(m,b,samples[0].ids+1,true);
    float *output=checked_zero(sizeof(b->dx)), *old_dx=checked_zero(sizeof(b->dx));
    for (int l=Last;l>=0;l--) {
        for (int k=-1;k<BlockRounds;k++) {
            double cost[2];
            for (int j=0;j<2;j++) {
                if ((k+j)&1) {
                    Block current=full_block(m,b,now,l,b->prev);
                    cost[1]=current.elapsed;
                } else {
                    double start=ms();
                    source_forward(l,b->a[l].mid,output);
                    source_grads(old,b,l);
                    source_wait();
                    cost[0]=ms()-start;
                    memcpy(old_dx,b->dx,sizeof(b->dx));
                }
            }
            if (k>=0) fprintf(stderr,"warm layer=%d pair=%d github_ms=%.6f dyband16_ms=%.6f\n",
                             l,k,cost[0],cost[1]);
        }
        // The last measured pair ends with the static variant. Restore dynamic dx.
        full_block(m,b,now,l,b->prev);
        StabilityBuffers *s=now->s;
        stability_reference(&now->w[l],m->ffn[l],s);
        norm_back(b->tmp,s->ref.dx,s->x,m->ffn[l],b->dy);
        const float *ref[]={s->ref.dx,s->ref.dh1,s->ref.dh3,s->b.sum_ref.w1,s->b.sum_ref.w2,
                            s->b.sum_ref.w3,b->tmp,s->tap.next};
        int size[]={Tokens,Wide,Wide,W1_SZ,W2_SZ,W3_SZ,Tokens,Tokens};
        const char *names[]={"dx","dh1","dh3","dw1","dw2","dw3","residual_dx","next"};
        for (int i=0;i<2;i++) {
            Run *r=i?now:old;
            Grad *g=&r->s->out;
            Weights *dw=&r->s->b.sum;
            const float *v[]={g->dx,g->dh1,g->dh3,dw->w1,dw->w2,dw->w3,i?b->dx:old_dx,i?b->prev:output};
            for (int j=0;j<8;j++) {
                double absolute=0, rel=weight_error(v[j],ref[j],size[j],&absolute);
                fprintf(stderr,"matched layer=%d mode=%s tensor=%s l2=%.9g max_abs=%.9g\n",
                        l,r->mode,names[j],rel,absolute);
                if (i) require_ok(rel<=limit,"Dynamic reference regression");
            }
        }
        // Diagnostic only. Amplify the identical dy before the original FP16
        // path, then undo the scale on dx. Never update weights from this pass.
        float scale=32*gradient_scale(gradient_peak(b->dy,NULL));
        int zero=0, zero_ref=0, zero_now=0, zero_scaled=0;
        for (int i=0;i<Tokens;i++) {
            zero+=old->s->out.dx[i]==0;
            zero_ref+=s->ref.dx[i]==0;
            zero_now+=s->out.dx[i]==0;
        }
        memcpy(b->tmp,b->dy,sizeof(b->dy));
        vDSP_vsmul(b->tmp,1,&scale,b->dy,1,Tokens);
        source_grads(old,b,l);
        source_wait();
        memcpy(b->dy,b->tmp,sizeof(b->dy));
        for (int i=0;i<Tokens;i++) {
            old->s->out.dx[i]/=scale;
            zero_scaled+=old->s->out.dx[i]==0;
        }
        double peak=0, scaled=weight_error(old->s->out.dx,s->ref.dx,Tokens,&peak);
        fprintf(stderr,"diagnosis layer=%d elements=%d zero=%d zero_fp32=%d zero_now=%d scale=%.9g zero_scaled=%d scaled_l2=%.9g\n",
                l,Tokens,zero,zero_ref,zero_now,scale,zero_scaled,scaled);
        // Restore the dynamic input gradient for the next attention layer.
        norm_back(b->dx,s->out.dx,s->x,m->ffn[l],b->dy);
        attention_back(m,b,l);
    }
    free(old_dx); free(output);
    free_run(now);
    release_chain(c);
}

// Private, temporary binary state between fresh compiler processes. No project checkpoints.
static void transfer(FILE *f, void *p, size_t size, bool writing) {
    size_t n=writing?fwrite(p,1,size,f):fread(p,1,size,f);
    require_ok(n==size,"Incomplete FFN state");
}

static void state_io(Run *r, const char *path, bool save, int step) {
    FILE *f=fopen(path,save?"wbx":"rb");
    require_ok(f!=NULL,"Cannot open temporary FFN state");
    int seq=step;
    transfer(f,&seq,sizeof(seq),save);
    require_ok(seq==step,"Wrong optimizer step");
    transfer(f,r->w,sizeof(r->w),save);
    for (int l=0;l<NLAYERS;l++) for (int j=0;j<3;j++) {
        AdamState a=r->adam[l][j];
        transfer(f,a.m,a.n*sizeof(float),save);
        transfer(f,a.v,a.n*sizeof(float),save);
    }
    require_ok(fclose(f)==0,"State close failed");
}

// Fresh process per dynamic variant. Only FFN graph setup, training and
// teardown enter the comparison total. Validation has its own timers.
static int single_dynamic(int argc, char **argv) {
    require_ok(argc==6,"Expected --single mode model corpus tokenizer");
    require_ok(!strcmp(argv[2],day_modes[0]) || !strcmp(argv[2],day_modes[1]),"Unknown day");
    ane_init();
    StoryModel *m=story_model(argv[3]);
    Window samples[Windows];
    load_windows(samples,argv[4]);
    Workspace *b=checked_zero(sizeof(*b));
    rope_init(b);
    Chain c=band_config(argv[2]);
    double start=ms();
    init_chain(&c);
    double setup_ms=ms()-start;
    Run *r=start_run(m,c,argv[2]);
    float *snapshot=checked_zero(EvalWindows*sizeof(b->logits));
    double eval=0;
    Score base=validation(m,b,r,samples,snapshot,false,&eval);
    fprintf(stderr,"resume step=0 nll=%.10f correct=%d eval_ms=%.6f\n",base.nll,base.correct,eval);
    puts("step,mode,tokens,train_nll,compile_ms,step_ms,adam_ms,release_ms,eval_ms,nll,ppl,correct,eval_tokens,compiles");
    for (int step=1;step<=TrainWindows;step++) @autoreleasepool {
        Score train;
        Block t=train_one(m,b,r,&samples[step-1],step,&train);
        double release=0;
        if (step==TrainWindows) {
            start=ms();
            release_chain(c);
            release=ms()-start;
        }
        Score valid=validation(m,b,r,samples,snapshot,false,&eval);
        require_ok(g_compile_count==4,"Unexpected recompilation");
        printf("%d,%s,%d,%.10f,%.6f,%.6f,%.6f,%.6f,%.6f,%.10f,%.10f,%d,%d,%d\n",
               step,r->mode,step*SEQ,train.nll,step==1?setup_ms:0,t.elapsed,t.update,release,eval,
               valid.nll,exp(valid.nll),valid.correct,SEQ*EvalWindows,step==1?4:0);
    }
    NFTokenizer tok={0};
    require_ok(nf_tokenizer_load(&tok,argv[5],VOCAB),"Cannot load tokenizer");
    Run *runs[]={r,NULL};
    questions(m,b,runs,&tok,samples);
    nf_tokenizer_free(&tok);
    free(snapshot); free_run(r); free(m); free(b);
    return 0;
}

// Match the CLI's accumulation cadence but keep the same 256-token windows,
// fixed learning rate and FFN-only update as in the paired study.
static int accumulated(int argc, char **argv) {
    require_ok(argc==5,"Expected --accumulate mode model corpus");
    const char *mode=argv[2];
    bool stock=!strcmp(mode,"github");
    require_ok(stock || !strcmp(mode,day_modes[0]) || !strcmp(mode,day_modes[1]),"Unknown mode");
    enum { WindowsPerUpdate=10 };
    ane_init();
    StoryModel *m=story_model(argv[3]);
    Window samples[Windows];
    load_windows(samples,argv[4]);
    Workspace *b=checked_zero(sizeof(*b));
    rope_init(b);
    Weights *sum=checked_zero(NLAYERS*sizeof(*sum));
    float *snapshot=checked_zero(EvalWindows*sizeof(b->logits));
    if (stock) source_init();
    double start=ms();
    Chain c={.activation_sum=FirstGroupDX,.fuse_dy_split=true};
    if (stock) {
        for (int l=0;l<NLAYERS;l++)
            source_compile(l,m->ffn[l],m->w1[l],m->w2[l],m->w3[l]);
    } else {
        c=band_config(mode);
        init_chain(&c);
    }
    double compile_ms=ms()-start;
    Run *r=start_run(m,c,mode);
    if (stock) r->static_forward=source_forward;
    double eval;
    Score initial=validation(m,b,r,samples,snapshot,false,&eval);
    start=ms();
    double nll=0;
    for (int w=0;w<WindowsPerUpdate;w++) @autoreleasepool {
        model_forward(m,b,r,samples[w].ids,SEQ,true);
        Score s=classify(m,b,samples[w].ids+1,true);
        nll+=s.nll/WindowsPerUpdate;
        for (int l=Last;l>=0;l--) {
            Weights *g=&sum[l];
            if (stock) {
                Grad *out=&r->s->out;
                source_backward(l,b->dy,b->dx,out->dx,out->dh1,out->dh3,g->w1,g->w2,g->w3);
            } else {
                full_block(m,b,r,l,NULL);
                Weights *dw=&r->s->b.sum;
                vDSP_vadd(g->w1,1,dw->w1,1,g->w1,1,W1_SZ);
                vDSP_vadd(g->w2,1,dw->w2,1,g->w2,1,W2_SZ);
                vDSP_vadd(g->w3,1,dw->w3,1,g->w3,1,W3_SZ);
            }
            attention_back(m,b,l);
            if (stock) source_wait();
        }
    }
    double begin_adam=ms();
    float factor=1.f/WindowsPerUpdate;
    for (int l=0;l<NLAYERS;l++) {
        float *dw[]={sum[l].w1,sum[l].w2,sum[l].w3};
        float *weights[]={r->w[l].w1,r->w[l].w2,r->w[l].w3};
        for (int j=0;j<3;j++) {
            AdamState *a=&r->adam[l][j];
            vDSP_vsmul(dw[j],1,&factor,dw[j],1,a->n);
            adam_update(weights[j],dw[j],a,1,rate,0.9f,0.999f,1e-8f,0);
        }
    }
    double end=ms();
    if (stock) source_release();
    else release_chain(c);
    double release_ms=ms()-end;
    int compiles=stock?source_count():g_compile_count;
    require_ok(compiles==(stock?24:4),"Wrong compilation count");
    Score valid=validation(m,b,r,samples,snapshot,false,&eval);
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(r->w,(CC_LONG)sizeof(r->w),hash);
    puts("mode,windows,tokens,updates,compiles,compile_ms,step_ms,adam_ms,release_ms,total_ms,initial_nll,train_nll,nll,ppl,correct,weights_sha256");
    printf("%s,%d,%d,1,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.10f,%.10f,%.10f,%.10f,%d,",
           mode,WindowsPerUpdate,WindowsPerUpdate*SEQ,compiles,compile_ms,end-start,end-begin_adam,
           release_ms,compile_ms+(end-start)+release_ms,initial.nll,nll,valid.nll,exp(valid.nll),valid.correct);
    for (size_t j=0;j<sizeof(hash);j++) printf("%02x",hash[j]);
    puts("");
    if (stock) source_close();
    free_run(r); free(m); free(snapshot); free(sum); free(b);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc>1 && !strcmp(argv[1],"--accumulate")) return accumulated(argc,argv);
        if (argc>1 && !strcmp(argv[1],"--single")) return single_dynamic(argc,argv);
        require_ok(argc==7,"Expected model tokens tokenizer first-step state-in state-out");
        int first=atoi(argv[4]);
        require_ok(first==1 || first==4 || first==7 || first==10,"Invalid step range");
        ane_init();
        source_init();
        StoryModel *m=story_model(argv[1]);
        Window samples[Windows];
        load_windows(samples,argv[2]);
        Workspace *b=checked_zero(sizeof(*b));
        rope_init(b);
        Run *r=start_run(m,(Chain){.activation_sum=FirstGroupDX,.fuse_dy_split=true},"github");
        r->static_forward=source_forward;
        float *snapshot=checked_zero(EvalWindows*sizeof(b->logits));
        if (first>1) state_io(r,argv[5],false,first-1);
        double eval=0;
        Score base=validation(m,b,r,samples,snapshot,false,&eval);
        fprintf(stderr,"resume step=%d nll=%.10f correct=%d eval_ms=%.6f\n",first-1,base.nll,base.correct,eval);
        if (first==1) puts("step,mode,tokens,train_nll,compile_ms,step_ms,adam_ms,release_ms,eval_ms,nll,ppl,correct,eval_tokens,compiles");
        for (int step=first;step<first+3;step++) @autoreleasepool {
            double build=ms();
            int before=source_count();
            for (int l=0;l<NLAYERS;l++)
                source_compile(l,m->ffn[l],r->w[l].w1,r->w[l].w2,r->w[l].w3);
            double compiled=ms()-build;
            require_ok(source_count()-before==2*NLAYERS,"Expected 24 static compilations");
            if (step==1) source_compare(m,b,r,samples);
            double start=ms(), update=0;
            const uint16_t *ids=samples[step-1].ids;
            model_forward(m,b,r,ids,SEQ,true);
            Score train=classify(m,b,ids+1,true);
            for (int l=Last;l>=0;l--) {
                source_grads(r,b,l);
                attention_back(m,b,l); // Can overlap CPU weight gradients.
                source_wait();
                double t=ms();
                Weights *w=&r->w[l], *g=&r->s->b.sum;
                float *p[]={w->w1,w->w2,w->w3}, *grad[]={g->w1,g->w2,g->w3};
                for (int j=0;j<3;j++)
                    adam_update(p[j],grad[j],&r->adam[l][j],step,rate,0.9f,0.999f,1e-8f,0);
                update+=ms()-t;
            }
            double elapsed=ms()-start, end=ms();
            source_release();
            double release=ms()-end;
            Score valid=validation(m,b,r,samples,snapshot,false,&eval);
            printf("%d,github,%d,%.10f,%.6f,%.6f,%.6f,%.6f,%.6f,%.10f,%.10f,%d,%d,%d\n",
                   step,step*SEQ,train.nll,compiled,elapsed,update,release,eval,valid.nll,exp(valid.nll),
                   valid.correct,SEQ*EvalWindows,source_count()-before);
            fflush(stdout);
        }
        if (first<10) state_io(r,argv[6],true,first+2);
        else {
            NFTokenizer tok={0};
            require_ok(nf_tokenizer_load(&tok,argv[3],VOCAB),"Cannot load tokenizer");
            Run *runs[]={r,NULL};
            questions(m,b,runs,&tok,samples);
            nf_tokenizer_free(&tok);
        }
        fprintf(stderr,"batch first=%d compiles=%d completed=3\n",first,source_count());
        free(snapshot); free_run(r); free(m); free(b); source_close();
        return 0;
    }
}
