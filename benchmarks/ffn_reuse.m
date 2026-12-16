// Standalone test of the final FFN activation lifetime, using the existing
// local trainer and the same four shared ANE programs for both modes.
#define main ffn_benchmark_entry
#include "ffn_backward.m"
#undef main

static void same_outputs(Run *a, Run *b) {
    require_ok(!memcmp(&a->s->out,&b->s->out,sizeof(Grad)) &&
               !memcmp(&a->s->b.sum,&b->s->b.sum,sizeof(Weights)),"FFN gradient mismatch");
}

static void stress(Run **pair) {
    Data *data=checked_zero(sizeof(*data));
    StabilityBuffers *s=pair[1]->s, *control=pair[0]->s;
    int count=0, passed=0;
    puts(STABILITY_COLUMNS);
    for (uint32_t seed=42;seed<42+Pairs;seed++) {
        generate(data,seed);
        for (int set=0;set<2;set++) {
            Weights *w=&data->weights[set];
            stage_chain(pair[0]->c,w,&control->b);
            for (size_t j=0;j<sizeof(trials)/sizeof(*trials);j++) @autoreleasepool {
                Trial trial=trials[j];
                Support mask=make_trial(data,seed,trial,s);
                stability_reference(w,data->rms,s);
                memcpy(control->x,s->x,sizeof(s->x));
                memcpy(control->b.original_dy,s->b.original_dy,sizeof(s->b.original_dy));
                float a[MaxPasses]={0}, b[MaxPasses]={0};
                StabilityTime ta,tb;
                int na=stability_ane(pair[0]->c,data->rms,Bands,control,a,&ta);
                Time t={0};
                forward_output(pair[1]->c,s->x,data->rms,&s->b,&t);
                memset(&s->out,0xff,sizeof(s->out));
                memset(&s->b.sum,0xff,sizeof(s->b.sum));
                int nb=stability_step(pair[1]->c,data->rms,Bands,s,b,&tb,true);
                require_ok(na==nb && !memcmp(a,b,sizeof(a)) &&
                           !memcmp(ta.scale_peaks,tb.scale_peaks,sizeof(ta.scale_peaks)) &&
                           ta.calls==tb.calls+1 && tb.forward==0 && t.calls==1,"Stress mismatch");
                same_outputs(pair[0],pair[1]);
                printf("last16,%u,%c,%s,%d",seed,'A'+set,trial.name,nb);
                for (int i=0;i<MaxPasses;i++) printf(",%.9g",b[i]);
                passed+=stability_check(trial,&mask,s);
                count++;
            }
        }
    }
    fflush(stdout);
    fprintf(stderr,"cases=%d passed=%d exact=%d\n",count,passed,count);
    free(data);
    require_ok(passed==count && count==192,"FP32 stress failure");
}

// Run this outside timing. Last uses exactly the output that fed the classifier.
// The control then recomputes its own forward result from the identical input.
static void real_checks(StoryModel *m, Workspace *b, Run **pair, Window *samples) {
    model_forward(m,b,pair[1],samples[0].ids,SEQ,true);
    classify(m,b,samples[0].ids+1,true);
    for (int l=Last;l>=0;l--) {
        Block z=block_from_input(m,b,pair[1],l,b->prev,l==Last);
        memcpy(b->tmp,b->dx,sizeof(b->dx));
        float *next=l==Last?b->final:b->a[l+1].x;
        require_ok(!memcmp(b->prev,next,sizeof(b->prev)),"Retained output changed");
        Block a=full_block(m,b,pair[0],l,b->prev);
        require_ok(!memcmp(b->prev,next,sizeof(b->prev)) && !memcmp(b->tmp,b->dx,sizeof(b->dx)) &&
                   !memcmp(a.factors,z.factors,sizeof(a.factors)) &&
                   !memcmp(a.peaks,z.peaks,sizeof(a.peaks)) && a.passes==z.passes &&
                   a.splits==z.splits && a.calls==z.calls+(l==Last),"Real FFN mismatch");
        same_outputs(pair[0],pair[1]);
        StabilityBuffers *s=pair[1]->s;
        stability_reference(&pair[1]->w[l],m->ffn[l],s);
        norm_back(b->tmp,s->ref.dx,s->x,m->ffn[l],b->dy);
        const float *got[]={s->out.dx,s->out.dh1,s->out.dh3,s->b.sum.w1,s->b.sum.w2,s->b.sum.w3,b->dx,next};
        const float *ref[]={s->ref.dx,s->ref.dh1,s->ref.dh3,s->b.sum_ref.w1,s->b.sum_ref.w2,s->b.sum_ref.w3,
                            b->tmp,s->tap.next};
        int size[]={Tokens,Wide,Wide,W1_SZ,W2_SZ,W3_SZ,Tokens,Tokens};
        const char *names[]={"dx","dh1","dh3","dw1","dw2","dw3","residual_dx","next"};
        for (int i=0;i<8;i++) {
            double peak=0, rel=weight_error(got[i],ref[i],size[i],&peak);
            fprintf(stderr,"error layer=%d tensor=%s l2=%.10g max_abs=%.10g\n",l,names[i],rel,peak);
            require_ok(rel<=limit,"Real FP32 tolerance exceeded");
        }
        attention_back(m,b,l);
        if (l==Last || !l) check_attention(m,b,l);
    }
    fprintf(stderr,"real_exact=%d\n",NLAYERS);
}

typedef struct {
    double ms, reload, replay, nll, adam;
    int reloads, replays, calls, passes;
} StepTime;

static StepTime update_ffn(StoryModel *m, Workspace *b, Run *r, Window *samples,
                           int windows, int step, Weights *sums) {
    StepTime t={0};
    double start=ms();
    if (windows>1) memset(sums,0,NLAYERS*sizeof(*sums));
    for (int w=0;w<windows;w++) {
        const uint16_t *ids=samples[w].ids;
        model_forward(m,b,r,ids,SEQ,true);
        // Only CPU work is allowed before consuming this layer. The activation
        // is single-use, local to this window and consumed before any update.
        bool pending=r->reuse_last;
        t.nll+=classify(m,b,ids+1,true).nll/windows;
        for (int l=Last;l>=0;l--) {
            bool reuse=pending;
            pending=false;
            Block block=block_from_input(m,b,r,l,NULL,reuse);
            require_ok(!reuse || (block.stage==0 && block.replay==0 && block.replay_ane==0),
                       "Retained layer restaged");
            t.reloads+=!reuse;
            t.replays+=block.calls-3*block.passes;
            t.reload+=block.stage;
            t.replay+=block.replay;
            t.passes+=block.passes;
            t.calls+=block.calls+1;
#ifdef NF_ATTENTION
            timed_attention(m,b,r,l,true);
#else
            attention_back(m,b,l);
#endif
            Weights *g=&r->s->b.sum;
            if (windows>1) {
                Weights *acc=&sums[l];
                vDSP_vadd(g->w1,1,acc->w1,1,acc->w1,1,W1_SZ);
                vDSP_vadd(g->w2,1,acc->w2,1,acc->w2,1,W2_SZ);
                vDSP_vadd(g->w3,1,acc->w3,1,acc->w3,1,W3_SZ);
                if (w+1<windows) continue;
                g=acc;
            }
            double begin=ms();
            float *p[]={r->w[l].w1,r->w[l].w2,r->w[l].w3}, *d[]={g->w1,g->w2,g->w3};
            for (int j=0;j<3;j++) {
                AdamState *a=&r->adam[l][j];
                if (windows>1) {
                    float scale=1.f/windows;
                    vDSP_vsmul(d[j],1,&scale,d[j],1,a->n);
                }
                adam_update(p[j],d[j],a,step,rate,0.9f,0.999f,1e-8f,0);
            }
            t.adam+=ms()-begin;
        }
    }
    t.ms=ms()-start;
    r->train_ms+=t.ms;
    require_ok(t.reloads==windows*(NLAYERS-r->reuse_last) && t.replays==t.reloads &&
               t.calls==windows*NLAYERS+t.replays+3*t.passes && t.ms>=t.reload+t.replay+t.adam,
               "Unexpected FFN work");
    return t;
}

static Run *start_variant(StoryModel *m, Chain c, int mode) {
    Run *r=start_run(m,c,mode?"last16":"dyband16");
    r->reuse_last=mode!=0;
    return r;
}

static void trial_series(StoryModel *m, Workspace *b, Chain c, Window *samples,
                         NFTokenizer *tok, int windows, int round) {
    Run *pair[]={start_variant(m,c,0),start_variant(m,c,1)};
    float *snapshot=checked_zero(EvalWindows*sizeof(b->logits));
    Weights *sums=windows>1 ? checked_zero(NLAYERS*sizeof(*sums)) : NULL;
    int steps=windows==1?TrainWindows:1;
    // Touch both runs' buffers before timing. No optimizer state is changed.
    for (int i=0;i<2;i++) {
        model_forward(m,b,pair[i],samples[0].ids,SEQ,true);
        classify(m,b,samples[0].ids+1,true);
        full_block(m,b,pair[i],Last,NULL);
    }
    for (int step=0;step<=steps;step++) @autoreleasepool {
        StepTime t[2]={0};
        int first=(round+step)&1;
        if (step) {
            for (int j=0;j<2;j++) {
                int i=first^j;
                t[i]=update_ffn(m,b,pair[i],&samples[step-1],windows,step,sums);
            }
            require_ok(t[0].calls-t[1].calls==windows && t[0].nll==t[1].nll &&
                       t[0].passes==t[1].passes,"Training mismatch");
        }
        check_state(pair[0],pair[1]);
        Score base={0};
        for (int j=0;j<2;j++) {
            int i=first^j;
            Run *r=pair[i];
            double eval;
            Score valid=validation(m,b,r,samples,snapshot,j==1,&eval);
            if (!j) base=valid;
            else require_ok(valid.nll==base.nll && valid.correct==base.correct,"Evaluation mismatch");
            printf("%d,%d,%d,%d,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.10f,%.10f,%.10f,%d,1,1\n",
                   round,windows,step,j,r->mode,step*windows*SEQ,t[i].passes,t[i].calls,t[i].reloads,
                   t[i].replays,t[i].reload,t[i].replay,t[i].adam,t[i].ms,r->train_ms,eval,
                   t[i].nll,valid.nll,exp(valid.nll),valid.correct);
        }
        require_ok(g_compile_count==4,"Unexpected recompilation");
        fflush(stdout);
    }
    fprintf(stderr,"evaluation round=%d windows=%d\n",round,windows);
    questions(m,b,pair,tok,samples);
    fprintf(stderr,"complete round=%d windows=%d base_ms=%.6f reuse_ms=%.6f\n",
            round,windows,pair[0]->train_ms,pair[1]->train_ms);
    free(sums);
    free(snapshot);
    free_run(pair[0]); free_run(pair[1]);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        double begin=ms();
        require_ok(argc==5,"Use --check or --compare, followed by model, corpus and tokenizer");
        bool checking=!strcmp(argv[1],"--check");
        require_ok(checking || !strcmp(argv[1],"--compare"),"Unknown mode");
        StoryModel *m=story_model(argv[2]);
        Window samples[Windows];
        load_windows(samples,argv[3]);
        NFTokenizer tok={0};
        require_ok(nf_tokenizer_load(&tok,argv[4],VOCAB),"Cannot load tokenizer");
        Workspace *b=checked_zero(sizeof(*b));
        rope_init(b);
        ane_init();
        Chain c=band_config("dyband16");
        double build=ms();
        init_chain(&c);
        fprintf(stderr,"dim=%d hidden=%d layers=%d heads=%d seq=%d vocab=%d ffn_params=%d compile_ms=%.6f\n",
                DIM,HIDDEN,NLAYERS,HEADS,SEQ,VOCAB,NLAYERS*(W1_SZ+W2_SZ+W3_SZ),ms()-build);
        Run *runs[]={start_variant(m,c,0),start_variant(m,c,1)};
        real_checks(m,b,runs,samples);
        if (checking) stress(runs);
        free_run(runs[0]); free_run(runs[1]);
        if (!checking) {
            puts("round,windows,step,position,mode,tokens,passes,calls,reloads,replays,reload_ms,replay_ms,adam_ms,step_ms,train_ms,eval_ms,train_nll,nll,ppl,correct,state_equal,logits_equal");
            for (int round=1;round<=4;round++) {
                trial_series(m,b,c,samples,&tok,1,round);
                trial_series(m,b,c,samples,&tok,10,round);
            }
        }
        release_chain(c);
        nf_tokenizer_free(&tok);
        free(b); free(m);
        require_ok(g_compile_count==4,"Wrong compile count");
        fprintf(stderr,"compiles=%d program_ms=%.6f result=PASS\n",g_compile_count,ms()-begin);
        return 0;
    }
}
