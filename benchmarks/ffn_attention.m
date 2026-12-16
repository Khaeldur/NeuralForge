// Frozen projections, trainable FFNs. All attention intermediates stay on ANE
// surfaces. Only RMSNorm, residual and loss scaling use CPU boundary buffers.
#define NF_ATTENTION
#include "ffn_standard.m"
#include "ffn_prefix.h"

enum { TapChannels=4*DIM+SCORE_CH };
static Kern *forward_att, *back_att, *verify_att;
static IOSurfaceRef taps[NLAYERS], projections[NLAYERS];
static void *bound[3][NLAYERS];
static bool pending[NLAYERS];
static double cost[4];
static int calls[2];
static float *scaled;
static float undo;
static int first_ane;

void nf_first_ane(int layer) {
    require_ok(layer>=0 && layer<NLAYERS,"Invalid layer");
    first_ane=layer;
}

static int native_row(int i) {
    int k=i%HD;
    return i-k+2*(k%(HD/2))+k/(HD/2);
}

static void stage_attention(int layer) {
    IOSurfaceRef s=make_surface((Tokens+4*DIM*DIM)*2);
    require_ok(s && !IOSurfaceLock(s,0,NULL),"Weight surface");
    _Float16 *p=(_Float16 *)IOSurfaceGetBaseAddress(s)+Tokens;
    float *src[]={model->q[layer],model->k[layer],model->v[layer],model->o[layer]};
    for (int j=0;j<4;j++) for (int i=0;i<DIM;i++)
        cvt_f32_f16(p+(j*DIM+i)*DIM,src[j]+(j<2?native_row(i):i)*DIM,DIM);
    IOSurfaceUnlock(s,0,NULL);
    projections[layer]=s;
    taps[layer]=make_surface(2*TapChannels*SEQ);
    require_ok(taps[layer]!=NULL,"Activation surface");
    for (int rev=0;rev<2+(verify_att!=NULL);rev++) {
        Kern *k=rev==2?verify_att:(rev?back_att:forward_att);
        NSMutableArray *ins=[@[ane_surface_arg(s)] mutableCopy];
        if (rev) [ins addObject:ane_surface_arg(taps[layer])];
        id out=ane_surface_arg(rev?k->ioOut:taps[layer]);
        id req=((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(g_AR,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            ins,rev?@[@0,@1]:@[@0],@[out],@[@0],nil,nil,@0);
        require_ok(req!=nil,"Cannot bind attention request");
        bound[rev][layer]=(void *)CFBridgingRetain(req);
    }
}

double nf_attention_init(const char *folder, int compact, int checking) {
    @autoreleasepool {
        double t=ms();
        scaled=checked_zero(Tokens*sizeof(float));
        NSMutableDictionary *blobs=[@{
            @"@model_path/weights/cosine.bin":@{@"offset":@0,@"data":build_blob(&work->cos[0][0],HD/2,SEQ)},
            @"@model_path/weights/sine.bin":@{@"offset":@0,@"data":build_blob(&work->sin[0][0],HD/2,SEQ)}
        } mutableCopy];
        expected_programs=6+(compact && checking);
        for (int rev=0;rev<expected_programs-4;rev++) {
            bool small=rev==2 || (rev==1 && compact && !checking);
            NSString *file=small?@"attention_compact.mil":(rev?@"attention_backward.mil":@"attention_forward.mil");
            NSString *path=[[NSString stringWithUTF8String:folder] stringByAppendingPathComponent:file];
            NSString *body=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
            require_ok(body && [body hasPrefix:@"    func main<ios18>"],"Missing MIL body");
            if (!rev) {
                // Leave headroom for negative scores when adding the causal mask.
                float mask[SEQ*SEQ]={0};
                for (int i=0;i<SEQ;i++) for (int j=i+1;j<SEQ;j++) mask[i*SEQ+j]=-10000;
                blobs[@"@model_path/weights/mask.bin"]=@{@"offset":@0,@"data":build_blob(mask,SEQ,SEQ)};
            }
            else [blobs removeObjectForKey:@"@model_path/weights/mask.bin"];
            fprintf(stderr,"compiling %s\n",file.UTF8String);
            Kern *k=compile([MIL_HDR stringByAppendingString:body],blobs,Tokens+4*DIM*DIM,
                            small?Tokens:(rev?5*DIM:TapChannels)*SEQ);
            if (rev==2) verify_att=k;
            else if (rev) back_att=k;
            else forward_att=k;
        }
        double prepared=ms();
        for (int l=0;l<NLAYERS;l++) stage_attention(l);
        fprintf(stderr,"attention_compile_ms=%.6f stage_ms=%.6f compiles=%d\n",
                prepared-t,ms()-prepared,g_compile_count);
        return ms()-t;
    }
}

static void submit_attention(int l, bool rev) {
    Kern dispatch=*(rev?back_att:forward_att);
    dispatch.request=bound[rev][l];
    double t=ms();
    evaluate(&dispatch);
    cost[2+rev]+=ms()-t;
    calls[rev]++;
}

static void timed_attention(const StoryModel *m, Workspace *b, Run *r, int l, bool rev) {
    (void)r;
    double begin=ms();
    Attention *a=&b->a[l];
    if (backend!=4 || l<first_ane) {
        if (rev) attention_back(m,b,l);
        else attend(m,b,a,l,SEQ);
    } else if (!rev) {
        require_ok(!pending[l],"Unconsumed attention tape");
        rmsnorm(b->norm,a->x,m->att[l],DIM,SEQ);
        io_write_fp16(projections[l],b->norm,DIM,SEQ);
        submit_attention(l,false);
        io_read_fp16(taps[l],a->mid,0,DIM,SEQ);
        vDSP_vadd(a->x,1,a->mid,1,a->mid,1,Tokens);
        pending[l]=true;
    } else {
        require_ok(pending[l],"Invalid backward tape");
        float peak=gradient_peak(b->dx,NULL);
        float scale=peak==0?1:ldexpf(1,3-ilogbf(peak));
        require_ok(isfinite(scale) && scale>0,"Invalid attention loss scale");
        undo=1.f/scale;
        vDSP_vsmul(b->dx,1,&scale,scaled,1,Tokens);
        io_write_fp16(projections[l],scaled,DIM,SEQ);
        submit_attention(l,true);
        io_read_fp16(back_att->ioOut,b->tmp,0,DIM,SEQ);
        vDSP_vsmul(b->tmp,1,&undo,b->tmp,1,Tokens);
        norm_back(b->dy,b->tmp,a->x,m->att[l],b->dx);
        pending[l]=false;
    }
    cost[rev]+=ms()-begin;
}

void nf_cost(double *out) {
    for (int j=0;j<2;j++) {
        require_ok(calls[j]==(backend==4?NLAYERS-first_ane:0),"Unexpected attention calls");
        calls[j]=0;
    }
    memcpy(out,cost,sizeof(cost));
    memset(cost,0,sizeof(cost));
}

static int failures;
static void check_tensor(int l, const char *name, const float *got, const float *ref, int n) {
    double peak=0, rel=weight_error(got,ref,n,&peak);
    fprintf(stderr,"tensor layer=%d name=%s l2=%.10g abs=%.10g\n",l,name,rel,peak);
    failures+=!(rel<=limit);
}

int nf_diagnostics(int window) {
    @autoreleasepool {
        require_ok(backend==4 && window>=0 && window<TrainWindows,"Invalid diagnostic");
        Workspace *ref=checked_zero(sizeof(*ref)), *base=checked_zero(sizeof(*base));
        Run *control=start_variant(model,kernels,0);
        rope_init(base);
        rope_init(ref);
        failures=0;
        int chain_failures=0;
        fprintf(stderr,"diagnostic window=%d first_ane=%d\n",window,first_ane);
        backend=2;
        model_forward(model,base,control,batch[window].ids,SEQ,true);
        classify(model,base,batch[window].ids+1,true);
        memset(cost,0,sizeof(cost));
        backend=4;
        model_forward(model,work,run,batch[window].ids,SEQ,true);
        classify(model,work,batch[window].ids+1,true);
        for (int l=Last;l>=0;l--) {
            Attention *ra=&ref->a[l], *a=&work->a[l];
            memcpy(ra->x,a->x,sizeof(a->x));
            attend(model,ref,ra,l,SEQ);
            check_tensor(l,"mid",a->mid,ra->mid,Tokens);
            if (l>=first_ane) io_read_fp16(taps[l],a->prob,4*DIM,SCORE_CH,SEQ);
            check_tensor(l,"prob",a->prob,ra->prob,SCORE_CH*SEQ);
            for (int h=0;h<HEADS;h++) for (int t=0;t<SEQ;t++) {
                float sum=0;
                for (int j=0;j<SEQ;j++) {
                    float v=a->prob[(h*SEQ+t)*SEQ+j];
                    require_ok(isfinite(v) && v>=0 && (j<=t || v==0),"Invalid causal attention");
                    sum+=v;
                }
                require_ok(fabsf(sum-1)<0.005f,"Invalid softmax row");
            }
            full_block(model,base,control,l,NULL);
            attention_back(model,base,l);
            full_block(model,work,run,l,NULL);
            StabilityBuffers *s=run->s;
            const float *got[]={s->b.sum.w1,s->b.sum.w2,s->b.sum.w3};
            const float *orig[]={control->s->b.sum.w1,control->s->b.sum.w2,control->s->b.sum.w3};
            for (int j=0;j<3;j++) {
                double peak=0, rel=weight_error(got[j],orig[j],W1_SZ,&peak);
                chain_failures+=!(rel<=limit);
                fprintf(stderr,"chain layer=%d name=dw%d l2=%.10g abs=%.10g\n",l,j+1,rel,peak);
            }
            stability_reference(&run->w[l],model->ffn[l],s);
            check_tensor(l,"dx_ffn",s->out.dx,s->ref.dx,Tokens);
            check_tensor(l,"dh1",s->out.dh1,s->ref.dh1,Wide);
            check_tensor(l,"dh3",s->out.dh3,s->ref.dh3,Wide);
            check_tensor(l,"dw1",s->b.sum.w1,s->b.sum_ref.w1,W1_SZ);
            check_tensor(l,"dw2",s->b.sum.w2,s->b.sum_ref.w2,W2_SZ);
            check_tensor(l,"dw3",s->b.sum.w3,s->b.sum_ref.w3,W3_SZ);
            memcpy(ref->dx,work->dx,sizeof(ref->dx));
            attention_back(model,ref,l);
            timed_attention(model,work,run,l,true);
            if (verify_att && l>=first_ane) {
                Kern c=*verify_att;
                c.request=bound[2][l];
                evaluate(&c);
                io_read_fp16(c.ioOut,scaled,0,DIM,SEQ);
                io_read_fp16(back_att->ioOut,work->prev,0,DIM,SEQ);
                require_ok(!memcmp(work->prev,scaled,Tokens*sizeof(float)),"Compact ANE gradient changed");
                fprintf(stderr,"compact_equal layer=%d\n",l);
            }
            check_tensor(l,"dx_proj",work->tmp,ref->tmp,Tokens);
            check_tensor(l,"dx_att",work->dy,ref->dy,Tokens);
            const float *truth[]={ref->q,ref->k,ref->v,ref->mix};
            const char *labels[]={"dq","dk","dv","da"};
            for (int j=0;j<4;j++) {
                if (l>=first_ane) {
                    io_read_fp16(back_att->ioOut,scaled,(1+j)*DIM,DIM,SEQ);
                    for (int i=0;i<DIM;i++) {
                        int dst=j<2?native_row(i):i;
                        vDSP_vsmul(scaled+i*SEQ,1,&undo,work->prev+dst*SEQ,1,SEQ);
                    }
                } else {
                    const float *cpu[]={work->q,work->k,work->v,work->mix};
                    memcpy(work->prev,cpu[j],sizeof(work->prev));
                }
                check_tensor(l,labels[j],work->prev,truth[j],Tokens);
            }
            if (!l || l==Last) check_attention(model,ref,l);
        }
        double stats[4];
        nf_cost(stats);
        fprintf(stderr,"diagnostic failures=%d forward_ms=%.4f backward_ms=%.4f\n",failures,stats[0],stats[1]);
        free_run(control);
        free(base); free(ref);
        return failures+chain_failures;
    }
}

void nf_answers(const char *path) {
    @autoreleasepool {
        NFTokenizer tok={0};
        require_ok(nf_tokenizer_load(&tok,path,VOCAB),"Cannot load tokenizer");
        const char *label[]={"mlx_gpu","accelerate","dyband16","last16","attention16"};
        run->mode=backend==4 && first_ane ? "mixed" : label[backend];
        Run *single[]={run,NULL};
        questions(model,work,single,&tok,batch);
        nf_tokenizer_free(&tok);
    }
}

void nf_attention_end(void) {
    @autoreleasepool {
        for (int l=0;l<NLAYERS;l++) {
            require_ok(!pending[l],"Live tape on release");
            CFRelease(bound[0][l]); CFRelease(bound[1][l]);
            if (verify_att) CFRelease(bound[2][l]);
            CFRelease(taps[l]); CFRelease(projections[l]);
        }
        free_kern(forward_att); free_kern(back_att);
        if (verify_att) free_kern(verify_att);
        free(scaled);
        nf_done();
    }
}
