// The static CLI uses runtime-sized types, incompatible with training_dynamic.
// Only the checked-in FFN statements run here. Everything else belongs to the test.
#include <stories_io.h>
#include <stories_mil.h>
#include <stories_cpu_ops.h>

static dispatch_queue_t dw_q;
static dispatch_group_t dw_grp;
static LayerKernels kern[12];
static LayerActs acts[12];
static LayerGrads grads[12];
static LayerWeights lw[12];
static float *dffn;

static void ensure_cli(bool ok) {
    if (!ok) { fprintf(stderr,"Static CLI FFN request failed\n"); exit(1); }
}

void source_init(void) {
    model_config_defaults();
    ane_init();
    ensure_cli(DIM==768 && HIDDEN==2048 && SEQ==256 && NLAYERS==12);
    dw_q=dispatch_queue_create("nf.dw_cblas",DISPATCH_QUEUE_SERIAL);
    dw_grp=dispatch_group_create();
    dffn=malloc(SEQ*DIM*sizeof(float));
    for (int l=0;l<NLAYERS;l++) {
        LayerActs *a=&acts[l];
        a->ffn_out=malloc(DIM*SEQ*4);
        a->x2norm=malloc(DIM*SEQ*4);
        a->h1=malloc(HIDDEN*SEQ*4);
        a->h3=malloc(HIDDEN*SEQ*4);
        a->silu_out=malloc(HIDDEN*SEQ*4);
        grads[l].rms_ffn=calloc(DIM,4);
        ensure_cli(dffn && a->ffn_out && a->x2norm && a->h1 && a->h3 && a->silu_out && grads[l].rms_ffn);
    }
}

void source_compile(int l, float *rms, float *w1, float *w2, float *w3) {
    LayerKernels *lk=&kern[l];
    LayerWeights *w=&lw[l];
    *w=(LayerWeights){.W1=w1,.W2=w2,.W3=w3,.rms_ffn=rms};
    @autoreleasepool {
#define SOURCE_COMPILE
#include "build/github_ffn.inc"
#undef SOURCE_COMPILE
    }
    ensure_cli(lk->fwdFFN && lk->ffnBwd && lk->fwdFFN->request && lk->ffnBwd->request);
}

// Same evaluation selector and QoS as in stories_io.h, with status checking.
static void checked_cli_eval(Kern *k) {
    NSError *error=nil;
    BOOL ok=((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        (__bridge id)k->model,@selector(evaluateWithQoS:options:request:error:),
        21,@{},(__bridge id)k->request,&error);
    if (!ok) NSLog(@"FFN: %@",error);
    ensure_cli(ok);
}

#define ane_eval checked_cli_eval
void source_forward(int L, float *x, float *x_cur) {
    LayerActs *ac=&acts[L];
    ac->x2=x;
#define SOURCE_FORWARD
#include "build/github_ffn.inc"
#undef SOURCE_FORWARD
}

void source_backward(int L, float *dy, float *dx2, float *dx_ffn, float *dh1, float *dh3,
                     float *w1, float *w2, float *w3) {
    const int lora_rank=0;
    const bool ane_extras=false;
    Kern *rmsFFNBwd[12]={0};
    grads[L].W1=w1;
    grads[L].W2=w2;
    grads[L].W3=w3;
    memset(grads[L].rms_ffn,0,DIM*4);
#define SOURCE_BACKWARD
#include "build/github_ffn.inc"
#undef SOURCE_BACKWARD
}
#undef ane_eval

void source_wait(void) { dispatch_group_wait(dw_grp,DISPATCH_TIME_FOREVER); }
int source_count(void) { return g_compile_count; }
void source_release(void) {
    source_wait();
    for (int l=0;l<NLAYERS;l++) {
        free_kern(kern[l].fwdFFN);
        free_kern(kern[l].ffnBwd);
        kern[l]=(LayerKernels){0};
    }
}
void source_close(void) {
    free(dffn);
    for (int l=0;l<NLAYERS;l++) {
        LayerActs *a=&acts[l];
        free(a->ffn_out); free(a->x2norm); free(a->h1); free(a->h3); free(a->silu_out);
        free(grads[l].rms_ffn);
    }
    dw_grp=nil;
    dw_q=nil;
}
