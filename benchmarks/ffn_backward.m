// Isolated backward pass of the SwiGLU FFN, before RMSNorm and residual.
// See cli/main.m:102-106,821-826. All inputs are generated, never loaded.
#include "ffn_bench.h"
#include "ffn_backward_mil.h"

extern NSString *static_ffn_backward_program(int dim, int hidden, int seq);
extern NSDictionary *static_backward_blobs(const float *, const float *, const float *);

typedef enum { Static, Split, Fused, Methods } FFNMethod;
static const char *names[] = {"static","split","fused"};
typedef struct { float dy[Tokens], h1[Wide], h3[Wide]; } Input;
typedef struct { float dx[Tokens], dh1[Wide], dh3[Wide]; } Grad;
typedef struct { float dg[Wide], sig[Wide]; } Scratch;
typedef enum { RoundTripH, CopyH16, SharedH16 } HLayout;
typedef struct {
    Kern *first, *second;
    HLayout h_layout;
    IOSurfaceRef dy_input;  // Optional input 2, owned by dW2.
} Plan;
typedef struct {
    double total, setup, stage, run, eval, release, gate, transpose;
    double dh_read, dh_write, dx_stage;
    size_t dx_staged_bytes;
    size_t dh_converted, dh_copy_bytes;
    double h_stage, back_input, back_eval;
    size_t h_converted, h_copy_bytes, gate_copy_bytes;
    double dw2_input;
    size_t dy_converted, dy_copy_bytes, dy_fused_elements;
    int compiles, calls, transposes;
} Time;
enum { GradSize = Tokens+2*Wide, Cases = 2*Steps };
static bool control, reuse;

// CPU FP32 reference. The three GEMMs take weights in their original layout.
static void backward_fp32(const Weights *w, const float *dy, const float *h1, const float *h3,
                          Grad *g, float *dg) {
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, HIDDEN, SEQ, DIM,
                1, w->w2, HIDDEN, dy, SEQ, 0, dg, SEQ);
    for (int j = 0; j < Wide; ++j) {
        float x = h1[j], sig = 1.0f/(1.0f + expf(-x));
        g->dh1[j] = dg[j] * h3[j] * (sig + x*sig*(1-sig));
        g->dh3[j] = dg[j] * x * sig;
    }
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, DIM, SEQ, HIDDEN,
                1, w->w1, DIM, g->dh1, SEQ, 0, g->dx, SEQ);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, DIM, SEQ, HIDDEN,
                1, w->w3, DIM, g->dh3, SEQ, 1, g->dx, SEQ);
}

// Independently differentiate dot(dy, W2 * (SiLU(h1) * h3)) at selected
// coordinates. Varying normalized x_j changes both h projections.
static double spot_check(const Weights *w, const Input *in, const Grad *g) {
    double worst = 0;
    for (int i = 0; i < 8; ++i) {
        int t = (37*i+3)%SEQ, d = (127*i+9)%DIM, h = (283*i+13)%HIDDEN;
        double fd[3] = {0}, eps = 1e-4;
        for (int r = 0; r < HIDDEN; ++r) {
            double v = 0;
            for (int j = 0; j < DIM; ++j)
                v += (double)in->dy[j*SEQ+t] * w->w2[j*HIDDEN+r];
            for (int sign = -1; sign <= 1; sign += 2) {
                double a = in->h1[r*SEQ+t], b = in->h3[r*SEQ+t], e = sign*eps;
                double u = a + e*w->w1[r*DIM+d], z = b + e*w->w3[r*DIM+d];
                fd[0] += sign*v*u*z/(1+exp(-u));
                if (r == h) {
                    fd[1] += sign*v*(a+e)*b/(1+exp(-a-e));
                    fd[2] += sign*v*a*(b+e)/(1+exp(-a));
                }
            }
        }
        double val[] = {g->dx[d*SEQ+t],g->dh1[h*SEQ+t],g->dh3[h*SEQ+t]};
        for (int k = 0; k < 3; ++k)
            worst = fmax(worst, fabs(fd[k]/(2*eps) - val[k]));
    }
    return worst;
}

static double prepare(const Data *data, uint32_t seed, Input *in, Grad *ref, Output *tap,
                      Scratch *scratch, float amplitude, bool varied) {
    uint32_t state = seed ^ 0xcafe1234u;
    double worst = 0;
    for (int i = 0; i < Cases; ++i) {
        const Weights *w = &data->weights[i/Steps];
        reference(w, data->rms, data->x[i%Steps], tap);
        memcpy(in[i].h1, tap->h1, sizeof(in[i].h1));
        memcpy(in[i].h3, tap->h3, sizeof(in[i].h3));
        if (i < Steps) {
            float gain = varied ? powf(10.0f,-6.0f*i/(Steps-1)) : amplitude;
            fill(in[i].dy, Tokens, gain, &state);
        }
        else memcpy(in[i].dy, in[i-Steps].dy, sizeof(in[i].dy));
        backward_fp32(w, in[i].dy, in[i].h1, in[i].h3, &ref[i], scratch->dg);
        if (i%Steps == 0) worst = fmax(worst, spot_check(w, &in[i], &ref[i]));
    }
    return worst;
}

static Kern *compile(NSString *mil, NSDictionary *weights, int input, int output) {
    require_ok(mil != nil, "Missing MIL graph");
    Kern *k = compile_kern_mil_w(mil, weights, 2*input, 2*output);
    require_ok(k && k->model && k->request && k->ioIn && k->ioOut, "Backward ANE compilation failed");
    return k;
}

static void setup(Plan *p, FFNMethod m, const Weights *w) {
    @autoreleasepool {
        if (m == Static) {
            NSString *mil = static_ffn_backward_program(DIM,HIDDEN,SEQ);
            p->first = compile(control ? mil : replace_sigmoid(mil),
                               static_backward_blobs(w->w1,w->w2,w->w3), GradSize, GradSize);
        } else if (m == Split) {
            p->first = compile(gen_ffn_bwd_w2t_dynamic(), @{}, DIM*(SEQ+HIDDEN), Wide);
            p->second = compile(gen_ffn_bwd_w13t_dynamic(), @{}, HIDDEN*(2*SEQ+2*DIM), Tokens);
        } else {
            p->first = compile(fused_backward_mil(0,false), @{}, HIDDEN*Stride, GradSize);
        }
    }
}

static _Float16 *lock_input(Kern *k) {
    require_ok(IOSurfaceLock(k->ioIn, 0, NULL) == 0, "Input lock failed");
    return IOSurfaceGetBaseAddress(k->ioIn);
}

static void unlock_input(Kern *k) {
    require_ok(IOSurfaceUnlock(k->ioIn, 0, NULL) == 0, "Input unlock failed");
}

static void stage(Plan p, FFNMethod m, const Weights *w) {
    if (m == Split) {
        // Control reproduces the transposed buffers passed by training_dynamic/train.m.
        // The MIL graph already computes dy^T @ W2 and dh^T @ W1/W3.
        Weights *tr = NULL;
        if (control) {
            tr = malloc(sizeof(*tr));
            require_ok(tr != NULL, "Transpose allocation failed");
            vDSP_mtrans(w->w1,1,tr->w1,1,DIM,HIDDEN);
            vDSP_mtrans(w->w2,1,tr->w2,1,HIDDEN,DIM);
            vDSP_mtrans(w->w3,1,tr->w3,1,DIM,HIDDEN);
            w = tr;
        }
        stage_ffn_bwd_w2t_weights(p.first->ioIn, w->w2);
        stage_ffn_bwd_w13t_weights(p.second->ioIn, w->w1, w->w3);
        free(tr);
    } else if (m == Fused) {
        _Float16 *dst = lock_input(p.first);
        int prefix=(p.h_layout==SharedH16 ? 0 : 2*SEQ)+(p.dy_input ? 0 : Chunk);
        for (int r = 0; r < HIDDEN; ++r) {
            _Float16 *row = dst + r*(3*DIM+prefix) + prefix;
            cvt_f32_f16(row, w->w1+r*DIM, DIM);
            cvt_f32_f16(row+DIM, w->w2+r*DIM, DIM);
            cvt_f32_f16(row+2*DIM, w->w3+r*DIM, DIM);
        }
        unlock_input(p.first);
    }
}

static void dispatch_ane(Kern *k, Time *time) {
    double t = ms();
    evaluate(k);
    time->eval += ms()-t;
    ++time->calls;
}

static void split_backward(Plan p, const Input *in, Grad *g, Scratch *s, Time *time) {
    write_ffn_bwd_w2t_acts(p.first->ioIn, in->dy);
    dispatch_ane(p.first, time);
    io_read_dyn(p.first->ioOut, s->dg, HIDDEN, SEQ);
    // Same host SiLU derivative as the dynamic prototype.
    int n = Wide;
    float one = 1;
    vDSP_vneg(in->h1,1,s->sig,1,Wide);
    vvexpf(s->sig,s->sig,&n);
    vDSP_vsadd(s->sig,1,&one,s->sig,1,Wide);
    vvrecf(s->sig,s->sig,&n);
    for (int i = 0; i < Wide; ++i) {
        float sig = s->sig[i], x = in->h1[i];
        g->dh3[i] = s->dg[i]*(x*sig);
        g->dh1[i] = (s->dg[i]*in->h3[i])*(sig*(1+x*(1-sig)));
    }
    write_ffn_bwd_w13t_acts(p.second->ioIn, g->dh1, g->dh3);
    dispatch_ane(p.second, time);
    io_read_dyn(p.second->ioOut, g->dx, DIM, SEQ);
}

static void dispatch_backward(Plan p, Time *time) {
    double before=time->eval;
    dispatch_ane(p.first,time);
    time->back_eval+=time->eval-before;
}

static void run_backward_graph(Plan p, FFNMethod m, const Input *in, Time *time) {
    require_ok(!p.dy_input,"Shared dy must be prepared before dispatch");
    double start_input=ms();
    _Float16 *dst = lock_input(p.first);
    if (m == Static) {
        cvt_f32_f16(dst, in->dy, Tokens);
        cvt_f32_f16(dst+Tokens, in->h1, Wide);
        cvt_f32_f16(dst+Tokens+Wide, in->h3, Wide);
    } else if (p.h_layout==RoundTripH) {
        for (int r = 0; r < HIDDEN; ++r) {
            _Float16 *row = dst + r*Stride;
            cvt_f32_f16(row, in->h1+r*SEQ, SEQ);
            cvt_f32_f16(row+SEQ, in->h3+r*SEQ, SEQ);
            cvt_f32_f16(row+2*SEQ, in->dy+r*Chunk, Chunk);
        }
        time->h_converted+=2*Wide;
    } else {
        // The activation rows are either staged once or a separate ANE input.
        int offset=p.h_layout==SharedH16 ? 0 : 2*SEQ;
        for (int r=0; r<HIDDEN; ++r)
            cvt_f32_f16(dst+r*(GradStride+offset)+offset,in->dy+r*Chunk,Chunk);
    }
    unlock_input(p.first);
    time->back_input+=ms()-start_input;
    time->dy_converted+=Tokens;
    dispatch_backward(p,time);
}

static void backward(Plan p, FFNMethod m, const Input *in, Grad *g, Scratch *s, Time *time,
                     bool read_dh) {
    if (m == Split) return split_backward(p,in,g,s,time);
    run_backward_graph(p,m,in,time);
    double start_dx=ms();
    IOSurfaceRef out = p.first->ioOut;
    require_ok(IOSurfaceLock(out,kIOSurfaceLockReadOnly,NULL) == 0, "Output lock failed");
    const _Float16 *src = IOSurfaceGetBaseAddress(out);
    cvt_f16_f32(g->dx,src,Tokens);
    if (read_dh) {
        double start=ms();
        cvt_f16_f32(g->dh1,src+Tokens,Wide);
        cvt_f16_f32(g->dh3,src+Tokens+Wide,Wide);
        time->dh_read+=ms()-start;
        time->dh_converted+=2*Wide;
    }
    require_ok(IOSurfaceUnlock(out,kIOSurfaceLockReadOnly,NULL) == 0, "Output unlock failed");
    if (!read_dh) {
        time->dx_stage+=ms()-start_dx;
        time->dx_staged_bytes+=sizeof(g->dx);
    }
}

static Time measure(Plan *p, FFNMethod m, const Weights *w, const Input *in,
                    Grad *out, Scratch *scratch, bool release) {
    Time t = {0};
    int before = g_compile_count;
    double begin = ms();
    if (!p->first) setup(p,m,w);
    double loaded = ms();
    stage(*p,m,w);
    double ready = ms();
    for (int i = 0; i < Steps; ++i) {
        @autoreleasepool { backward(*p,m,&in[i],&out[i],scratch,&t,true); }
    }
    double done = ms();
    if (release) {
        free_kern(p->first);
        free_kern(p->second);
        *p = (Plan){0};
    }
    double end = ms();
    t.setup = loaded-begin;
    t.stage = ready-loaded;
    t.run = done-ready;
    t.release = end-done;
    t.total = end-begin;
    t.compiles = g_compile_count-before;
    return t;
}

static const float *values(const Grad *g, int index) {
    return index == 0 ? g->dx : index == 1 ? g->dh1 : g->dh3;
}

static bool validate(FFNMethod m, const Grad *out, const Grad *ref) {
    const char *fields[] = {"dx_ffn","dh1","dh3"};
    bool ok = true;
    for (int k = 0; k < 3; ++k) {
        int n = k == 0 ? Tokens : Wide;
        double worst[2] = {0}, peak = 0, worstDelta = 0, firstB = 0, minChange = INFINITY;
        for (int i = 0; i < Steps; ++i) {
            const float *a = values(out+i,k), *b = values(out+i+Steps,k);
            const float *ra = values(ref+i,k), *rb = values(ref+i+Steps,k);
            double ea = 0, eb = 0, na = 0, nb = 0, change = 0, nd = 0, ed = 0;
            for (int j = 0; j < n; ++j) {
                double x = ra[j], y = rb[j], u = a[j]-x, v = b[j]-y;
                double delta = (double)b[j]-a[j];
                ea += u*u; eb += v*v; na += x*x; nb += y*y;
                ed += (v-u)*(v-u); nd += (y-x)*(y-x); change += delta*delta;
                peak = fmax(peak,fmax(fabs(u),fabs(v)));
            }
            require_ok(isfinite(ea+eb+na+nb+ed+nd+change) && na>0 && nb>0 && nd>0, "Nonfinite or empty gradient");
            worst[0] = fmax(worst[0],sqrt(ea/na));
            worst[1] = fmax(worst[1],sqrt(eb/nb));
            if (i == 0) firstB = sqrt(eb/nb);
            worstDelta = fmax(worstDelta,sqrt(ed/nd));
            minChange = fmin(minChange,sqrt(change/n));
        }
        bool pass = worst[0]<=limit && worst[1]<=limit && worstDelta<=limit && minChange>0;
        printf("gradient %s %s A_l2=%.9g B_l2=%.9g first_B_l2=%.9g max_abs=%.9g delta_l2=%.9g min_change_rms=%.9g %s\n",
               names[m],fields[k],worst[0],worst[1],firstB,peak,worstDelta,minChange,pass?"PASS":"FAIL");
        ok &= pass;
    }
    return ok;
}

#include "ffn_chain.h"
#include "ffn_dw13.h"
#include "ffn_stability.h"
#include "ffn_stability_time.h"
#include "ffn_stories.h"

static float positive_factor(const char *arg) {
    char *end;
    float v = strtof(arg,&end);
    require_ok(*end=='\0' && v>=1 && isfinite(v), "Expected a finite factor >= 1");
    return v;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const double start = ms();
        reuse = argc == 2 && !strcmp(argv[1],"--reuse");
        control = argc == 2 && !strcmp(argv[1],"--control");
        bool story_days = argc==5 && !strcmp(argv[1],"--train-stories-days");
        bool stories = story_days || (argc==5 && !strcmp(argv[1],"--train-stories"));
        bool chain = argc>=2 && argc<=4 && !strcmp(argv[1],"--chain");
        bool stability = argc==3 && !strcmp(argv[1],"--stability");
        bool timed = argc==2 && !strcmp(argv[1],"--time-stability");
        bool dw13 = argc==2 && !strcmp(argv[1],"--time-dw13");
        bool dw2 = argc==2 && !strcmp(argv[1],"--time-dw2");
        bool dh = argc==2 && !strcmp(argv[1],"--time-dh");
        bool h = argc==2 && !strcmp(argv[1],"--time-h");
        bool gate = argc==2 && !strcmp(argv[1],"--time-gate");
        bool split_gate = argc==2 && !strcmp(argv[1],"--time-gate-split");
        bool packed_gate = argc==2 && !strcmp(argv[1],"--time-gate-packed");
        bool time_sum = argc==2 && !strcmp(argv[1],"--time-sum");
        bool time_dx = argc==2 && !strcmp(argv[1],"--time-dx");
        bool time_dy = argc==2 && !strcmp(argv[1],"--time-dy");
        bool time_shared_dy = argc==2 && !strcmp(argv[1],"--time-dy-shared");
        bool time_dy_scale = argc==2 && !strcmp(argv[1],"--time-dy-scale");
        bool time_dy_peak = argc==2 && !strcmp(argv[1],"--time-dy-peak");
        bool time_days = argc==2 && !strcmp(argv[1],"--time-days");
        bool time_dy_band = argc==2 && !strcmp(argv[1],"--time-dy-band");
        bool time_dy_read = argc==2 && !strcmp(argv[1],"--time-dy-read");
        require_ok(argc==1 || reuse || control || chain || stability || timed || dw13 || dw2 || dh || h ||
                   gate || split_gate || packed_gate || time_sum || time_dx || time_dy || time_shared_dy ||
                   time_dy_scale || time_dy_peak || time_dy_read || time_dy_band || time_days || stories,
                   "Usage: ffn_backward [--reuse|--control|--chain [dy_divisor|varied [loss_scale|auto]]"
                   "|--stability peak|boost|two|bands|direct|direct2|gate16|copy16|shared16|hcopy16|hshared16|gshared16|gsplit16|gpacked16|sum16|first16|dx16|dxfirst16|dycopy16|dydual16|dyshared16|dyscale16|dypeak16|dyread16|dyband16"
                   "|--time-stability|--time-dw13|--time-dw2|--time-dh|--time-h|--time-gate|--time-gate-split|--time-gate-packed|--time-sum|--time-dx|--time-dy|--time-dy-shared|--time-dy-scale|--time-dy-peak|--time-dy-read|--time-dy-band|--time-days|--train-stories model corpus tokenizer|--train-stories-days model corpus tokenizer]");
        ane_init();
        require_ok(g_D && g_I && g_AR && g_AIO, "Private ANE runtime unavailable");
        if (stories) return run_stories(start,argv[2],argv[3],argv[4],story_days);
        if (stability) return run_stability(argv[2]);
        if (time_sum) return time_stability(start,SumStudy);
        if (time_dx) return time_stability(start,DXStudy);
        if (time_dy) return time_stability(start,DYStudy);
        if (time_shared_dy) return time_stability(start,SharedDYStudy);
        if (time_dy_scale) return time_stability(start,DYScaleStudy);
        if (time_dy_peak) return time_stability(start,DYPeakStudy);
        if (time_days) return time_stability(start,DayStudy);
        if (time_dy_band) return time_stability(start,DYBandStudy);
        if (time_dy_read) return time_stability(start,DYReadStudy);
        if (split_gate) return time_stability(start,SplitGateStudy);
        if (packed_gate) return time_stability(start,PackedGateStudy);
        if (timed || dw13 || dw2 || dh || h || gate)
            return time_stability(start,gate ? GateStudy : h ? HStudy : dh ? DHStudy : dw2 ? DW2Study :
                                  dw13 ? DW13Study : CapStudy);
        bool varied = argc>=3 && !strcmp(argv[2],"varied");
        bool adaptive = argc>=4 && !strcmp(argv[3],"auto");
        float divisor = argc>=3 && !varied ? positive_factor(argv[2]) : 1;
        float scale = argc>=4 && !adaptive ? positive_factor(argv[3]) : 1;
        Data *data = malloc(sizeof(Data));
        Output *tap = malloc(sizeof(Output));
        Input *in = malloc(Cases*sizeof(Input));
        Grad *ref = malloc(Cases*sizeof(Grad)), *out = malloc(Cases*sizeof(Grad));
        Scratch *scratch = malloc(sizeof(Scratch));
        require_ok(data && tap && in && ref && out && scratch, "Allocation failed");
        int pairs = control ? 1 : Pairs, methods = control ? 2 : Methods;
        Chain c = {0};
        ChainBuffers *buf = NULL;
        if (chain) {
            methods = 0;
            buf = malloc(sizeof(*buf));
            require_ok(buf != NULL, "Chain allocation failed");
            init_chain(&c);
        }
        printf("%s D=%d H=%d S=%d steps=%d pairs=%d reuse=%d control=%d limit=%.4f\n",
               chain?"chain":"backward",DIM,HIDDEN,SEQ,Steps,pairs,reuse||chain,control,limit);
        if (chain) printf("dy_divisor=%s loss_scale=%s\n",argc>=3?argv[2]:"1",argc>=4?argv[3]:"1");
        Plan plans[Methods] = {0};
        Time sum[Methods] = {0};
        bool ok = true;
        for (int pair = 0; pair < pairs; ++pair) {
            uint32_t seed = 42 + pair;
            generate(data,seed);
            double fd = prepare(data,seed,in,ref,tap,scratch,1/divisor,varied);
            printf("pair=%d seed=%u fd_max_abs=%.9g\n",pair+1,seed,fd);
            require_ok(fd*divisor < 5e-5, "FP32 finite-difference check failed");
            if (chain) {
                ok &= chain_pair(c,data,in,out,ref,tap,scratch,buf,scale,adaptive);
                continue;
            }
            for (int pos = 0; pos < methods; ++pos) {
                FFNMethod m = (pair+pos)%methods;
                memset(out,0xff,Cases*sizeof(Grad));
                for (int set = 0; set < 2; ++set) {
                    bool release = m==Static || (set==1 && (!reuse || pair==pairs-1));
                    Time t = measure(&plans[m],m,&data->weights[set],in+set*Steps,
                                     out+set*Steps,scratch,release);
                    int expected = m==Static ? 1 : (set || (reuse && pair) ? 0 : (m==Split ? 2 : 1));
                    require_ok(t.compiles==expected, "Unexpected compile count");
                    printf("time %s %c compiles=%d setup_ms=%.4f stage_ms=%.4f run_ms=%.4f eval_ms=%.4f release_ms=%.4f total_ms=%.4f\n",
                           names[m],'A'+set,t.compiles,t.setup,t.stage,t.run,t.eval,t.release,t.total);
                    sum[m].compiles += t.compiles;
                    sum[m].total += t.total;
                    sum[m].run += t.run;
                    sum[m].setup += t.setup;
                    sum[m].stage += t.stage;
                    sum[m].eval += t.eval;
                    sum[m].release += t.release;
                }
                ok &= validate(m,out,ref);
                fflush(stdout);
            }
        }
        for (int j = 0; j < methods; ++j) {
            Time t = sum[j];
            printf("summary %s compiles=%d setup_ms=%.4f stage_ms=%.4f run_ms=%.4f eval_ms=%.4f release_ms=%.4f total_ms=%.4f speedup=%.5fx\n",
                   names[j],t.compiles,t.setup,t.stage,t.run,t.eval,t.release,t.total,sum[Static].total/t.total);
        }
        if (chain) {
            printf("chain_compiles=%d\n",g_compile_count);
            release_chain(c);
            free(buf);
        }
        free(data); free(tap); free(in); free(ref); free(out); free(scratch);
        printf("result=%s program_ms=%.3f\n",ok?"PASS":"FAIL",ms()-start);
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }
}
