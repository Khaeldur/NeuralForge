// One Stories110M FFN forward pass with training taps. No model or training data.
// Run with make -C benchmarks run-ane-weights on a Mac with ANE access.
#include "ffn_bench.h"

static bool useTanh, reuse, fastTranspose;

typedef struct {
    double prep[2], compile[2], eval[2], run[2], release[2], total;
    int calls[2];
} Timing;

static NSDictionary *blobs(const Weights *w, const float *rms) {
    return @{
        @"@model_path/weights/rms2.bin": @{@"offset": @0, @"data": build_blob(rms,1,DIM)},
        @"@model_path/weights/w1.bin": @{@"offset": @0, @"data": build_blob(w->w1,HIDDEN,DIM)},
        @"@model_path/weights/w3.bin": @{@"offset": @0, @"data": build_blob(w->w3,HIDDEN,DIM)},
        @"@model_path/weights/w2.bin": @{@"offset": @0, @"data": build_blob(w->w2,DIM,HIDDEN)}
    };
}

// Mirror training_dynamic/train.m's transpose_weight and stage once per set.
static void stage(Kern *kernel, const Weights *w, float *t1, float *t3) {
    if (fastTranspose) {
        vDSP_mtrans(w->w1, 1, t1, 1, DIM, HIDDEN);
        vDSP_mtrans(w->w3, 1, t3, 1, DIM, HIDDEN);
    } else {
        for (int r = 0; r < HIDDEN; ++r) {
            for (int c = 0; c < DIM; ++c) {
                t1[c*HIDDEN+r] = w->w1[r*DIM+c];
                t3[c*HIDDEN+r] = w->w3[r*DIM+c];
            }
        }
    }
    stage_ffn_fused_weights(kernel->ioIn, t1, t3, w->w2);
}

static Timing measure(bool dynamic, const Data *data, Output *out, float *t1, float *t3,
                      Kern **cached, bool last) {
    Timing t = {0};
    Kern *k = dynamic ? *cached : NULL;
    const double begin = ms();
    for (int set = 0; set < 2; ++set) {
        const Weights *w = &data->weights[set];
        int before = g_compile_count;
        if (!k) {
            @autoreleasepool {
                double start = ms();
                NSString *program = dynamic ? gen_ffn_fused_dynamic() : static_ffn_program(DIM,HIDDEN,SEQ);
                NSDictionary *weights = dynamic ? @{} : blobs(w, data->rms);
                require_ok(program != nil, "Mismatched FFN shapes");
                if (useTanh) program = replace_sigmoid(program);
                t.prep[set] += ms() - start;
                int input = dynamic ? DIM*(2*SEQ+3*HIDDEN) : Tokens;
                int output = (dynamic ? Tokens : 2*Tokens) + 3*Wide;
                start = ms();
                k = compile_kern_mil_w(program, weights, input*2, output*2);
                t.compile[set] = ms() - start;
                require_ok(k && k->model && k->request && k->ioIn && k->ioOut,
                           dynamic ? "Dynamic FFN setup failed" : "Static FFN setup failed");
            }
        }
        if (dynamic) {
            double start = ms();
            stage(k, w, t1, t3);
            t.prep[set] += ms() - start;
        }
        double start = ms();
        for (int step = 0; step < Steps; ++step) {
            @autoreleasepool {
                const float *x = data->x[step];
                Output *y = &out[set*Steps+step];
                if (dynamic) {
                    rmsnorm(y->norm, x, data->rms, DIM, SEQ);
                    write_ffn_fused_acts(k->ioIn, y->norm, x);
                } else {
                    io_write_fp16(k->ioIn, x, DIM, SEQ);
                }
                double ready = ms();
                evaluate(k);
                t.eval[set] += ms() - ready;
                // Static returns FFN(x) and normalized input. Dynamic adds x on ANE.
                require_ok(IOSurfaceLock(k->ioOut, kIOSurfaceLockReadOnly, NULL) == 0, "Output lock failed");
                const _Float16 *p = IOSurfaceGetBaseAddress(k->ioOut);
                cvt_f16_f32(y->next, p, Tokens);
                cvt_f16_f32(y->h1, p+Tokens, Wide);
                cvt_f16_f32(y->h3, p+Tokens+Wide, Wide);
                cvt_f16_f32(y->gate, p+Tokens+2*Wide, Wide);
                if (!dynamic) cvt_f16_f32(y->norm, p+Tokens+3*Wide, Tokens);
                require_ok(IOSurfaceUnlock(k->ioOut, kIOSurfaceLockReadOnly, NULL) == 0, "Output unlock failed");
                if (!dynamic) vDSP_vadd(x, 1, y->next, 1, y->next, 1, Tokens);
            }
        }
        t.run[set] = ms() - start;
        if (!dynamic || (set == 1 && (!reuse || last))) {
            start = ms();
            free_kern(k);
            k = NULL;
            t.release[set] = ms() - start;
        }
        t.calls[set] = g_compile_count - before;
    }
    if (dynamic) *cached = k;
    t.total = ms() - begin;
    return t;
}

typedef struct { double rel, maxAbs; } Error;

// For residual-free FFN error subtract the same original x on both sides.
static void compare(Error *worst, const float *got, const float *ref, int n, const float *x) {
    double diff = 0, norm = 0, peak = 0;
    for (int i = 0; i < n; ++i) {
        double d = (double)got[i] - ref[i], v = (double)ref[i] - (x ? x[i] : 0);
        diff += d*d;
        norm += v*v;
        peak = fmax(peak, fabs(d));
    }
    require_ok(isfinite(diff) && isfinite(norm) && norm > 0, "Invalid tensor or reference");
    worst->rel = fmax(worst->rel, sqrt(diff/norm));
    worst->maxAbs = fmax(worst->maxAbs, peak);
}

static bool validate(const Data *data, const Output *out, const Output *ref, const char *name) {
    bool ok = true;
    for (int set = 0; set < 2; ++set) {
        Error next = {0}, ffn = {0}, h1 = {0}, h3 = {0}, gate = {0}, norm = {0};
        double gateLocal = 0;
        for (int i = 0; i < Steps; ++i) {
            const Output *y = &out[set*Steps+i], *r = &ref[set*Steps+i];
            compare(&next, y->next, r->next, Tokens, NULL);
            compare(&ffn, y->next, r->next, Tokens, data->x[i]);
            compare(&h1, y->h1, r->h1, Wide, NULL);
            compare(&h3, y->h3, r->h3, Wide, NULL);
            compare(&gate, y->gate, r->gate, Wide, NULL);
            compare(&norm, y->norm, r->norm, Tokens, NULL);
            // Recompute only the gate with the ANE's actual projected h1/h3.
            double diff = 0, sum = 0;
            for (int j = 0; j < Wide; ++j) {
                double g = y->h1[j]/(1.0f + expf(-y->h1[j])) * y->h3[j];
                double d = y->gate[j] - g;
                diff += d*d;
                sum += g*g;
            }
            gateLocal = fmax(gateLocal, sqrt(diff/sum));
        }
        printf("errors %s %c next_max_abs=%.8g next_l2=%.8g ffn_l2=%.8g h1_l2=%.8g h3_l2=%.8g gate_l2=%.8g norm_l2=%.8g local_gate_l2=%.8g\n",
               name, 'A'+set, next.maxAbs, next.rel, ffn.rel, h1.rel, h3.rel, gate.rel, norm.rel, gateLocal);
        ok &= next.rel <= limit && ffn.rel <= limit && h1.rel <= limit &&
              h3.rel <= limit && gate.rel <= limit && norm.rel <= limit;
    }
    // Same x at each position in A and B. Verify the change itself, including
    // the very first evaluation after the update, against the FP32 delta.
    double worst = 0, minChange = INFINITY;
    for (int i = 0; i < Steps; ++i) {
        double diff = 0, norm = 0, change = 0;
        for (int j = 0; j < Tokens; ++j) {
            double a = (double)out[i+Steps].next[j] - out[i].next[j];
            double b = (double)ref[i+Steps].next[j] - ref[i].next[j];
            diff += (a-b)*(a-b);
            change += a*a;
            norm += b*b;
        }
        require_ok(norm > 0 && isfinite(diff), "Invalid weight change");
        worst = fmax(worst, sqrt(diff/norm));
        minChange = fmin(minChange, sqrt(change/Tokens));
    }
    printf("swap %s min_output_change_rms=%.8g delta_l2=%.8g\n", name, minChange, worst);
    return ok && minChange > 0 && worst <= limit;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const double start = ms();
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--tanh")) useTanh = true;
            else if (!strcmp(argv[i], "--reuse")) reuse = true;
            else if (!strcmp(argv[i], "--vdsp")) fastTranspose = true;
            else require_ok(false, "Usage: ffn_weights [--tanh] [--reuse] [--vdsp]");
        }
        printf("tanh=%d reuse_across_pairs=%d vdsp=%d\n", useTanh, reuse, fastTranspose);
        ane_init();
        require_ok(g_D && g_I && g_AR && g_AIO, "Private ANE runtime unavailable");
        Data *data = malloc(sizeof(Data));
        float *t1 = malloc(W1_SZ*sizeof(float)), *t3 = malloc(W3_SZ*sizeof(float));
        size_t bytes = 2*Steps*sizeof(Output);
        Output *ref = malloc(bytes), *out = malloc(bytes);
        require_ok(data && ref && out && t1 && t3, "Allocation failed");
        printf("Stories110M D=%d H=%d S=%d pairs=%d steps_per_set=%d limit=%.4f\n",
               DIM, HIDDEN, SEQ, Pairs, Steps, limit);
        double totals[2] = {0}, runs[2] = {0};
        Kern *cached = NULL;
        bool valid = true;
        for (int pair = 0; pair < Pairs; ++pair) {
            uint32_t seed = 42 + pair;
            generate(data, seed);
            for (int i = 0; i < 2*Steps; ++i)
                reference(&data->weights[i/Steps], data->rms, data->x[i%Steps], &ref[i]);
            printf("pair=%d seed=%u\n", pair+1, seed);
            double times[2];
            for (int pos = 0; pos < 2; ++pos) {
                bool dyn = (pair + pos) % 2;
                const char *name = dyn ? "dynamic" : "static";
                memset(out, 0xff, bytes); // Touch pages; unwritten floats fail validation.
                Timing t = measure(dyn, data, out, t1, t3, &cached, pair == Pairs-1);
                for (int i = 0; i < 2; ++i)
                    printf("time %s %c compiles=%d prep_ms=%.4f compile_load_ms=%.4f run_ms=%.4f eval_ms=%.4f release_ms=%.4f\n",
                           name,'A'+i,t.calls[i],t.prep[i],t.compile[i],t.run[i],t.eval[i],t.release[i]);
                printf("total %s ms=%.4f\n", name, t.total);
                valid &= validate(data, out, ref, name);
                valid &= t.calls[0] == !(dyn && reuse && pair > 0) && t.calls[1] == !dyn;
                times[dyn] = t.total;
                totals[dyn] += t.total;
                runs[dyn] += t.run[0] + t.run[1];
            }
            printf("pair_speedup=%.5fx\n", times[0]/times[1]);
            fflush(stdout);
        }
        free(out); free(ref); free(t3); free(t1); free(data); free(g_rms_tmp);
        printf("summary static_ms=%.4f dynamic_ms=%.4f speedup=%.5fx static_run_ms=%.4f dynamic_run_ms=%.4f\n",
               totals[0], totals[1], totals[0]/totals[1], runs[0], runs[1]);
        printf("accuracy_and_compile_counts=%s compiles=%d program_ms=%.3f\n",
               valid ? "PASS" : "FAIL", g_compile_count, ms()-start);
        return valid ? EXIT_SUCCESS : EXIT_FAILURE;
    }
}
