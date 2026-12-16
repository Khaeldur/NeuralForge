// Standalone Stories110M full fine-tune FFN dW benchmark. See cli/main.m:828-844.
// From the repo root: make -C benchmarks run  (or run-ane to include ANE)
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <time.h>

enum { D = 768, H = 2048, S = 256, Warmup = 10, Runs = 100 };
enum { DFFN, SILU, DH1, DH3, X2N, W2, W1, W3, Count };
static const struct { int rows, cols; } shape[Count] = {
    [DFFN] = {D,S}, [SILU] = {H,S}, [DH1] = {H,S}, [DH3] = {H,S}, [X2N] = {D,S},
    [W2] = {D,H}, [W1] = {H,D}, [W3] = {H,D},
};
static const struct { int a, b; const char *name; } op[Count] = {
    [W2] = {DFFN, SILU, "dW2"}, [W1] = {DH1, X2N, "dW1"}, [W3] = {DH3, X2N, "dW3"},
};
typedef struct { float *v[Count]; } Buffers;
typedef struct { double total, median, p95; } Stats;

static size_t bytes(int i) { return shape[i].rows * shape[i].cols * sizeof(float); }
static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

static void check(bool ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

enum { Cpu, Mps, Ane };
static const char *names[] = {
    [Cpu] = "CPU", [Mps] = "MPS",
#ifdef WITH_ANE
    [Ane] = "ANE+CPU",
#endif
};
enum { Sides = sizeof(names)/sizeof(names[0]) };
#ifdef WITH_ANE
#include "ffn_ane.h"
#endif

static void seed_data(Buffers *src) {
    uint32_t x = 42;
    for (int i = 0; i < Count; ++i) {
        src->v[i] = malloc(bytes(i));
        check(src->v[i] != NULL, "Input allocation failed");
        for (size_t j = 0; j < bytes(i)/sizeof(float); ++j) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            src->v[i][j] = (float)(x >> 8) * 0x1p-23f - 1.0f;
        }
    }
}

static void run_cpu(Buffers *buf) {
    for (int i = W2; i < Count; ++i) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    shape[i].rows, shape[i].cols, S, 1.0f,
                    buf->v[op[i].a], S, buf->v[op[i].b], S,
                    1.0f, buf->v[i], shape[i].cols);
    }
}

typedef struct {
    id<MTLCommandQueue> queue;
    MPSMatrix *mat[Count];
    MPSMatrixMultiplication *mul[Count];
} MetalPlan;

static void init_mps(MetalPlan *plan, Buffers *buf) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    check(dev && MPSSupportsMTLDevice(dev), "No accessible Metal device supporting MPS");
    printf("Metal device: %s\n", dev.name.UTF8String);
    plan->queue = [dev newCommandQueue];
    check(plan->queue != nil, "Metal queue allocation failed");
    for (int i = 0; i < Count; ++i) {
        id<MTLBuffer> data = [dev newBufferWithLength:bytes(i) options:MTLResourceStorageModeShared];
        check(data.contents != NULL, "Shared buffer allocation failed");
        buf->v[i] = data.contents;
        MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:shape[i].rows
            columns:shape[i].cols rowBytes:shape[i].cols * sizeof(float) dataType:MPSDataTypeFloat32];
        plan->mat[i] = [[MPSMatrix alloc] initWithBuffer:data descriptor:desc];
        check(plan->mat[i] != nil, "MPS matrix creation failed");
        if (i >= W2) {
            plan->mul[i] = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                transposeLeft:NO transposeRight:YES resultRows:shape[i].rows
                resultColumns:shape[i].cols interiorColumns:S alpha:1.0 beta:1.0];
            check(plan->mul[i] != nil, "MPS kernel creation failed");
        }
    }
}

static void run_mps(MetalPlan *plan) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [plan->queue commandBuffer];
        check(cb != nil, "Metal command buffer allocation failed");
        for (int i = W2; i < Count; ++i) {
            [plan->mul[i] encodeToCommandBuffer:cb leftMatrix:plan->mat[op[i].a]
                            rightMatrix:plan->mat[op[i].b] resultMatrix:plan->mat[i]];
        }
        [cb commit];
        [cb waitUntilCompleted]; // Shared results are now CPU-readable.
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Metal failed: %s\n", cb.error.localizedDescription.UTF8String);
            exit(EXIT_FAILURE);
        }
    }
}

static int order(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static Stats summarize(double sample[Runs]) {
    double sum = 0;
    for (int j = 0; j < Runs; ++j) sum += sample[j];
    qsort(sample, Runs, sizeof(double), order);
    return (Stats){sum, (sample[(Runs-1)/2] + sample[Runs/2])/2, sample[(95*Runs+99)/100-1]};
}

// Check every element on the fixed workload and independently verify sample
// coordinates in double precision to catch shared layout or beta mistakes.
static bool compare(const Buffers *src, const Buffers *cpu, const Buffers *other, bool mixed) {
    bool ok = true;
    for (int i = W2; i < Count; ++i) {
        double max_abs = 0, max_rel = 0, worst_ref = 0, err2 = 0, ref2 = 0, spot = 0;
        size_t n = bytes(i)/sizeof(float), outside = 0;
        for (size_t j = 0; j < n; ++j) {
            double ref = cpu->v[i][j], val = other->v[i][j];
            check(isfinite(ref) && isfinite(val), "Nonfinite gradient");
            double e = fabs(val - ref);
            max_abs = fmax(max_abs, e);
            double rel = e / fmax(fabs(ref), 1e-7);
            if (rel > max_rel) {
                max_rel = rel;
                worst_ref = ref;
            }
            err2 += e*e;
            ref2 += ref*ref;
            outside += e > 5e-5 + 1e-5 * fabs(ref);
        }
        for (size_t j = 0; j < 17; ++j) {
            size_t idx = j*(n-1)/16;
            const float *a = src->v[op[i].a] + (idx/shape[i].cols)*S;
            const float *b = src->v[op[i].b] + (idx%shape[i].cols)*S;
            double acc = src->v[i][idx];
            for (int t = 0; t < S; ++t) acc += (double)a[t]*b[t];
            spot = fmax(spot, fabs(cpu->v[i][idx] - acc));
        }
        double rel_l2 = sqrt(err2/ref2);
        printf("%s n=%zu max_abs=%.8g max_rel=%.8g at_ref=%.8g rel_L2=%.8g outside_fp32=%zu cpu_fp64_spot_max=%.8g\n",
               op[i].name, n, max_abs, max_rel, worst_ref, rel_l2, outside, spot);
        // Mixed precision has its own diagnostic threshold, never an FP32 pass.
        ok &= (mixed ? rel_l2 < 1e-3 : outside == 0) && spot < 5e-5;
    }
    return ok;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        double start = now_ms();
#ifdef WITH_ANE
        bool stack = argc == 2 && strcmp(argv[1], "--stack") == 0;
        check(argc == 1 || stack, "Usage: ffn_gradients_ane [--stack]");
        printf("ANE layout: %s\n", stack ? "stacked W1/W3 (2 calls)" : "separate (3 calls)");
#else
        (void)argv;
        check(argc == 1, "Usage: ffn_gradients");
#endif
        Buffers src = {0}, work[Sides] = {0};
        MetalPlan mps = {0};
        seed_data(&src);
        for (int i = 0; i < Count; ++i) {
            work[Cpu].v[i] = malloc(bytes(i));
            check(work[Cpu].v[i] != NULL, "CPU allocation failed");
        }
        init_mps(&mps, &work[Mps]);
#ifdef WITH_ANE
        ANETimes times = {0};
        double compile_start = now_ms();
        ane_init();
        check(g_ANEDesc && g_ANEInMem && g_ANEReq && g_ANEIO, "Private ANE runtime unavailable");
        ANEKernel *w2 = compile_product(D, H, S);
        check(w2 != NULL, "ANE W2 compile failed");
        ANEKernel *w13 = compile_product(stack ? 2*H : H, D, S);
        check(w13 != NULL, "ANE W1/W3 compile failed");
        printf("ANE setup incl. 2 dynamic kernels: %.3f ms. FP16 products, CPU FP32 accumulation.\n",
               now_ms()-compile_start);
        for (int i = W2; i < Count; ++i) {
            work[Ane].v[i] = malloc(bytes(i));
            check(work[Ane].v[i] != NULL, "ANE result allocation failed");
        }
#endif
        printf("D=%d H=%d S=%d FP32 seed=42 beta=1 warmup=%d samples=%d\n", D,H,S,Warmup,Runs);
        printf("End-to-end ms includes staging 5 inputs + 3 initial gradients, all products and completion.\n");
        double elapsed[Sides][Runs], reset[Sides] = {0};
        for (int round = 0; round < Warmup + Runs; ++round) {
#ifdef WITH_ANE
            if (round == Warmup) times = (ANETimes){0};
#endif
            for (int pos = 0; pos < Sides; ++pos) {
                int side = (round + pos) % Sides;
                Buffers *dst = &work[side];
                double t = now_ms();
                for (int i = W2; i < Count; ++i) memcpy(dst->v[i], src.v[i], bytes(i));
                double ready = now_ms();
                if (side == Cpu || side == Mps) {
                    for (int i = 0; i < W2; ++i) memcpy(dst->v[i], src.v[i], bytes(i));
                    if (side == Mps) run_mps(&mps);
                    else run_cpu(dst);
                }
#ifdef WITH_ANE
                else run_ane(w2, w13, stack, &src, dst, &times);
#endif
                double dt = now_ms() - t;
                if (round >= Warmup) {
                    elapsed[side][round-Warmup] = dt;
                    reset[side] += ready - t;
                }
            }
        }
        Stats base = summarize(elapsed[Cpu]);
        bool ok = true;
        for (int side = 0; side < Sides; ++side) {
            Stats s = side == Cpu ? base : summarize(elapsed[side]);
            printf("%s total_ms=%.4f median_ms=%.4f p95_ms=%.4f reset_ms=%.4f\n",
                   names[side], s.total, s.median, s.p95, reset[side]);
            if (side != Cpu) {
                printf("CPU/(%s) total=%.5fx median=%.5fx\n", names[side],
                       base.total/s.total, base.median/s.median);
                ok &= compare(&src, &work[Cpu], &work[side], side == Ane);
            }
        }
#ifdef WITH_ANE
        printf("ANE totals: stage_ms=%.4f sync_eval_ms=%.4f read_accumulate_ms=%.4f\n",
               times.stage, times.evaluate, times.accumulate);
        ane_free(w2);
        ane_free(w13);
        for (int i = W2; i < Count; ++i) free(work[Ane].v[i]);
#endif
        for (int i = 0; i < Count; ++i) {
            free(work[Cpu].v[i]);
            free(src.v[i]);
        }
        printf("Overall including setup, warmup and validation: %.3f ms (%s)\n", now_ms()-start, ok?"PASS":"FAIL");
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }
}
