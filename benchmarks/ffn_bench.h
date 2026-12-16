#pragma once
// Synthetic Stories110M data and FP32 forward reference used by both benchmarks.
#include <training_dynamic/mil_dynamic.h>
#include <training_dynamic/cpu_ops.h>
#include <time.h>

extern NSString *static_ffn_program(int dim, int hidden, int seq);

enum { Pairs = 6, Steps = 10, Tokens = DIM*SEQ, Wide = HIDDEN*SEQ };
static const double limit = 0.005; // Per tensor, per evaluation, against FP32.

typedef struct { float w1[W1_SZ], w2[W2_SZ], w3[W3_SZ]; } Weights;
typedef struct { float next[Tokens], h1[Wide], h3[Wide], gate[Wide], norm[Tokens]; } Output;
typedef struct {
    float x[Steps][Tokens], rms[DIM];
    Weights weights[2];
} Data;

static double ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-6; }

static void require_ok(bool ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "%s\n", why);
        exit(EXIT_FAILURE);
    }
}

static void fill(float *p, int count, float scale, uint32_t *state) {
    uint32_t x = *state;
    for (int i = 0; i < count; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = ((float)(x >> 8) * 0x1p-23f - 1.0f) * scale;
    }
    *state = x;
}

static void generate(Data *data, uint32_t seed) {
    for (int i = 0; i < Steps; ++i) fill(data->x[i], Tokens, 1, &seed);
    fill(data->rms, DIM, 0.1f, &seed);
    for (int d = 0; d < DIM; ++d) data->rms[d] += 1;
    for (int i = 0; i < 2; ++i) {
        Weights *w = &data->weights[i];
        fill(w->w1, W1_SZ, sqrtf(3.0f/DIM), &seed);
        fill(w->w2, W2_SZ, sqrtf(3.0f/HIDDEN), &seed);
        fill(w->w3, W3_SZ, sqrtf(3.0f/DIM), &seed);
    }
}

static void reference(const Weights *w, const float *rms, const float *x, Output *out) {
    float ss[SEQ] = {0};
    for (int i = 0; i < Tokens; ++i) ss[i%SEQ] += x[i]*x[i];
    for (int t = 0; t < SEQ; ++t) ss[t] = 1.0f/sqrtf(ss[t]/DIM + 1e-5f);
    for (int i = 0; i < Tokens; ++i) out->norm[i] = x[i]*ss[i%SEQ]*rms[i/SEQ];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, HIDDEN, SEQ, DIM,
                1, w->w1, DIM, out->norm, SEQ, 0, out->h1, SEQ);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, HIDDEN, SEQ, DIM,
                1, w->w3, DIM, out->norm, SEQ, 0, out->h3, SEQ);
    for (int j = 0; j < Wide; ++j)
        out->gate[j] = out->h1[j] / (1.0f + expf(-out->h1[j])) * out->h3[j];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, DIM, SEQ, HIDDEN,
                1, w->w2, HIDDEN, out->gate, SEQ, 0, out->next, SEQ);
    vDSP_vadd(x, 1, out->next, 1, out->next, 1, Tokens);
}

// Experiment only: apply the same algebraic identity to both in-memory graphs.
// Leave the project's MIL generators and all training code untouched.
static NSString *replace_sigmoid(NSString *program) {
    NSString *old = @"sig = sigmoid(x=h1)[name=string(\"sg\")];";
    require_ok([program componentsSeparatedByString:old].count == 2, "Unexpected sigmoid graph");
    NSString *ops = [NSString stringWithFormat:
        @"hx = mul(x=h1,y=halfv)[name=string(\"hx\")];\n"
        "        tensor<fp16, [1,%d,1,%d]> th = tanh(x=hx)[name=string(\"th\")];\n"
        "        tensor<fp16, [1,%d,1,%d]> ht = mul(x=th,y=halfv)[name=string(\"ht\")];\n"
        "        tensor<fp16, [1,%d,1,%d]> sig = add(x=ht,y=halfv)[name=string(\"sg\")];",
        HIDDEN,SEQ,HIDDEN,SEQ,HIDDEN,SEQ];
    NSMutableString *mil = [program mutableCopy];
    NSRange match = [mil rangeOfString:old];
    [mil replaceCharactersInRange:match withString:ops];
    [mil insertString:@"        fp16 halfv = const()[name=string(\"halfv\"), val=fp16(0.5)];\n"
              atIndex:[program lineRangeForRange:match].location];
    return mil;
}

// The vendor's void ane_eval discards the status. Never time a failed request.
static void evaluate(Kern *kernel) {
    NSError *error = nil;
    BOOL ok = ((BOOL (*)(id,SEL,unsigned int,id,id,NSError **))objc_msgSend)(
        (__bridge id)kernel->model, @selector(evaluateWithQoS:options:request:error:),
        21, @{}, (__bridge id)kernel->request, &error);
    if (!ok) {
        NSLog(@"ANE evaluation failed: %@", error);
        exit(EXIT_FAILURE);
    }
}
