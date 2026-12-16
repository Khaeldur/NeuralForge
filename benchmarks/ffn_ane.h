// Optional experiment using NeuralForge's vendored private ANE runtime.
// Both operands vary at runtime. Only the two distinct shapes need compilation.
#include <ane_runtime.h>

static ANEKernel *compile_product(int m, int n, int k) {
    NSString *mil = [NSString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        "{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        "{\"coremltools-version\", \"9.0\"}})]\n{\n"
        "    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x, tensor<fp16, [1,%d,1,%d]> y) {\n"
        "        tensor<int32, [4]> sa = const()[name=string(\"sa\"), val=tensor<int32, [4]>([1,1,%d,%d])];\n"
        "        tensor<int32, [4]> sb = const()[name=string(\"sb\"), val=tensor<int32, [4]>([1,1,%d,%d])];\n"
        "        tensor<fp16, [1,1,%d,%d]> a = reshape(shape=sa,x=x)[name=string(\"a\")];\n"
        "        tensor<fp16, [1,1,%d,%d]> b = reshape(shape=sb,x=y)[name=string(\"b\")];\n"
        "        bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
        "        bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
        "        tensor<fp16, [1,1,%d,%d]> c = matmul(transpose_x=tx,transpose_y=ty,x=a,y=b)[name=string(\"c\")];\n"
        "        tensor<int32, [4]> sc = const()[name=string(\"sc\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
        "        tensor<fp16, [1,%d,1,%d]> out = reshape(shape=sc,x=c)[name=string(\"out\")];\n"
        "    } -> (out);\n}\n",
        m,k,n,k, m,k,n,k, m,k,n,k, m,n, m,n, m,n];
    size_t input[] = {m*k*sizeof(_Float16), n*k*sizeof(_Float16)};
    size_t output = m*n*sizeof(_Float16);
    // The local ANE descriptor requires a non-nil weights dictionary.
    // Pass an empty blob. Neither operand is read from the blob.
    return ane_compile([mil dataUsingEncoding:NSUTF8StringEncoding], [NSData data], 2, input, 1, &output);
}

static void stage_fp16(IOSurfaceRef surface, const float *src, size_t count, const float *extra) {
    check(IOSurfaceLock(surface, 0, NULL) == 0, "ANE input lock failed");
    _Float16 *dst = IOSurfaceGetBaseAddress(surface);
    for (size_t j = 0; j < count; ++j) dst[j] = (_Float16)src[j];
    if (extra) {
        for (size_t j = 0; j < count; ++j) dst[count+j] = (_Float16)extra[j];
    }
    check(IOSurfaceUnlock(surface, 0, NULL) == 0, "ANE input unlock failed");
}

typedef struct { double stage, evaluate, accumulate; } ANETimes;

static void run_ane(ANEKernel *w2, ANEKernel *w13, bool stack, const Buffers *src,
                    Buffers *dst, ANETimes *times) {
    @autoreleasepool {
        // [dh1; dh3] @ X2N^T gives [dW1; dW3] in one dispatch with unchanged FLOPs.
        for (int i = W2; i < (stack ? W3 : Count); ++i) {
            bool pair = stack && i == W1;
            ANEKernel *kernel = i == W2 ? w2 : w13;
            int m = shape[i].rows, n = shape[i].cols;
            double t = now_ms();
            stage_fp16(kernel->ioInputs[0], src->v[op[i].a], m*S, pair ? src->v[DH3] : NULL);
            // W1 and W3 reuse the same X2N surface in the same round.
            if (i != W3) stage_fp16(kernel->ioInputs[1], src->v[op[i].b], n*S, NULL);
            double ready = now_ms();
            check(ane_eval(kernel), "ANE evaluation failed");
            double done = now_ms();
            IOSurfaceRef out = kernel->ioOutputs[0];
            check(IOSurfaceLock(out, kIOSurfaceLockReadOnly, NULL) == 0, "ANE output lock failed");
            const _Float16 *product = IOSurfaceGetBaseAddress(out);
            for (int part = 0; part < (pair ? 2 : 1); ++part) {
                float *grad = dst->v[part ? W3 : i];
                for (int j = 0; j < m*n; ++j) grad[j] += (float)product[j];
                product += m*n;
            }
            check(IOSurfaceUnlock(out, kIOSurfaceLockReadOnly, NULL) == 0, "ANE output unlock failed");
            times->stage += ready - t;
            times->evaluate += done - ready;
            times->accumulate += now_ms() - done;
        }
    }
}
