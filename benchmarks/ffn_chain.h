#pragma once
// Feed ANE forward activations into the dynamic backward
// graph and form dW on ANE. The reference keeps its own FP32 activations.
typedef enum { SeparateDW, StackedDW, DirectDW } DWLayout;
typedef enum { TransposedDW2, DirectDW2, Gate16DW2, SharedGateDW2, SplitGateDW2, PackedGateDW2 } DW2Layout;
static bool uses_gate_output(DW2Layout layout) {
    return layout==SharedGateDW2 || layout==SplitGateDW2 || layout==PackedGateDW2;
}
typedef enum { RoundTripDH, CopyDH16, SharedDH16 } DHLayout;
typedef enum { StagedSum, DirectSum, FirstGroupSum } WeightSum;
typedef enum { StagedDX, DirectDX, FirstGroupDX } ActivationSum;
typedef enum { SeparateDY, CopyDY16, DualWriteDY16, SharedDY16 } DYLayout;
static Kern *compile_dw13(DWLayout layout);
static Kern *compile_shared_dw13(Kern *back);
static Kern *compile_dw2(DW2Layout layout, IOSurfaceRef source);
typedef struct {
    Kern *forward, *dw2, *dw13;
    IOSurfaceRef gate_output;  // Optional gate output owned by this chain.
    Plan back;
    DWLayout layout;
    DW2Layout dw2_layout;
    DHLayout dh_layout;
    WeightSum weight_sum;
    ActivationSum activation_sum;
    DYLayout dy_layout;
    bool fuse_dy_scale;
    bool reuse_dy_peak;
    bool read_dy_source, fuse_dy_split;
    float *product;  // Only the staged control needs FP32 dW scratch.
} Chain;

typedef struct {
    float norm[Tokens], gate[Wide], at[Wide], bt[Wide], original_dy[Tokens];
    float reference[W1_SZ];
    Weights sum, sum_ref;
} ChainBuffers;

static id ane_surface_arg(IOSurfaceRef surface) {
    id arg=((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(g_AIO,@selector(objectWithIOSurface:),surface);
    require_ok(arg!=nil,"Cannot bind ANE surface");
    return arg;
}

// Both backward and dW2 can read the same live forward surface as input 1.
// Input 0 belongs to the consumer. Bind once, outside the group loop.
static void bind_forward_output(Kern *k, IOSurfaceRef source, int elements, IOSurfaceRef common_output,
                                IOSurfaceRef dy_input) {
    require_ok(source && IOSurfaceGetAllocSize(source)>=elements*sizeof(_Float16),
               "Unexpected forward output size");
    // The timing study runs serially, so both backward graphs can feed
    // the same already-bound dW13 kernel, just as in the standalone chain.
    IOSurfaceRef out=common_output ? common_output : k->ioOut;
    require_ok(IOSurfaceGetAllocSize(out)>=IOSurfaceGetAllocSize(k->ioOut),"Invalid gradient surface");
    NSMutableArray *inputs=[@[ane_surface_arg(k->ioIn),ane_surface_arg(source)] mutableCopy];
    if (dy_input) {
        require_ok(IOSurfaceGetAllocSize(dy_input)>=(Tokens+Wide)*sizeof(_Float16),"Invalid dy surface");
        [inputs addObject:ane_surface_arg(dy_input)];
    }
    id request=((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(g_AR,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        inputs,dy_input ? @[@0,@1,@2] : @[@0,@1],
        @[ane_surface_arg(out)],@[@0],nil,nil,@0);
    require_ok(request!=nil,"Cannot bind FP16 forward output");
    CFRelease(k->request);
    k->request=(void *)CFBridgingRetain(request);
    if (common_output) {
        CFRelease(k->ioOut);
        k->ioOut=(IOSurfaceRef)CFRetain(common_output);
    }
}

static Plan shared_h_plan(Kern *forward, int channels, IOSurfaceRef common_output, IOSurfaceRef dy_input) {
    int stride=dy_input ? 3*DIM : GradStride;
    Kern *k=compile(fused_backward_mil(channels,dy_input!=NULL),@{},HIDDEN*stride,GradSize);
    bind_forward_output(k,forward->ioOut,channels*SEQ,common_output,dy_input);
    return (Plan){.first=k,.h_layout=SharedH16,.dy_input=dy_input};
}

// Keep the arithmetic and x_next intact. Emit gate directly as output 0
// instead of appending it to the surface carrying x_next, h1 and h3.
static NSString *split_gate_forward_mil(NSString *mil, bool packed) {
    NSString *tail=[NSString stringWithFormat:
        @"        tensor<fp16, [1,%d,1,%d]> out = concat(axis=cax,interleave=cid,values=(x_next,h1,h3,gate))[name=string(\"cat\")];\n"
         "    } -> (out);\n}\n",DIM+3*HIDDEN,SEQ];
    require_ok([mil hasSuffix:tail],"Unexpected FFN output graph");
    NSMutableString *m=[[mil substringToIndex:mil.length-tail.length] mutableCopy];
    if (packed) {
        // Reserve DIM channels for dy with the existing residual. The CPU
        // overwrites this prefix before each dW2 call. x_next stays intact.
        [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> gate_pair = concat(axis=cax,interleave=cid,values=(x2,gate))[name=string(\"pair\")];\n",
                        DIM+HIDDEN,SEQ];
    }
    [m appendFormat:
        @"        tensor<fp16, [1,%d,1,%d]> out = concat(axis=cax,interleave=cid,values=(x_next,h1,h3))[name=string(\"cat\")];\n"
         "    } -> (%s, out);\n}\n",DIM+2*HIDDEN,SEQ,packed ? "gate_pair" : "gate"];
    return m;
}

static void init_activation_chain(Chain *c, const Chain *base) {
    bool packed=c->dw2_layout==PackedGateDW2;
    bool split=packed || c->dw2_layout==SplitGateDW2;
    int channels=split ? DIM+2*HIDDEN : DIM+3*HIDDEN;
    NSString *mil=replace_sigmoid(gen_ffn_fused_dynamic());
    c->forward=compile(split ? split_gate_forward_mil(mil,packed) : mil,@{},
                       DIM*(2*SEQ+3*HIDDEN),channels*SEQ);
    if (split) {
        Kern *k=c->forward;
        if (packed) {
            // Same single-input dW2 program and surface as the paired control.
            c->dw2=base ? base->dw2 : compile_dw2(Gate16DW2,NULL);
            c->gate_output=(IOSurfaceRef)CFRetain(c->dw2->ioIn);
        } else {
            c->gate_output=make_surface(Wide*sizeof(_Float16));
        }
        require_ok(c->gate_output!=NULL,"Cannot allocate gate output");
        id req=((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(g_AR,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            @[ane_surface_arg(k->ioIn)],@[@0],
            @[ane_surface_arg(c->gate_output),ane_surface_arg(k->ioOut)],@[@0,@1],nil,nil,@0);
        require_ok(req!=nil,"Cannot bind second forward output");
        CFRelease(k->request);
        k->request=(void *)CFBridgingRetain(req);
    }
    if (c->back.h_layout==SharedH16)
        c->back=shared_h_plan(c->forward,channels,base ? base->back.first->ioOut : NULL,
                              c->dy_layout==SharedDY16 ? c->gate_output : NULL);
    else setup(&c->back,Fused,NULL);
    if (!packed) c->dw2=compile_dw2(c->dw2_layout,split ? c->gate_output : c->forward->ioOut);
}

static void init_chain(Chain *c) {
    if (c->weight_sum==StagedSum) {
        c->product=malloc((W1_SZ+W3_SZ)*sizeof(float));
        require_ok(c->product!=NULL,"Cannot allocate staged dW scratch");
    }
    init_activation_chain(c,NULL);
    c->dw13 = c->dh_layout==SharedDH16 ? compile_shared_dw13(c->back.first) : compile_dw13(c->layout);
}

static void release_activation_chain(Chain c, const Chain *base) {
    free_kern(c.back.first);
    if (!base || base->dw2!=c.dw2) free_kern(c.dw2);
    free_kern(c.forward);
    if (c.gate_output) CFRelease(c.gate_output);
}

static void release_chain(Chain c) {
    free_kern(c.dw13);
    release_activation_chain(c,NULL);
    free(c.product);
}

static void stage_chain(Chain c, const Weights *w, ChainBuffers *buf) {
    // Staging precedes every use of the sums for this set. Reuse their
    // storage here, then zero or overwrite them before accumulating.
    vDSP_mtrans(w->w1,1,buf->sum.w1,1,DIM,HIDDEN);
    vDSP_mtrans(w->w3,1,buf->sum.w3,1,DIM,HIDDEN);
    stage_ffn_fused_weights(c.forward->ioIn,buf->sum.w1,buf->sum.w3,w->w2);
    stage(c.back,Fused,w);
}

// During training the first forward pass only needs x_next. The backward pass
// recomputes these activations and performs layout-specific staging then.
static void forward_output(Chain c, const float *x, const float *rms, ChainBuffers *buf, Time *time) {
    rmsnorm(buf->norm,x,rms,DIM,SEQ);
    write_ffn_fused_acts(c.forward->ioIn,buf->norm,x);
    dispatch_ane(c.forward,time);
}

static void forward_chain(Chain c, const float *x, const float *rms, Input *in, ChainBuffers *buf,
                          Time *time) {
    forward_output(c,x,rms,buf,time);
    if (c.back.h_layout==RoundTripH) {
        double start=ms();
        io_read_fp16(c.forward->ioOut,in->h1,DIM,HIDDEN,SEQ);
        io_read_fp16(c.forward->ioOut,in->h3,DIM+HIDDEN,HIDDEN,SEQ);
        time->h_stage+=ms()-start;
        time->h_converted+=2*Wide;
    } else if (c.back.h_layout==CopyH16) {
        // Once per input, before the group loop. Only the two leading
        // activation slices change here. Preserve every row's weights.
        double start=ms();
        IOSurfaceRef surface=c.forward->ioOut;
        require_ok(IOSurfaceLock(surface,kIOSurfaceLockReadOnly,NULL)==0,"h lock failed");
        const _Float16 *src=IOSurfaceGetBaseAddress(surface);
        _Float16 *dst=lock_input(c.back.first);
        for (int r=0; r<HIDDEN; ++r) {
            memcpy(dst+r*Stride,src+Tokens+r*SEQ,SEQ*sizeof(*src));
            memcpy(dst+r*Stride+SEQ,src+Tokens+Wide+r*SEQ,SEQ*sizeof(*src));
        }
        unlock_input(c.back.first);
        require_ok(IOSurfaceUnlock(surface,kIOSurfaceLockReadOnly,NULL)==0,"h unlock failed");
        time->h_stage+=ms()-start;
        time->h_copy_bytes+=2*Wide*sizeof(*src);
    }
    // dW2 reads gate in place until the last group of this input completes.
    if (uses_gate_output(c.dw2_layout)) return;
    double begin_gate=ms();
    if (c.dw2_layout==Gate16DW2) {
        // All groups of this input share the same gate. Refresh it even for
        // zero inputs. Every later group writes only the first DIM channels.
        io_copy(c.dw2->ioIn,DIM,c.forward->ioOut,DIM+2*HIDDEN,HIDDEN,SEQ);
        time->gate_copy_bytes+=Wide*sizeof(_Float16);
    } else {
        io_read_fp16(c.forward->ioOut,buf->gate,DIM+2*HIDDEN,HIDDEN,SEQ);
    }
    time->gate+=ms()-begin_gate;
}

// Keep the scale in FP32 (it can exceed 65504). Round only the products to FP16.
static void scale_dy_to_fp16(_Float16 *dst, const float *src, float scale) {
    _Static_assert(Tokens%8==0,"Incomplete scaled dy vector");
    for (int i=0; i<Tokens; i+=8) {
        float32x4_t lo=vmulq_n_f32(vld1q_f32(src+i),scale);
        float32x4_t hi=vmulq_n_f32(vld1q_f32(src+i+4),scale);
        float16x8_t h=vcombine_f16(vcvt_f16_f32(lo),vcvt_f16_f32(hi));
        vst1q_f16((__fp16 *)(dst+i),h);
    }
}

// Standalone check only. Reproduce the two original operations one row at a time.
static void verify_scaled_dy(const _Float16 *packed, const float *dy, float scale) {
    float scaled[SEQ];
    _Float16 expected[SEQ];
    for (int i=0; i<Tokens; i+=SEQ) {
        vDSP_vsmul(dy+i,1,&scale,scaled,1,SEQ);
        cvt_f32_f16(expected,scaled,SEQ);
        require_ok(!memcmp(expected,packed+i,sizeof(expected)),"Scaled FP16 dy differs from vDSP");
    }
}

// SharedDY16 only writes the prefix before gate. Older layouts also fill the weight row prefixes.
static void prepare_dy_pair(Chain c, const float *dy, float scale, Time *time, bool verify) {
    _Static_assert(Chunk%8==0,"Incomplete dy vector");
    double start=ms();
    // SharedDY16 has no per-group writes to the weight surface.
    _Float16 *back=c.dy_layout==SharedDY16 ? NULL : lock_input(c.back.first);
    _Float16 *packed=lock_input(c.dw2);
    if (c.fuse_dy_scale) {
        scale_dy_to_fp16(packed,dy,scale);
        time->dy_fused_elements+=Tokens;
        if (verify) verify_scaled_dy(packed,dy,scale);
    } else if (c.dy_layout==SharedDY16) {
        cvt_f32_f16(packed,dy,Tokens);
    } else if (c.dy_layout==CopyDY16) {
        cvt_f32_f16(packed,dy,Tokens);
        for (int r=0; r<HIDDEN; ++r)
            memcpy(back+r*GradStride,packed+r*Chunk,Chunk*sizeof(*packed));
        time->dy_copy_bytes+=Tokens*sizeof(*packed);
    } else {
        for (int r=0; r<HIDDEN; ++r) {
            for (int i=0; i<Chunk; i+=8) {
                int j=r*Chunk+i;
                float16x8_t h=vcombine_f16(vcvt_f16_f32(vld1q_f32(dy+j)),
                                           vcvt_f16_f32(vld1q_f32(dy+j+4)));
                vst1q_f16((__fp16 *)(back+r*GradStride+i),h);
                vst1q_f16((__fp16 *)(packed+j),h);
            }
        }
    }
    // Standalone accuracy runs compare every chunk before either ANE call.
    if (verify && back) {
        for (int r=0; r<HIDDEN; ++r)
            require_ok(!memcmp(back+r*GradStride,packed+r*Chunk,Chunk*sizeof(*packed)),
                       "Mismatched FP16 dy inputs");
    }
    unlock_input(c.dw2);
    if (back) unlock_input(c.back.first);
    time->back_input+=ms()-start;
    time->dy_converted+=Tokens;
}

static void weight_product(Chain c, bool w2, const float *a, ChainBuffers *buf, Time *time) {
    int m = w2 ? DIM : HIDDEN, n = w2 ? HIDDEN : DIM;
    Kern *dw = w2 ? c.dw2 : c.dw13;
    if (w2 && c.dy_layout!=SeparateDY) {
        // prepare_dy_pair already filled this group's dy before backward.
        dispatch_ane(dw,time);
        return;
    }
    if (w2 && c.dw2_layout!=TransposedDW2) {
        double start_input=ms();
        _Float16 *p=lock_input(dw);
        cvt_f32_f16(p,a,Tokens);
        if (c.dw2_layout==DirectDW2) cvt_f32_f16(p+Tokens,buf->gate,Wide);
        unlock_input(dw);
        time->dw2_input+=ms()-start_input;
        time->dy_converted+=Tokens;
    } else {
        // gen_dyn_matmul_mil returns (act^T @ W)^T. Feed B^T, A^T.
        double start=ms();
        vDSP_mtrans(a,1,buf->at,1,SEQ,m);
        vDSP_mtrans(w2 ? buf->gate : buf->norm,1,buf->bt,1,SEQ,n);
        if (w2) {
            time->transpose+=ms()-start;
            time->transposes+=2;
        }
        io_write_dyn(dw->ioIn,buf->bt,SEQ,n,buf->at,m);
    }
    dispatch_ane(dw,time);
}

static double weight_error(const float *ane, const float *ref, int n, double *peak) {
    double diff = 0, norm = 0;
    for (int i = 0; i < n; ++i) {
        double v = ref[i], e = ane[i]-v;
        diff += e*e;
        norm += v*v;
        *peak = fmax(*peak,fabs(e));
    }
    require_ok(isfinite(diff+norm) && norm>0, "Invalid weight gradient");
    return sqrt(diff/norm);
}

static float gradient_peak(const float *dy, int *scans) {
    float peak;
    vDSP_maxmgv(dy,1,&peak,Tokens);
    if (scans) ++*scans;
    return peak;
}

// For this synthetic range the power of two places a nonzero peak in [1,2).
static float gradient_scale(float peak) {
    require_ok(isfinite(peak) && peak>=0, "Invalid upstream gradient");
    if (peak==0) return 1;
    float scale = scalbnf(1,-ilogbf(peak));
    require_ok(isfinite(scale) && scale>0, "Invalid gradient scale");
    return scale;
}

static bool chain_pair(Chain c, const Data *data, Input *in, Grad *out, const Grad *ref,
                       Output *tap, Scratch *scratch, ChainBuffers *buf, float factor, bool adaptive) {
    Time time = {0};
    bool ok = true;
    for (int set = 0; set < 2; ++set) {
        const Weights *w = &data->weights[set];
        stage_chain(c,w,buf);
        memset(&buf->sum,0,sizeof(Weights));
        memset(&buf->sum_ref,0,sizeof(Weights));
        float *sum[] = {buf->sum.w1,buf->sum.w2,buf->sum.w3};
        float *sum_ref[] = {buf->sum_ref.w1,buf->sum_ref.w2,buf->sum_ref.w3};
        double worst[3] = {0}, peak[3] = {0}, first[3] = {0};
        for (int step = 0; step < Steps; ++step) @autoreleasepool {
            int i = set*Steps + step;
            const float *x = data->x[step];
            reference(w,data->rms,x,tap);
            forward_chain(c,x,data->rms,&in[i],buf,&time);
            // Only the ANE path sees scale * dy. Undo scaling in FP32 after
            // the last ANE use, before comparing or accumulating the result.
            memcpy(buf->original_dy,in[i].dy,sizeof(in[i].dy));
            float scale = adaptive ? gradient_scale(gradient_peak(buf->original_dy,NULL)) : factor;
            float inverse = 1/scale;
            if (adaptive) printf("scale %c step=%d factor=%.9g\n",'A'+set,step,scale);
            vDSP_vsmul(buf->original_dy,1,&scale,in[i].dy,1,Tokens);
            backward(c.back,Fused,&in[i],&out[i],scratch,&time,true);
            const float *a[] = {out[i].dh1,in[i].dy,out[i].dh3};
            const float *ra[] = {ref[i].dh1,buf->original_dy,ref[i].dh3};
            for (int j = 0; j < 3; ++j) {
                bool w2 = j == 1;
                int m = w2 ? DIM : HIDDEN, n = w2 ? HIDDEN : DIM;
                weight_product(c,w2,a[j],buf,&time);
                io_read_dyn((w2 ? c.dw2 : c.dw13)->ioOut,c.product,m,n);
                vDSP_vsmul(c.product,1,&inverse,c.product,1,m*n);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,SEQ,
                            1,ra[j],SEQ,w2 ? tap->gate : tap->norm,SEQ,0,buf->reference,n);
                double err = weight_error(c.product,buf->reference,m*n,&peak[j]);
                worst[j] = fmax(worst[j],err);
                if (!step) first[j] = err;
                vDSP_vadd(sum[j],1,c.product,1,sum[j],1,m*n);
                vDSP_vadd(sum_ref[j],1,buf->reference,1,sum_ref[j],1,m*n);
            }
            vDSP_vsmul(out[i].dx,1,&inverse,out[i].dx,1,Tokens);
            vDSP_vsmul(out[i].dh1,1,&inverse,out[i].dh1,1,Wide);
            vDSP_vsmul(out[i].dh3,1,&inverse,out[i].dh3,1,Wide);
        }
        for (int j = 0; j < 3; ++j) {
            double acc_peak = 0;
            double acc = weight_error(sum[j],sum_ref[j],DIM*HIDDEN,&acc_peak);
            bool pass = worst[j]<=limit && acc<=limit;
            printf("weight dW%d %c first_l2=%.9g worst_l2=%.9g max_abs=%.9g sum_l2=%.9g sum_max_abs=%.9g %s\n",
                   j+1,'A'+set,first[j],worst[j],peak[j],acc,acc_peak,pass?"PASS":"FAIL");
            ok &= pass;
        }
        require_ok(g_compile_count==4, "Unexpected chain recompilation");
    }
    return validate(Fused,out,ref) && ok;
}
