#pragma once
// Deterministic stress cases for the same dynamic FFN as --chain.
// Only the synthetic data generator and the checker know the spike locations.
typedef enum { Peak, Boost, Two, Bands } ScaleMode;
typedef enum { Dense, Spike, Mixed, ZeroDY, LoneDY, ZeroX, ZeroBoth, Masked, SpikeX } FFNPattern;
enum { MaxPasses=4 };
typedef struct { const char *name; FFNPattern pattern; int count, ratio; } Trial;
static const Trial trials[] = {
    {"dense",Dense,0,0}, {"dy16",Spike,1,16}, {"dy64",Spike,1,64},
    {"dy256",Spike,1,256}, {"dy4096",Spike,1,4096}, {"dy65536",Spike,1,65536},
    {"dy1048576",Spike,1,1048576}, {"eight_dy",Spike,8,65536},
    {"mixed_dy",Mixed,6,1048576}, {"zero_dy",ZeroDY,0,0},
    {"lone_dy",LoneDY,1,1}, {"zero_x",ZeroX,0,0},
    {"both_zero",ZeroBoth,0,0}, {"masked",Masked,0,0}, {"eight_x",SpikeX,8,4096},
    {"recovery",Dense,0,0}
};

typedef struct {
    bool spike_token[SEQ], spike_row[DIM];
    bool inactive[SEQ], dead_x[DIM], dead_dy[DIM], all_zero;
} Support;

typedef struct {
    ChainBuffers b;
    float x[Tokens], remainder[Tokens];
    Grad ref, out;
    Grad *part;  // Only for paths that stage activation gradients in FP32.
    Output tap;
    Scratch scratch;
    Input in[];  // Optional FP32 staging for the older paths.
} StabilityBuffers;

static StabilityBuffers *alloc_stability_buffers(bool staged_dx, bool need_input) {
    StabilityBuffers *s=malloc(sizeof(*s)+(need_input ? sizeof(Input) : 0));
    require_ok(s!=NULL,"Cannot allocate stability buffers");
    s->part=staged_dx ? malloc(sizeof(Grad)) : NULL;
    require_ok(!staged_dx || s->part!=NULL,"Cannot allocate partial gradients");
    return s;
}

static Support make_trial(const Data *data, uint32_t seed, Trial t, StabilityBuffers *s) {
    Support mask = {0};
    float *x = s->x, *dy = s->b.original_dy;
    const float amplitude = 0x1p-10f;
    uint32_t state = seed ^ 0xcafe1234u;
    memcpy(x,data->x[0],sizeof(s->x));
    fill(dy,Tokens,amplitude,&state);
    if (t.pattern==ZeroX || t.pattern==ZeroBoth) memset(x,0,sizeof(s->x));
    if (t.pattern==ZeroDY || t.pattern==ZeroBoth || t.pattern==LoneDY)
        memset(dy,0,sizeof(s->b.original_dy));
    if (t.pattern==Masked) {
        for (int i=0; i<Tokens; ++i) {
            if (i%SEQ%4==0 || i/SEQ%8==0) x[i]=0;
            if (i%SEQ%4==1 || i/SEQ%8==1) dy[i]=0;
        }
    }
    for (int j=0; j<t.count; ++j) {
        int d = (seed*31+73*j)%DIM, pos = (seed*53+23*j)%SEQ;
        int ratio = t.pattern==Mixed ? t.ratio >> (8*(j/2)) : t.ratio;
        float v = ((seed+j)%2 ? -1 : 1)*ratio;
        if (t.pattern==SpikeX) x[d*SEQ+pos] = v;
        else dy[d*SEQ+pos] = amplitude*v;
        if (t.pattern==Spike || t.pattern==Mixed) mask.spike_token[pos] = mask.spike_row[d] = true;
    }
    // Exact structural zeros follow from input support, independently of FP32.
    bool activeX[SEQ]={0}, activeDY[SEQ]={0};
    for (int d=0; d<DIM; ++d) {
        bool anyX=false, anyDY=false;
        for (int pos=0; pos<SEQ; ++pos) {
            anyX |= x[d*SEQ+pos]!=0;
            anyDY |= dy[d*SEQ+pos]!=0;
            activeX[pos] |= x[d*SEQ+pos]!=0;
            activeDY[pos] |= dy[d*SEQ+pos]!=0;
        }
        mask.dead_x[d] = !anyX;
        mask.dead_dy[d] = !anyDY;
    }
    mask.all_zero = true;
    for (int pos=0; pos<SEQ; ++pos) {
        mask.inactive[pos] = !activeX[pos] || !activeDY[pos];
        mask.all_zero &= mask.inactive[pos];
    }
    return mask;
}

static void stability_reference(const Weights *w, const float *rms, StabilityBuffers *s) {
    reference(w,rms,s->x,&s->tap);
    backward_fp32(w,s->b.original_dy,s->tap.h1,s->tap.h3,&s->ref,s->scratch.dg);
    float *dst[] = {s->b.sum_ref.w1,s->b.sum_ref.w2,s->b.sum_ref.w3};
    const float *a[] = {s->ref.dh1,s->b.original_dy,s->ref.dh3};
    for (int j=0; j<3; ++j) {
        int m = j==1 ? DIM : HIDDEN, n = j==1 ? HIDDEN : DIM;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,SEQ,
                    1,a[j],SEQ,j==1 ? s->tap.gate : s->tap.norm,SEQ,0,dst[j],n);
    }
}

typedef struct {
    double forward, forward_eval, prep, grad_eval, accumulate, total;
    double dw13, dw13_eval, dw2, dw2_eval, gate, transpose;
    double dh_read, dh_write, dh_final;
    size_t dh_converted, dh_copy_bytes;
    double h_stage, back_input, back_eval;
    size_t h_converted, h_copy_bytes, gate_copy_bytes;
    double dw2_input;
    size_t dy_converted, dy_copy_bytes;
    double dy_scale, dy_scale_input;
    size_t dy_scale_bytes, dy_fused_elements;
    double dy_select, dy_prep_input;
    double dy_initial_copy, dy_remainder_copy;
    size_t dy_initial_copy_bytes, dy_remainder_copy_bytes;
    int dy_splits, fused_splits;
    double split_input;
    size_t dy_group_bytes, dy_group_scratch_bytes;
    int dy_peak_scans;
    float scale_peaks[MaxPasses];
    double dw_zero, dw_stage, dw13_sum, dw2_sum;
    double act_zero, dx_stage, dx_sum;
    size_t act_zero_bytes, dx_staged_bytes, dx_direct_elements;
    size_t dw_scratch_bytes, dw_staged_bytes, dw_direct_elements;
    int calls, dw13_calls, dw2_calls, transposes;
} StabilityTime;

// Expand only in registers. For the first group use +0 in the FMA to
// preserve the control's signed zeros without loading the old destination.
static inline void add_fp16(float *dst, const _Float16 *src, int count, float inverse, bool first) {
    _Static_assert(Tokens%8==0 && Wide%8==0 && W1_SZ%8==0 && W2_SZ%8==0 && W3_SZ%8==0,"Incomplete vector");
    for (int i=0; i<count; i+=8) {
        float16x8_t h=vld1q_f16((const __fp16 *)(src+i));
        float32x4_t lo=vcvt_f32_f16(vget_low_f16(h));
        float32x4_t hi=vcvt_f32_f16(vget_high_f16(h));
        float32x4_t a=first ? vdupq_n_f32(0) : vld1q_f32(dst+i);
        float32x4_t b=first ? vdupq_n_f32(0) : vld1q_f32(dst+i+4);
        vst1q_f32(dst+i,vfmaq_n_f32(a,lo,inverse));
        vst1q_f32(dst+i+4,vfmaq_n_f32(b,hi,inverse));
    }
}

static void add_weight_surface(IOSurfaceRef surface, Weights *sum, bool w2,
                               float inverse, bool first) {
    require_ok(IOSurfaceLock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dW read lock failed");
    const _Float16 *src=IOSurfaceGetBaseAddress(surface);
    if (w2) {
        add_fp16(sum->w2,src,W2_SZ,inverse,first);
    } else {
        // The fused result is [dW1, dW3]. The destination has dW2 in between.
        add_fp16(sum->w1,src,W1_SZ,inverse,first);
        add_fp16(sum->w3,src+W1_SZ,W3_SZ,inverse,first);
    }
    require_ok(IOSurfaceUnlock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dW read unlock failed");
}

// src and remainder can coincide exactly. Read both halves before overwriting.
static bool split_scale_dy_to_fp16(_Float16 *dst, const float *src, float *remainder,
                                   float cutoff, float scale) {
    _Static_assert(Tokens%8==0,"Incomplete dy vector");
    float32x4_t threshold=vdupq_n_f32(cutoff), zero=vdupq_n_f32(0);
    uint32x4_t left=vdupq_n_u32(0);
    for (int i=0; i<Tokens; i+=8) {
        float32x4_t a=vld1q_f32(src+i), b=vld1q_f32(src+i+4);
        uint32x4_t ma=vcgeq_f32(vabsq_f32(a),threshold), mb=vcgeq_f32(vabsq_f32(b),threshold);
        float32x4_t lo=vbslq_f32(ma,zero,a), hi=vbslq_f32(mb,zero,b);
        vst1q_f32(remainder+i,lo);
        vst1q_f32(remainder+i+4,hi);
        left=vorrq_u32(left,vorrq_u32(vreinterpretq_u32_f32(lo),vreinterpretq_u32_f32(hi)));
        float16x4_t x=vcvt_f16_f32(vmulq_n_f32(vbslq_f32(ma,a,zero),scale));
        float16x4_t y=vcvt_f16_f32(vmulq_n_f32(vbslq_f32(mb,b,zero),scale));
        vst1q_f16((__fp16 *)(dst+i),vcombine_f16(x,y));
    }
    return vmaxvq_u32(vandq_u32(left,vdupq_n_u32(0x7fffffff)))!=0;
}

// Standalone check: reconstruct this band from the original values and the
// previous threshold, independently of how the remainder was updated.
static void verify_dy_band(const StabilityBuffers *s, const float *dy, float upper, float peak,
                           bool split, const _Float16 *packed, float scale) {
    for (int i=0; i<Tokens; ++i) {
        float v=s->b.original_dy[i];
        if (fabsf(v)>=upper) v=0;
        bool keep=!split || fabsf(v)>=peak/16;
        float expected=keep ? v : 0;
        if (packed) {
            _Float16 h=(_Float16)(expected*scale);
            require_ok(!memcmp(packed+i,&h,sizeof(h)),"Wrong packed dy group");
        } else {
            require_ok(!memcmp(dy+i,&expected,sizeof(float)),"Wrong direct dy group");
        }
        if (split) {
            float left=keep ? 0 : v;
            require_ok(!memcmp(s->remainder+i,&left,sizeof(float)),"Wrong dy remainder");
        }
    }
}

// For fixed forward activations all six derivatives are linear in dy.
// Keep each group at full shape. Sum the unscaled results in FP32.
static int stability_step(Chain c, const float *rms, ScaleMode mode, StabilityBuffers *s,
                          float factors[MaxPasses], StabilityTime *elapsed, bool ready_forward) {
    ChainBuffers *b = &s->b;
    require_ok(!c.fuse_dy_split || c.read_dy_source,"Fused split requires direct dy");
    Input *in=c.fuse_dy_split ? NULL : s->in;
    Time time = {0};
    bool round_trip=c.dh_layout==RoundTripDH;
    bool direct_dx=c.activation_sum!=StagedDX;
    bool first_group=c.activation_sum==FirstGroupDX;
    bool paired_dy=c.dy_layout!=SeparateDY;
    require_ok(!c.read_dy_source || (c.fuse_dy_scale && c.reuse_dy_peak),
               "Reading dy directly requires out-of-place scaling and peak reuse");
    require_ok(!c.fuse_dy_scale || c.dy_layout==SharedDY16,"Fused dy scaling needs shared dy");
    if (paired_dy) {
        bool shared=c.dy_layout==SharedDY16;
        size_t stride=shared ? 3*DIM : GradStride;
        require_ok(first_group && c.back.h_layout==SharedH16 && c.dw2_layout==PackedGateDW2 &&
                   c.dw2->ioIn==c.gate_output && c.dw2->ioIn!=c.back.first->ioIn &&
                   c.back.dy_input==(shared ? c.dw2->ioIn : NULL) &&
                   IOSurfaceGetAllocSize(c.dw2->ioIn)>=(Tokens+Wide)*sizeof(_Float16) &&
                   IOSurfaceGetAllocSize(c.back.first->ioIn)>=HIDDEN*stride*sizeof(_Float16),
                   "Unexpected paired dy input layout");
    }
    Grad *part=direct_dx ? NULL : s->part;
    require_ok(direct_dx ? (c.dh_layout==SharedDH16 && c.layout==DirectDW) : part!=NULL,
               "Unexpected activation sum layout");
    bool staged=c.weight_sum==StagedSum;
    require_ok(staged==(c.product!=NULL),"Unexpected dW scratch allocation");
    if (!staged) {
        require_ok(c.layout==DirectDW && IOSurfaceGetAllocSize(c.dw13->ioOut)>=(W1_SZ+W3_SZ)*sizeof(_Float16)
                   && IOSurfaceGetAllocSize(c.dw2->ioOut)>=W2_SZ*sizeof(_Float16),"Invalid dW outputs");
    }
    require_ok(round_trip || c.layout==DirectDW,"FP16 dh requires direct dW13");
    require_ok((c.dh_layout==SharedDH16)==(c.dw13->ioIn==c.back.first->ioOut),
               "Unexpected dW13 surface binding");
    double start=ms();
    require_ok(!ready_forward || (c.fuse_dy_split && c.back.h_layout==SharedH16 &&
               c.dw2_layout==PackedGateDW2 && c.dy_layout==SharedDY16),"Cannot reuse this FFN layout");
    if (!ready_forward) forward_chain(c,s->x,rms,in,b,&time);
    double ready=ready_forward ? start : ms(), forward_eval=time.eval, prep=0, accumulate=0;
    double dw13=0, dw13_eval=0, dw2=0, dw2_eval=0, dh_final=0;
    double dw_zero=0, dw_stage=0, dw13_sum=0, dw2_sum=0;
    double act_zero=0, dx_sum=0;
    double dy_scale=0, dy_scale_input=0;
    double dy_select=0, dy_prep_input=0;
    double dy_initial_copy=0, dy_remainder_copy=0;
    size_t dy_initial_copy_bytes=0, dy_remainder_copy_bytes=0;
    int dy_splits=0, fused_splits=0;
    double split_input=0;
    size_t dy_group_bytes=0;
    int dy_peak_scans=0;
    float scale_peaks[MaxPasses]={0};
    size_t dy_scale_bytes=0;
    size_t act_zero_bytes=0, dx_direct_elements=0;
    size_t staged_bytes=0, direct_elements=0;
    int dw13_calls=0, dw2_calls=0;
    bool joint=c.layout!=SeparateDW;
    double begin_prep=ready;
    if (!first_group) {
        double zero_start=ms();
        memset(&s->out,0,sizeof(s->out));
        act_zero=ms()-zero_start;
        act_zero_bytes=sizeof(s->out);
    }
    if (c.weight_sum!=FirstGroupSum) {
        double zero_start=ms();
        memset(&b->sum,0,sizeof(b->sum));
        dw_zero=ms()-zero_start;
    }
    int passes=1, budget = mode==Bands ? MaxPasses : mode==Two ? 2 : 1;
    for (int pass=0; pass<passes; ++pass) {
        if (pass) begin_prep=ms();
        const float *dy=pass ? s->remainder : b->original_dy;
        double copy_start=ms();
        if (!c.read_dy_source) memcpy(in->dy,dy,sizeof(in->dy));
        double duration=ms()-copy_start;
        if (!c.read_dy_source) {
            if (pass) {
                dy_remainder_copy+=duration;
                dy_remainder_copy_bytes+=sizeof(in->dy);
            } else {
                dy_initial_copy+=duration;
                dy_initial_copy_bytes+=sizeof(in->dy);
            }
            dy=in->dy;
        } else if (!elapsed) {
            // Standalone only. Unsplit groups must not consume the old scratch.
            if (in) memset(in->dy,0xff,sizeof(in->dy));
            if (!pass) memset(s->remainder,0xff,sizeof(s->remainder));
        }
        float peak=gradient_peak(dy,&dy_peak_scans);
        // The last pass always receives the entire remainder.
        bool split=false;
        double split_begin=0;
        if (passes<budget) {
            float rms_dy;
            vDSP_rmsqv(dy,1,&rms_dy,Tokens);
            split=peak>16*rms_dy;
        }
        if (split) {
            ++dy_splits;
            split_begin=ms();
            if (!c.fuse_dy_split) {
                dy_group_bytes+=sizeof(in->dy);
                bool more=false;
                // dy is exactly one of original_dy, in.dy or remainder, never a shifted slice.
                // Each iteration reads its own element before overwriting it. Exact aliasing
                // is safe here and must not send either variant down a scalar fallback.
                #pragma clang loop vectorize(assume_safety)
                for (int i=0; i<Tokens; ++i) {
                    float v = dy[i];
                    bool high = fabsf(v)>=peak/16;
                    in->dy[i] = high ? v : 0;
                    s->remainder[i] = high ? 0 : v;
                    more |= !high && v!=0;
                }
                dy=in->dy;
                if (more) ++passes;
            }
        }
        float upper=pass ? scale_peaks[pass-1]/16 : INFINITY;
        if (c.read_dy_source && !elapsed && !(split && c.fuse_dy_split))
            verify_dy_band(s,dy,upper,peak,split,NULL,1);
        // The high group keeps every |v| >= peak/16, including the peak.
        // An unsplit group is unchanged. The next remainder gets its own peak.
        double begin_select=ms();
        float scale_peak=c.reuse_dy_peak ? peak : gradient_peak(dy,&dy_peak_scans);
        scale_peaks[pass]=scale_peak;
        float scale=gradient_scale(scale_peak)*(mode==Peak || peak==0 ? 1 : 32);
        float inverse = 1/scale;
        factors[pass]=scale;
        // Same start for both modes, after group selection and scale calculation.
        double begin_scale=ms();
        dy_select+=begin_scale-begin_select;
        if (!c.fuse_dy_scale) {
            vDSP_vsmul(in->dy,1,&scale,in->dy,1,Tokens);
            dy_scale_bytes+=sizeof(in->dy);
        }
        double end_prep=ms();
        prep+=end_prep-begin_prep;
        if (!c.fuse_dy_scale) dy_scale+=end_prep-begin_scale;
        bool overwrite=first_group && pass==0;
        if (direct_dx) {
            if (paired_dy) {
                if (split && c.fuse_dy_split) {
                    double begin=ms();
                    _Float16 *packed=lock_input(c.dw2);
                    bool more=split_scale_dy_to_fp16(packed,dy,s->remainder,peak/16,scale);
                    if (more) ++passes;
                    if (!elapsed) verify_dy_band(s,NULL,upper,peak,true,packed,scale);
                    unlock_input(c.dw2);
                    time.back_input+=ms()-begin;
                    time.dy_converted+=Tokens;
                    time.dy_fused_elements+=Tokens;
                    ++fused_splits;
                } else {
                    prepare_dy_pair(c,dy,scale,&time,elapsed==NULL);
                }
                double input_ready=ms();
                if (split) split_input+=input_ready-split_begin;
                dy_scale_input+=input_ready-begin_scale;
                dy_prep_input+=input_ready-begin_prep;
                dispatch_backward(c.back,&time);
            } else {
                run_backward_graph(c.back,Fused,in,&time);
            }
            // dW13 reuses exactly the dx prefix for norm. Consume dx now,
            // leaving the FP16 dh1 and dh3 suffix untouched for dW13.
            double begin_dx=ms();
            IOSurfaceRef surface=c.back.first->ioOut;
            require_ok(IOSurfaceLock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dx read lock failed");
            add_fp16(s->out.dx,IOSurfaceGetBaseAddress(surface),Tokens,inverse,overwrite);
            require_ok(IOSurfaceUnlock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dx read unlock failed");
            double cost=ms()-begin_dx;
            dx_sum+=cost;
            accumulate+=cost;
            dx_direct_elements+=Tokens;
        } else {
            backward(c.back,Fused,in,part,&s->scratch,&time,round_trip);
        }
        float *sum[] = {b->sum.w1,b->sum.w2,b->sum.w3};
        float *out[] = {s->out.dx,s->out.dh1,s->out.dh3};
        for (int j=0; j<3; ++j) {
            if (joint && j==2) continue;
            double begin_dw=ms(), before_eval=time.eval;
            int before_calls=time.calls;
            if (j==1) weight_product(c,true,dy,b,&time);
            else if (joint) joint_weight_product(c,part,b,&time);
            else weight_product(c,false,j==0 ? part->dh1 : part->dh3,b,&time);
            IOSurfaceRef surface=(j==1 ? c.dw2 : c.dw13)->ioOut;
            int elements=joint && j==0 ? W1_SZ+W3_SZ : DIM*HIDDEN;
            double begin_read=ms(), begin_sum=begin_read;
            if (staged) {
                io_read_dyn(surface,c.product,elements,1);
                begin_sum=ms();
                dw_stage+=begin_sum-begin_read;
                staged_bytes+=elements*sizeof(float);
                vDSP_vsma(c.product,1,&inverse,sum[j],1,sum[j],1,DIM*HIDDEN);
                if (joint && j==0)
                    vDSP_vsma(c.product+W1_SZ,1,&inverse,sum[2],1,sum[2],1,W3_SZ);
            } else {
                add_weight_surface(surface,&b->sum,j==1,inverse,c.weight_sum==FirstGroupSum && pass==0);
                direct_elements+=elements;
            }
            // Same boundary in both paths: surface read through final FP32 update.
            double read_and_sum=ms()-begin_read;
            if (j!=1) {
                dw13_sum+=read_and_sum;
                dw13+=begin_sum-begin_dw;
                dw13_eval+=time.eval-before_eval;
                dw13_calls+=time.calls-before_calls;
            } else {
                dw2_sum+=read_and_sum;
                dw2+=begin_sum-begin_dw;
                dw2_eval+=time.eval-before_eval;
                dw2_calls+=time.calls-before_calls;
            }
            if (j==0 && !direct_dx) {
                double begin_dx=ms();
                vDSP_vsma(part->dx,1,&inverse,out[0],1,out[0],1,Tokens);
                dx_sum+=ms()-begin_dx;
            } else if (!joint && j!=0) {
                vDSP_vsma(values(part,j),1,&inverse,out[j],1,out[j],1,Wide);
            }
            if (joint && j==0) {
                double start_dh=ms();
                if (round_trip) {
                    vDSP_vsma(part->dh1,1,&inverse,out[1],1,out[1],1,Wide);
                    vDSP_vsma(part->dh3,1,&inverse,out[2],1,out[2],1,Wide);
                } else {
                    IOSurfaceRef dh=c.back.first->ioOut;
                    const _Float16 *src=lock_dh(dh);
                    add_fp16(out[1],src,Wide,inverse,overwrite);
                    add_fp16(out[2],src+Wide,Wide,inverse,overwrite);
                    unlock_dh(dh);
                }
                dh_final+=ms()-start_dh;
            }
            accumulate+=ms()-begin_sum;
        }
    }
    double end=ms();
    size_t group_bytes=c.read_dy_source ? 0 : sizeof(in->dy);
    require_ok(fused_splits==(c.fuse_dy_split ? dy_splits : 0) &&
               dy_group_bytes==(dy_splits-fused_splits)*sizeof(in->dy),"Wrong dy split staging");
    require_ok(dy_initial_copy_bytes==group_bytes && dy_remainder_copy_bytes==(passes-1)*group_bytes,
               "Unexpected dy source copies");
    require_ok(dy_peak_scans==(c.reuse_dy_peak ? passes : 2*passes),"Wrong dy peak scan count");
    if (c.dw2_layout==PackedGateDW2) {
        size_t count=(size_t)passes*Tokens;
        require_ok(dy_scale_bytes==(c.fuse_dy_scale ? 0 : count*sizeof(float)) &&
                   time.dy_fused_elements==(c.fuse_dy_scale ? count : 0),"Unexpected dy scale count");
        require_ok(time.dy_converted==(paired_dy ? count : 2*count) &&
                   time.dy_copy_bytes==(c.dy_layout==CopyDY16 ? count*sizeof(_Float16) : 0) &&
                   (time.dw2_input==0)==paired_dy,"Unexpected dy preparation");
    }
    require_ok(dx_direct_elements==(direct_dx ? (size_t)passes*Tokens : 0) &&
               time.dx_staged_bytes==(!direct_dx && !round_trip ? passes*sizeof(s->out.dx) : 0),
               "Wrong dx accumulation size");
    size_t expected=(size_t)passes*(W1_SZ+W2_SZ+W3_SZ);
    require_ok(staged_bytes==(staged ? expected*sizeof(float) : 0) &&
               direct_elements==(staged ? 0 : expected),"Wrong dW accumulation size");
    require_ok(time.h_converted==(c.back.h_layout==RoundTripH ? 2UL*Wide*(1+passes) : 0) &&
               time.h_copy_bytes==(c.back.h_layout==CopyH16 ? 2*Wide*sizeof(_Float16) : 0),
               "Unexpected activation transfer count");
    require_ok(dw13_calls==(joint ? 1 : 2)*passes && time.calls==(!ready_forward)+2*passes+dw13_calls,
               "Unexpected ANE call count");
    require_ok(dw2_calls==passes && time.transposes==(c.dw2_layout==TransposedDW2 ? 2*passes : 0),
               "Unexpected dW2 dispatch or transpose count");
    require_ok(time.gate_copy_bytes==(c.dw2_layout==Gate16DW2 ? Wide*sizeof(_Float16) : 0) &&
               (!uses_gate_output(c.dw2_layout) || time.gate==0),
               "Unexpected gate transfer");
    if (elapsed) *elapsed=(StabilityTime){
        .forward=ready-start, .forward_eval=forward_eval, .prep=prep,
        .grad_eval=time.eval-forward_eval, .accumulate=accumulate,
        .total=end-start, .calls=time.calls, .dw13=dw13,
        .dh_read=time.dh_read, .dh_write=time.dh_write, .dh_final=dh_final,
        .dh_converted=time.dh_converted, .dh_copy_bytes=time.dh_copy_bytes,
        .h_stage=time.h_stage, .back_input=time.back_input, .back_eval=time.back_eval,
        .dw2_input=time.dw2_input, .dy_converted=time.dy_converted, .dy_copy_bytes=time.dy_copy_bytes,
        .dy_scale=dy_scale, .dy_scale_input=dy_scale_input,
        .dy_select=dy_select, .dy_prep_input=dy_prep_input, .dy_peak_scans=dy_peak_scans,
        .dy_initial_copy=dy_initial_copy, .dy_remainder_copy=dy_remainder_copy,
        .dy_initial_copy_bytes=dy_initial_copy_bytes, .dy_remainder_copy_bytes=dy_remainder_copy_bytes,
        .dy_splits=dy_splits, .fused_splits=fused_splits, .split_input=split_input,
        .dy_group_bytes=dy_group_bytes, .dy_group_scratch_bytes=in ? sizeof(in->dy) : 0,
        .dy_scale_bytes=dy_scale_bytes, .dy_fused_elements=time.dy_fused_elements,
        .h_converted=time.h_converted, .h_copy_bytes=time.h_copy_bytes,
        .gate_copy_bytes=time.gate_copy_bytes,
        .act_zero=act_zero, .dx_stage=time.dx_stage, .dx_sum=dx_sum,
        .act_zero_bytes=act_zero_bytes, .dx_staged_bytes=time.dx_staged_bytes,
        .dx_direct_elements=dx_direct_elements,
        .dw_zero=dw_zero, .dw_stage=dw_stage, .dw13_sum=dw13_sum, .dw2_sum=dw2_sum,
        .dw_scratch_bytes=staged ? (W1_SZ+W3_SZ)*sizeof(float) : 0,
        .dw_staged_bytes=staged_bytes, .dw_direct_elements=direct_elements,
        .dw13_eval=dw13_eval, .dw13_calls=dw13_calls, .dw2=dw2, .dw2_eval=dw2_eval,
        .dw2_calls=dw2_calls, .gate=time.gate, .transpose=time.transpose, .transposes=time.transposes
    };
    if (elapsed) memcpy(elapsed->scale_peaks,scale_peaks,sizeof(scale_peaks));
    return passes;
}

static int stability_ane(Chain c, const float *rms, ScaleMode mode,
                         StabilityBuffers *s, float factors[MaxPasses], StabilityTime *elapsed) {
    return stability_step(c,rms,mode,s,factors,elapsed,false);
}

#define STABILITY_COLUMNS "mode,seed,set,case,passes,scale1,scale2,scale3,scale4," \
    "dx_l2,dx_abs,dx_bg,dx_spike,dh1_l2,dh1_abs,dh1_bg,dh1_spike," \
    "dh3_l2,dh3_abs,dh3_bg,dh3_spike,dW1_l2,dW1_abs,dW2_l2,dW2_abs,dW2_bg,dW2_spike," \
    "dW3_l2,dW3_abs,nonfinite,zero_checks,zero_errors,result"

// '-' means L2 is undefined (zero reference) or no independent background
// exists. Enforce exact zero in every structurally inactive position.
static bool stability_check(Trial t, const Support *mask, const StabilityBuffers *s) {
    const float *got[] = {s->out.dx,s->out.dh1,s->out.dh3,s->b.sum.w1,s->b.sum.w2,s->b.sum.w3};
    const float *ref[] = {s->ref.dx,s->ref.dh1,s->ref.dh3,s->b.sum_ref.w1,s->b.sum_ref.w2,s->b.sum_ref.w3};
    int invalid=0, zeros=0, leaks=0;
    bool ok=true;
    for (int j=0; j<6; ++j) {
        int n = j==0 ? Tokens : j<3 ? Wide : DIM*HIDDEN;
        double diff=0, norm=0, bg_diff=0, bg_norm=0, peak=0;
        bool check_bg = (t.pattern==Spike || t.pattern==Mixed) && (j<3 || j==4);
        double spike_diff[DIM]={0}, spike_norm[DIM]={0};
        for (int i=0; i<n; ++i) {
            double a=got[j][i], r=ref[j][i];
            bool zero = mask->all_zero || (j<3 ? mask->inactive[i%SEQ] :
                        j==4 ? mask->dead_dy[i/HIDDEN] : mask->dead_x[i%DIM]);
            zeros += zero;
            leaks += zero && (a!=0 || r!=0);
            if (!isfinite(a) || !isfinite(r)) { ++invalid; continue; }
            double e=a-r;
            diff+=e*e;
            norm+=r*r;
            peak=fmax(peak,fabs(e));
            if (check_bg) {
                int idx = j==4 ? i/HIDDEN : i%SEQ;
                if (j==4 ? mask->spike_row[idx] : mask->spike_token[idx]) {
                    spike_diff[idx]+=e*e;
                    spike_norm[idx]+=r*r;
                } else {
                    bg_diff+=e*e;
                    bg_norm+=r*r;
                }
            }
        }
        if (mask->all_zero) {
            printf(",-");
            ok &= norm==0 && peak==0;
        } else {
            double err = norm>0 ? sqrt(diff/norm) : INFINITY;
            printf(",%.9g",err);
            ok &= err<=limit;
        }
        printf(",%.9g",peak);
        if (j<3 || j==4) {
            if (check_bg) {
                double bg_err = bg_norm>0 ? sqrt(bg_diff/bg_norm) : INFINITY;
                double worst=0;
                for (int k=0; k<(j==4 ? DIM : SEQ); ++k) {
                    if (j==4 ? mask->spike_row[k] : mask->spike_token[k]) {
                        double err = spike_norm[k]>0 ? sqrt(spike_diff[k]/spike_norm[k]) : INFINITY;
                        worst=fmax(worst,err);
                    }
                }
                printf(",%.9g,%.9g",bg_err,worst);
                ok &= bg_err<=limit && worst<=limit;
            } else printf(",-,-");
        }
    }
    ok &= invalid==0 && leaks==0;
    printf(",%d,%d,%d,%s\n",invalid,zeros,leaks,ok?"PASS":"FAIL");
    return ok;
}

static const char *const day_modes[]={"shared16","dyband16"};

// Keep isolated checks, paired timings and the trainer on the same layouts.
static Chain stability_config(const char *method, ScaleMode *policy) {
    ScaleMode mode = Peak;
    bool fuse_dy_split=!strcmp(method,"dyband16");
    bool read_dy_source=fuse_dy_split || !strcmp(method,"dyread16");
    bool reuse_dy_peak=read_dy_source || !strcmp(method,"dypeak16");
    bool fuse_dy_scale=reuse_dy_peak || !strcmp(method,"dyscale16");
    DYLayout dy=!strcmp(method,"dycopy16") ? CopyDY16 :
                fuse_dy_scale || !strcmp(method,"dyshared16") ? SharedDY16 :
                !strcmp(method,"dydual16") ? DualWriteDY16 : SeparateDY;
    ActivationSum act=dy!=SeparateDY || !strcmp(method,"dxfirst16") ? FirstGroupDX :
                      !strcmp(method,"dx16") ? DirectDX : StagedDX;
    WeightSum weight_sum=act!=StagedDX || !strcmp(method,"first16") ? FirstGroupSum :
                         !strcmp(method,"sum16") ? DirectSum : StagedSum;
    bool packed_gate=weight_sum!=StagedSum || !strcmp(method,"gpacked16");
    bool split_gate=!strcmp(method,"gsplit16");
    bool shared_gate=packed_gate || split_gate || !strcmp(method,"gshared16");
    HLayout h=shared_gate || !strcmp(method,"hshared16") ? SharedH16 :
              !strcmp(method,"hcopy16") ? CopyH16 : RoundTripH;
    DHLayout dh=h!=RoundTripH || !strcmp(method,"shared16") ? SharedDH16 :
                !strcmp(method,"copy16") ? CopyDH16 : RoundTripDH;
    DW2Layout dw2=packed_gate ? PackedGateDW2 : split_gate ? SplitGateDW2 : shared_gate ? SharedGateDW2 :
                  dh!=RoundTripDH || !strcmp(method,"gate16") ? Gate16DW2 :
                  !strcmp(method,"direct2") ? DirectDW2 : TransposedDW2;
    bool direct=!strcmp(method,"direct") || dw2!=TransposedDW2;
    if (!strcmp(method,"bands") || direct) mode=Bands;
    else if (!strcmp(method,"two")) mode=Two;
    else if (!strcmp(method,"boost")) mode=Boost;
    else require_ok(!strcmp(method,"peak"),"Unknown stability method");
    *policy=mode;
    return (Chain){.layout=direct ? DirectDW : SeparateDW,.dw2_layout=dw2,.dh_layout=dh,
             .back={.h_layout=h},.weight_sum=weight_sum,.activation_sum=act,.dy_layout=dy,
             .fuse_dy_scale=fuse_dy_scale,.reuse_dy_peak=reuse_dy_peak,.read_dy_source=read_dy_source,.fuse_dy_split=fuse_dy_split};
}

static Chain band_config(const char *method) {
    ScaleMode mode;
    Chain c=stability_config(method,&mode);
    require_ok(mode==Bands,"Expected adaptive four-group policy");
    return c;
}

static int run_stability(const char *method) {
    ScaleMode mode;
    Chain c=stability_config(method,&mode);
    StabilityBuffers *s=alloc_stability_buffers(c.activation_sum==StagedDX,!c.fuse_dy_split);
    Data *data=malloc(sizeof(*data));
    require_ok(data!=NULL,"Stability allocation failed");
    init_chain(&c);
    puts(STABILITY_COLUMNS);
    bool ok=true;
    size_t checked_groups=0;
    for (uint32_t seed=42; seed<42+Pairs; ++seed) {
        generate(data,seed);
        for (int set=0; set<2; ++set) {
            const Weights *w=&data->weights[set];
            stage_chain(c,w,&s->b);
            for (size_t j=0; j<sizeof(trials)/sizeof(*trials); ++j) @autoreleasepool {
                Trial t=trials[j];
                Support mask=make_trial(data,seed,t,s);
                stability_reference(w,data->rms,s);
                // Poison prior sums to detect accidental reads on the first group.
                if (c.weight_sum==FirstGroupSum) memset(&s->b.sum,0xff,sizeof(s->b.sum));
                if (c.activation_sum==FirstGroupDX) memset(&s->out,0xff,sizeof(s->out));
                float factors[MaxPasses]={0};
                int passes=stability_ane(c,data->rms,mode,s,factors,NULL);
                if (c.fuse_dy_scale) checked_groups+=passes;
                printf("%s,%u,%c,%s,%d",method,seed,'A'+set,t.name,passes);
                for (int k=0; k<MaxPasses; ++k) printf(",%.9g",factors[k]);
                ok &= stability_check(t,&mask,s);
                require_ok(g_compile_count==4,"Unexpected recompilation");
            }
            fflush(stdout);
        }
    }
    release_chain(c);
    free(s->part); free(s); free(data);
    if (c.fuse_dy_scale)
        fprintf(stderr,"dy_groups_checked=%zu dy_fp16_bitwise_equal=%zu\n",checked_groups,checked_groups*Tokens);
    if (c.fuse_dy_split) fprintf(stderr,"dy_group_scratch_bytes=0\n");
    else if (c.read_dy_source)
        fprintf(stderr,"dy_fp32_band_elements_checked=%zu\n",checked_groups*Tokens);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
