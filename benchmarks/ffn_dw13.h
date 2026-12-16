#pragma once
// For each group compute [dh1; dh3] @ norm^T. The output contains two
// contiguous HIDDEN x DIM matrices, with dW1 first. dW2 stays independent.

static NSString *finish_direct_dw(NSMutableString *m, int left, int right);

// [dh1; dh3] @ norm^T and dy @ gate^T share this channel-first graph.
// A shared backward output has space for norm *before* dh1 and dh3.
static NSString *direct_dw_mil(int left, int right, bool norm_first) {
    NSMutableString *m = [NSMutableString stringWithString:MIL_HDR];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x) {\n",
                    left+right,SEQ];
    for (int i=0; i<2; ++i) {
        int rows=i ? right : left;
        int offset=norm_first ? (i ? 0 : right) : i*left;
        const char *name=left==DIM ? (i ? "gate" : "dy") : (i ? "norm" : "dh");
        [m appendFormat:
            @"        tensor<int32, [4]> start%d = const()[name=string(\"start%d\"), val=tensor<int32, [4]>([0,%d,0,0])];\n"
             "        tensor<int32, [4]> size%d = const()[name=string(\"size%d\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
             "        tensor<fp16, [1,%d,1,%d]> %s = slice_by_size(x=x,begin=start%d,size=size%d)[name=string(\"%s\")];\n",
            i,i,offset, i,i,rows,SEQ, rows,SEQ,name,i,i,name];
        reshape(m,i ? "b" : "a",name,1,rows,SEQ);
    }
    return finish_direct_dw(m,left,right);
}

static NSString *shared_gate_mil(bool split) {
    NSMutableString *m=[NSMutableString stringWithString:MIL_HDR];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x, tensor<fp16, [1,%d,1,%d]> y) {\n",
                    DIM,SEQ,split ? HIDDEN : DIM+3*HIDDEN,SEQ];
    // x is only dy. y is either gate itself or [x_next, h1, h3, gate].
    reshape(m,"a","x",1,DIM,SEQ);
    if (!split) activation_slice(m,"gate",DIM+2*HIDDEN);
    reshape(m,"b",split ? "y" : "gate",1,HIDDEN,SEQ);
    return finish_direct_dw(m,DIM,HIDDEN);
}

static NSString *finish_direct_dw(NSMutableString *m, int left, int right) {
    [m appendFormat:
        @"        bool tx = const()[name=string(\"tx\"), val=bool(false)];\n"
         "        bool ty = const()[name=string(\"ty\"), val=bool(true)];\n"
         "        tensor<fp16, [1,1,%d,%d]> dw = matmul(transpose_x=tx,transpose_y=ty,x=a,y=b)[name=string(\"dw\")];\n",
         left,right];
    reshape(m,"out","dw",left,1,right);
    [m appendString:@"    } -> (out);\n}\n"];
    return m;
}

static Kern *compile_dw2(DW2Layout layout, IOSurfaceRef source) {
    if (layout==SharedGateDW2 || layout==SplitGateDW2) {
        bool split=layout==SplitGateDW2;
        Kern *k=compile(shared_gate_mil(split),@{},Tokens,W2_SZ);
        bind_forward_output(k,source,split ? Wide : Tokens+3*Wide,NULL,NULL);
        return k;
    }
    NSString *mil = layout==TransposedDW2 ? gen_dyn_matmul_mil(SEQ,DIM,HIDDEN)
                                         : direct_dw_mil(DIM,HIDDEN,false);
    return compile(mil,@{},Tokens+Wide,W2_SZ);
}

static Kern *compile_dw13(DWLayout layout) {
    if (layout==SeparateDW)
        return compile(gen_dyn_matmul_mil(SEQ,HIDDEN,DIM),@{},SEQ*(DIM+HIDDEN),W1_SZ);
    NSString *mil = layout==DirectDW ? direct_dw_mil(2*HIDDEN,DIM,false) : gen_dyn_matmul_mil(SEQ,2*HIDDEN,DIM);
    return compile(mil,@{},SEQ*(DIM+2*HIDDEN),W1_SZ+W3_SZ);
}

static Kern *compile_shared_dw13(Kern *back) {
    Kern *k=compile(direct_dw_mil(2*HIDDEN,DIM,true),@{},GradSize,W1_SZ+W3_SZ);
    IOSurfaceRef surface=back->ioOut;
    require_ok(IOSurfaceGetAllocSize(surface)==IOSurfaceGetAllocSize(k->ioIn) &&
               IOSurfaceGetAllocSize(surface)>=GradSize*sizeof(_Float16),"Invalid shared surface size");
    // Both kernels own their surface reference. Bind the consumer only once.
    void *request=make_request(k,surface);
    require_ok(request!=NULL,"Cannot bind backward output to dW13");
    CFRelease(k->request);
    CFRelease(k->ioIn);
    k->ioIn=(IOSurfaceRef)CFRetain(surface);
    k->request=request;
    return k;
}

static const _Float16 *lock_dh(IOSurfaceRef surface) {
    require_ok(IOSurfaceLock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dh lock failed");
    const _Float16 *src=IOSurfaceGetBaseAddress(surface);
    return src+Tokens;
}

static void unlock_dh(IOSurfaceRef surface) {
    require_ok(IOSurfaceUnlock(surface,kIOSurfaceLockReadOnly,NULL)==0,"dh unlock failed");
}

static void joint_weight_product(Chain c, const Grad *g, ChainBuffers *buf, Time *time) {
    Kern *k=c.dw13;
    if (c.layout==DirectDW) {
        _Float16 *p=lock_input(k);
        if (c.dh_layout!=SharedDH16) {
            double start=ms();
            if (c.dh_layout==CopyDH16) {
                IOSurfaceRef src=c.back.first->ioOut;
                size_t bytes=2*Wide*sizeof(*p);
                memcpy(p,lock_dh(src),bytes);
                unlock_dh(src);
                time->dh_copy_bytes+=bytes;
            } else {
                cvt_f32_f16(p,g->dh1,Wide);
                cvt_f32_f16(p+Wide,g->dh3,Wide);
                time->dh_converted+=2*Wide;
            }
            time->dh_write+=ms()-start;
            p+=2*Wide;
        }
        // In shared mode dx was already read. Replace just that prefix with
        // norm, leaving the following two FP16 matrices in place for ANE.
        cvt_f32_f16(p,buf->norm,Tokens);
    } else {
        // Keep the original transposed layout, sharing a single norm^T.
        // The output scratch area is available until the request is sent.
        vDSP_mtrans(g->dh1,1,buf->at,1,SEQ,HIDDEN);
        vDSP_mtrans(g->dh3,1,c.product,1,SEQ,HIDDEN);
        vDSP_mtrans(buf->norm,1,buf->bt,1,SEQ,DIM);
        _Float16 *p=lock_input(k);
        for (int i=0; i<SEQ; ++i) {
            _Float16 *row=p+i*(DIM+2*HIDDEN);
            cvt_f32_f16(row,buf->bt+i*DIM,DIM);
            cvt_f32_f16(row+DIM,buf->at+i*HIDDEN,HIDDEN);
            cvt_f32_f16(row+DIM+HIDDEN,c.product+i*HIDDEN,HIDDEN);
        }
    }
    unlock_input(k);
    dispatch_ane(k,time);
}
