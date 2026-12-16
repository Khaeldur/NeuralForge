// Input-side companion to ffn_apple.m. All trainable parameters are downstream.
enum { RowWidth = SEQ+3*DIM, InputBytes = DIM*RowWidth*sizeof(_Float16),
       TableBytes = VOCAB*DIM*sizeof(_Float16), IDBytes = TrainWindows*SEQ*sizeof(uint16_t) };
_Static_assert(DIM==768 && SEQ==256 && VOCAB%SEQ==0 && VOCAB<=65536,"Unexpected input layout");

static id<MTLDevice> inputDevice;
static id<MTLCommandQueue> inputQueue;
static id<MTLLibrary> inputLibrary;
static id<MTLComputePipelineState> gatherPipeline, normPipeline;
static id<MTLBuffer> tokenIDs, normTable, rawEmbed, normWeight, inputs[2][TrainWindows];
static IOSurfaceRef inputSurfaces[2][TrainWindows];
static void *inputRequests[2][TrainWindows];
static bool prepared[TrainWindows];
enum { SDPA = 5, Projected = 6 };
static Kern *fixedKernel, *ropeKernel, *attentionKernels[2];
static void *ropeRequests[TrainWindows], *attentionRequests[2][TrainWindows];
static int activeVariant;
static int activeBank;

// Frozen, output-major Q, K, V are the 2304 filters of a single 1x1 conv.
// The only mutable program input is [1,768,1,256] normalized activations.
static size_t compile_projection(NSString *rotation, int variant, int woScale) {
    @autoreleasepool {
        bool sdpa=variant>=SDPA;
        Kern **target=sdpa?&attentionKernels[variant-SDPA]:(rotation?&ropeKernel:&fixedKernel);
        require_ok(!*target,"Duplicate fixed projection program");
        NSString *mil=[NSString stringWithFormat:MIL_HDR
            "    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x) {\n"
            "        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
            "        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1,1])];\n"
            "        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0,0,0,0])];\n"
            "        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1,1])];\n"
            "        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
            "        tensor<fp16, [%d,%d,1,1]> w = const()[name=string(\"w\"), val=tensor<fp16, [%d,%d,1,1]>"
            "(BLOBFILE(path=string(\"@model_path/weights/qkv.bin\"), offset=uint64(64)))];\n"
            "        tensor<fp16, [1,%d,1,%d]> y = conv(dilations=dl,groups=gr,pad=pd,pad_type=pt,"
            "strides=st,weight=w,x=x)[name=string(\"qkv\")];\n",
            DIM,SEQ,3*DIM,DIM,3*DIM,DIM,3*DIM,SEQ];
        mil=[mil stringByAppendingString:rotation?:@"    } -> (y);\n}\n"];
        const float *weights[]={model->q[0],model->k[0],model->v[0]};
        _Float16 *w=checked_zero(3*DIM*DIM*sizeof(*w));
        // With RoPE the convolution emits each Q/K head as [even, odd].
        // The shared permutation preserves dot products. V stays in native order.
        for (int j=0;j<3;j++) for (int d=0;d<DIM;d++) {
            int row=d;
            if (rotation && j!=2) {
                int k=d%HD;
                row=d-k+2*(k%(HD/2))+k/(HD/2);
            }
            cvt_f32_f16(w+(j*DIM+d)*DIM,weights[j]+row*DIM,DIM);
        }
        NSData *blob=build_blob_fp16(w,3*DIM*DIM);
        free(w);
        NSMutableDictionary *blobs=[@{@"@model_path/weights/qkv.bin":@{@"offset":@0,@"data":blob}} mutableCopy];
        size_t bytes=blob.length;
        if (rotation) {
            NSData *cosine=build_blob(&work->cos[0][0],HD/2,SEQ);
            NSData *sine=build_blob(&work->sin[0][0],HD/2,SEQ);
            blobs[@"@model_path/weights/cosine.bin"]=@{@"offset":@0,@"data":cosine};
            blobs[@"@model_path/weights/sine.bin"]=@{@"offset":@0,@"data":sine};
            bytes+=cosine.length+sine.length;
        }
        if (sdpa) {
            float mask[SEQ][SEQ]={0};
            for (int q=0;q<SEQ;q++) for (int k=q+1;k<SEQ;k++) mask[q][k]=-10000.f;
            NSData *causal=build_blob(&mask[0][0],SEQ,SEQ);
            blobs[@"@model_path/weights/mask.bin"]=@{@"offset":@0,@"data":causal};
            bytes+=causal.length;
        }
        if (variant==Projected) {
            // V retains native channel order. Each W_o row is one output filter.
            require_ok(woScale>0 && woScale<=1024 && !(woScale&(woScale-1)),"Invalid W_o scale");
            float *scaled=checked_zero(DIM*DIM*sizeof(float));
            float factor=woScale;
            vDSP_vsmul(model->o[0],1,&factor,scaled,1,DIM*DIM);
            NSData *wo=build_blob(scaled,DIM,DIM);
            free(scaled);
            blobs[@"@model_path/weights/wo.bin"]=@{@"offset":@0,@"data":wo};
            bytes+=wo.length;
        }
        *target=compile(mil,blobs,Tokens,sdpa?Tokens:3*Tokens);
        prefix_programs++;
        return bytes;
    }
}

size_t nf_fixed_program(void) {
    return compile_projection(nil,2,1);
}

size_t nf_rope_program(const char *suffix) {
    @autoreleasepool {
        NSString *body=[NSString stringWithUTF8String:suffix];
        require_ok(body && [body hasSuffix:@"    } -> (out);\n}\n"],"Missing rotation graph");
        return compile_projection(body,4,1);
    }
}

size_t nf_sdpa_program(const char *suffix) {
    @autoreleasepool {
        NSString *body=[NSString stringWithUTF8String:suffix];
        require_ok(body && [body hasSuffix:@"    } -> (out);\n}\n"],"Missing SDPA graph");
        return compile_projection(body,SDPA,1);
    }
}

size_t nf_wo_program(const char *suffix, int scale) {
    @autoreleasepool {
        NSString *body=[NSString stringWithUTF8String:suffix];
        require_ok([body containsString:@"@model_path/weights/wo.bin"] &&
                   [body hasSuffix:@"    } -> (out);\n}\n"],"Missing W_o graph");
        return compile_projection(body,Projected,scale);
    }
}

static id<MTLComputePipelineState> input_pipeline(NSString *name) {
    NSError *error=nil;
    id<MTLFunction> fn=[inputLibrary newFunctionWithName:name];
    require_ok(fn!=nil,"Missing input kernel");
    id<MTLComputePipelineState> state=[inputDevice newComputePipelineStateWithFunction:fn error:&error];
    if (!state) NSLog(@"%@",error);
    require_ok(state && state.maxTotalThreadsPerThreadgroup>=256,"Bad input pipeline");
    return state;
}

// Stage IDs just once like the corresponding MLX windows. Only the QKV weight
// suffix is immutable. Every sequence writes all 12 activation regions again.
size_t nf_input_base(const char *source) {
    @autoreleasepool {
        inputDevice=MTLCreateSystemDefaultDevice();
        inputQueue=[inputDevice newCommandQueue];
        NSError *error=nil;
        inputLibrary=[inputDevice newLibraryWithSource:[NSString stringWithUTF8String:source]
                        options:nil error:&error];
        if (!inputLibrary) NSLog(@"%@",error);
        require_ok(inputQueue && inputLibrary,"Cannot build Metal input kernels");
        tokenIDs=[inputDevice newBufferWithLength:IDBytes options:MTLResourceStorageModeShared];
        require_ok(tokenIDs!=nil,"Missing token buffer");
        for (int i=0;i<TrainWindows;i++)
            memcpy((uint16_t *)tokenIDs.contents+i*SEQ,batch[i].ids,SEQ*sizeof(uint16_t));
        return IDBytes;
    }
}

size_t nf_input_bank(int bank) {
    @autoreleasepool {
        require_ok((bank==0 || bank==1) && !inputs[bank][0],"Invalid input bank");
        Kern *program=bank?fixedKernel:prefix_kernel;
        size_t bytes=bank?Tokens*sizeof(_Float16):InputBytes, allocated=0;
        require_ok((program || (bank && attentionKernels[0])) && inputDevice,"Missing input program");
        IOSurfaceRef original=bank?NULL:program->ioIn;
        if (!bank) require_ok(!IOSurfaceLock(original,kIOSurfaceLockReadOnly,NULL),"Input template lock");
        for (int i=0;i<TrainWindows;i++) {
            IOSurfaceRef s=inputSurfaces[bank][i]=make_surface(bytes);
            require_ok(s && IOSurfaceGetAllocSize(s)>=bytes,"Input surface allocation");
            allocated+=IOSurfaceGetAllocSize(s);
            void *base=IOSurfaceGetBaseAddress(s);
            if (!bank) {
                require_ok(!IOSurfaceLock(s,0,NULL),"Input staging lock");
                memcpy(base,IOSurfaceGetBaseAddress(original),bytes);
                IOSurfaceUnlock(s,0,NULL);
            }
            IOSurfaceRef keeper=(IOSurfaceRef)CFRetain(s);
            inputs[bank][i]=[inputDevice newBufferWithBytesNoCopy:base length:bytes
                       options:MTLResourceStorageModeShared deallocator:^(void *p, NSUInteger n) {
                           (void)p; (void)n; CFRelease(keeper);
                       }];
            if (!inputs[bank][i]) CFRelease(keeper);
            require_ok(inputs[bank][i] && inputs[bank][i].contents==base,"Input Metal alias failed");
            if (program) {
                Kern view=*program;
                view.ioIn=s;
                view.ioOut=slots[i];
                inputRequests[bank][i]=make_request(&view,s);
                require_ok(inputRequests[bank][i]!=NULL,"Missing paired ANE request");
            }
            if (bank && ropeKernel) {
                Kern rotated=*ropeKernel;
                rotated.ioIn=s;
                rotated.ioOut=slots[i];
                ropeRequests[i]=make_request(&rotated,s);
                require_ok(ropeRequests[i]!=NULL,"Missing RoPE request");
            }
            // SDPA and SDPA+W_o run in disjoint, synchronized sequences.
            // They share the same 12 compact output surfaces.
            for (int j=0;bank && j<2;j++) {
                if (!attentionKernels[j]) continue;
                Kern compact=*attentionKernels[j];
                compact.ioIn=s;
                compact.ioOut=slots[TrainWindows+i];
                require_ok(compact.ioOut!=NULL,"Missing compact SDPA output");
                attentionRequests[j][i]=make_request(&compact,s);
                require_ok(attentionRequests[j][i]!=NULL,"Missing compact SDPA request");
            }
        }
        if (!bank) IOSurfaceUnlock(original,kIOSurfaceLockReadOnly,NULL);
        return allocated;
    }
}

size_t nf_input_open(const char *source) {
    size_t base=nf_input_base(source);
    return base+nf_input_bank(0);
}

size_t nf_input_table(void) {
    @autoreleasepool {
        gatherPipeline=input_pipeline(@"gather16");
        normTable=[inputDevice newBufferWithLength:TableBytes options:MTLResourceStorageModeShared];
        require_ok(normTable!=nil,"Missing FP16 table");
        // Preserve the original vDSP order and rounding for all vocabulary rows.
        uint16_t ids[SEQ];
        for (int base=0;base<VOCAB;base+=SEQ) {
            for (int t=0;t<SEQ;t++) ids[t]=base+t;
            embed_lookup(work->tmp,model->embed,ids,DIM,SEQ);
            rmsnorm(work->norm,work->tmp,model->att[0],DIM,SEQ);
            vDSP_mtrans(work->norm,1,work->tmp,1,SEQ,DIM);
            cvt_f32_f16((_Float16 *)normTable.contents+base*DIM,work->tmp,Tokens);
        }
        return TableBytes;
    }
}

size_t nf_input_direct(void) {
    @autoreleasepool {
        normPipeline=input_pipeline(@"normalize32");
        require_ok(normPipeline.threadExecutionWidth==32,"Expected 32 SIMD lanes");
        rawEmbed=[inputDevice newBufferWithBytes:model->embed length:sizeof(model->embed)
                  options:MTLResourceStorageModeShared];
        normWeight=[inputDevice newBufferWithBytes:model->att[0] length:sizeof(model->att[0])
                    options:MTLResourceStorageModeShared];
        require_ok(rawEmbed && normWeight,"Missing FP32 inputs");
        return rawEmbed.length+normWeight.length;
    }
}

// CPU submits a command buffer, never touches the activations. Completion is
// the producer/consumer fence before the first synchronous ANE evaluation.
static void pack_windows(int variant, int count, double *times) {
    @autoreleasepool {
        double start=ms();
        int direct=variant==1 || variant==3, bank=variant>=2;
        require_ok(count>0 && count<=TrainWindows && variant>=0 && variant<=Projected && inputs[bank][0] &&
                   (variant>=4 || inputRequests[bank][0]) &&
                   (variant!=4 || ropeRequests[0]) &&
                   (variant<SDPA || attentionRequests[variant-SDPA][0]),"Missing input bank");
        uint32_t stride=bank?SEQ:RowWidth;
        id<MTLCommandBuffer> cb=[inputQueue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        require_ok(enc!=nil,"Missing Metal encoder");
        [enc setComputePipelineState:direct?normPipeline:gatherPipeline];
        [enc setBuffer:direct?rawEmbed:normTable offset:0 atIndex:2];
        if (direct) [enc setBuffer:normWeight offset:0 atIndex:3];
        [enc setBytes:&stride length:sizeof(stride) atIndex:4];
        for (int i=0;i<count;i++) {
            require_ok(!used[i] && !prepared[i],"Unconsumed GPU input or output");
            [enc setBuffer:tokenIDs offset:i*SEQ*sizeof(uint16_t) atIndex:0];
            [enc setBuffer:inputs[bank][i] offset:0 atIndex:1];
            if (direct)
                [enc dispatchThreadgroups:MTLSizeMake(SEQ,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            else
                [enc dispatchThreadgroups:MTLSizeMake(DIM/16,SEQ/16,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        }
        [enc endEncoding];
        [cb commit];
        double submit=ms();
        [cb waitUntilCompleted];
        require_ok(cb.status==MTLCommandBufferStatusCompleted,"GPU input command failed");
        activeBank=bank;
        activeVariant=variant;
        for (int i=0;i<count;i++) prepared[i]=true;
        times[0]=ms()-start;
        times[1]=submit-start;
        times[2]=(cb.GPUEndTime-cb.GPUStartTime)*1000.;
    }
}

void nf_input_pack(int variant, double *times) {
    pack_windows(variant,TrainWindows,times);
}

// Reuse the same 12 SDPA surfaces only after the previous GPU fence.
// Each incoming row includes the last LM target, which never goes to ANE.
void nf_stream_pack(const uint16_t *ids, int count, double *times) {
    require_ok(ids && tokenIDs && count>0 && count<=TrainWindows,"Invalid stream");
    for (int i=0;i<count;i++) {
        require_ok(!prepared[i] && !used[i],"Stream slot busy");
        const uint16_t *row=ids+i*(SEQ+1);
        for (int t=0;t<=SEQ;t++) require_ok(row[t]<VOCAB,"Bad stream token");
        memcpy(batch[i].ids,row,sizeof(batch[i].ids));
        memcpy((uint16_t *)tokenIDs.contents+i*SEQ,row,SEQ*sizeof(*row));
    }
    pack_windows(SDPA,count,times);
}

void nf_input_project(int i, double *times) {
    @autoreleasepool {
        require_ok(i>=0 && i<TrainWindows && !used[i] && prepared[i],"Bad GPU input state");
        int j=activeVariant-SDPA;
        bool sdpa=j>=0, rotated=activeVariant==4;
        Kern view=*(sdpa?attentionKernels[j]:(rotated?ropeKernel:(activeBank?fixedKernel:prefix_kernel)));
        view.ioIn=inputSurfaces[activeBank][i];
        view.request=sdpa?attentionRequests[j][i]:(rotated?ropeRequests[i]:inputRequests[activeBank][i]);
        view.ioOut=slots[sdpa?TrainWindows+i:i];
        double start=ms();
        evaluate(&view);
        times[0]=0;
        times[1]=ms()-start;
        used[i]=true;
        prepared[i]=false;
        prefix_calls++;
    }
}

// Outside timing, test every causal boundary on the exact compiled kernel.
// The private scratch surfaces keep the published output immutable for MLX.
int nf_sdpa_causal(int i) {
    @autoreleasepool {
        require_ok(i>=0 && i<TrainWindows && activeVariant>=SDPA && activeVariant<=Projected && used[i],"Missing SDPA result");
        Kern *sdpaKernel=attentionKernels[activeVariant-SDPA];
        IOSurfaceRef original=inputSurfaces[1][i], baseline=slots[TrainWindows+i];
        IOSurfaceRef in=sdpaKernel->ioIn, out=sdpaKernel->ioOut;
        require_ok(!IOSurfaceLock(original,kIOSurfaceLockReadOnly,NULL) &&
                   !IOSurfaceLock(baseline,kIOSurfaceLockReadOnly,NULL),"SDPA audit lock");
        const _Float16 *src=IOSurfaceGetBaseAddress(original), *ref=IOSurfaceGetBaseAddress(baseline);
        _Float16 *x=IOSurfaceGetBaseAddress(in);
        const _Float16 *result=IOSurfaceGetBaseAddress(out);
        int tested=0;
        for (int cut=1;cut<SEQ;cut++) @autoreleasepool {
            require_ok(!IOSurfaceLock(in,0,NULL),"Mask test input lock");
            for (int d=0;d<DIM;d++) {
                memcpy(x+d*SEQ,src+d*SEQ,cut*sizeof(*x));
                memset(x+d*SEQ+cut,0,(SEQ-cut)*sizeof(*x));
            }
            IOSurfaceUnlock(in,0,NULL);
            evaluate(sdpaKernel);
            prefix_calls++;
            require_ok(!IOSurfaceLock(out,kIOSurfaceLockReadOnly,NULL),"Mask test output lock");
            bool changed=false;
            for (int d=0;d<DIM;d++) {
                require_ok(!memcmp(ref+d*SEQ,result+d*SEQ,cut*sizeof(*ref)),"Future token leaked into SDPA");
                changed|=ref[d*SEQ+cut]!=result[d*SEQ+cut];
            }
            IOSurfaceUnlock(out,kIOSurfaceLockReadOnly,NULL);
            require_ok(changed,"Mutation did not affect SDPA");
            tested++;
        }
        IOSurfaceUnlock(baseline,kIOSurfaceLockReadOnly,NULL);
        IOSurfaceUnlock(original,kIOSurfaceLockReadOnly,NULL);
        return tested;
    }
}

// Audit only. Compare the entire surface, including every frozen weight.
void nf_input_check(int i, double *out) {
    require_ok(i>=0 && i<TrainWindows && prepared[i],"Missing GPU input");
    nf_prefix_input(i);
    IOSurfaceRef a=prefix_kernel->ioIn, b=inputSurfaces[activeBank][i];
    require_ok(!IOSurfaceLock(a,kIOSurfaceLockReadOnly,NULL) &&
               !IOSurfaceLock(b,kIOSurfaceLockReadOnly,NULL),"GPU input verification lock");
    const _Float16 *ref=IOSurfaceGetBaseAddress(a), *got=IOSurfaceGetBaseAddress(b);
    double count=0, ss=0, diff=0, peak=0;
    int stride=activeBank?SEQ:RowWidth;
    for (int d=0;d<DIM;d++,ref+=RowWidth,got+=stride) {
        if (!activeBank) require_ok(!memcmp(ref+SEQ,got+SEQ,3*DIM*sizeof(*ref)),"QKV weight corruption");
        for (int t=0;t<SEQ;t++) {
            double x=ref[t], delta=(double)got[t]-x;
            count+=memcmp(&ref[t],&got[t],sizeof(*ref))!=0;
            ss+=x*x;
            diff+=delta*delta;
            peak=fmax(peak,fabs(delta));
        }
    }
    IOSurfaceUnlock(b,kIOSurfaceLockReadOnly,NULL);
    IOSurfaceUnlock(a,kIOSurfaceLockReadOnly,NULL);
    out[0]=count; out[1]=sqrt(diff/ss); out[2]=peak;
}

void nf_input_close(void) {
    @autoreleasepool {
        for (int b=0;b<2;b++) for (int i=0;i<TrainWindows;i++) {
            if (!inputs[b][i]) continue;
            if (b && ropeRequests[i]) {
                CFRelease(ropeRequests[i]);
                ropeRequests[i]=NULL;
            }
            for (int j=0;b && j<2;j++) if (attentionRequests[j][i]) {
                CFRelease(attentionRequests[j][i]);
                attentionRequests[j][i]=NULL;
            }
            if (inputRequests[b][i]) CFRelease(inputRequests[b][i]);
            inputRequests[b][i]=NULL;
            inputs[b][i]=nil;
            CFRelease(inputSurfaces[b][i]);
        }
        free_kern(fixedKernel);
        fixedKernel=NULL;
        free_kern(ropeKernel);
        ropeKernel=NULL;
        for (int j=0;j<2;j++) {
            free_kern(attentionKernels[j]);
            attentionKernels[j]=NULL;
        }
        tokenIDs=nil; normTable=nil; rawEmbed=nil; normWeight=nil;
        normPipeline=nil; gatherPipeline=nil; inputLibrary=nil; inputQueue=nil; inputDevice=nil;
    }
}
