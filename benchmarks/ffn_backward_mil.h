#pragma once
// One dynamic ANE request. Use the same channel-first order as the CLI.
// Split flat W2 and dffn into H equal chunks, then restore their shapes
// in MIL. No padding or CPU transpose.
// Only legacy packed-dy graphs use Chunk. Keep their row width vector-aligned
// at compile time. Reject unrepresentable layouts before creating such a graph.
enum { Chunk = ((Tokens+8*HIDDEN-1)/(8*HIDDEN))*8, GradStride = Chunk + 3*DIM,
       Stride = 2*SEQ + GradStride };

static void reshape(NSMutableString *m, const char *to, const char *from, int channels, int rows, int cols) {
    [m appendFormat:
        @"        tensor<int32, [4]> s_%s = const()[name=string(\"s_%s\"), val=tensor<int32, [4]>([1,%d,%d,%d])];\n"
         "        tensor<fp16, [1,%d,%d,%d]> %s = reshape(shape=s_%s,x=%s)[name=string(\"%s\")];\n",
        to,to,channels,rows,cols,channels,rows,cols,to,to,from,to];
}

static void field(NSMutableString *m, const char *name, int start, int width) {
    [m appendFormat:
        @"        tensor<int32, [4]> b_%s = const()[name=string(\"b_%s\"), val=tensor<int32, [4]>([0,0,0,%d])];\n"
         "        tensor<int32, [4]> n_%s = const()[name=string(\"n_%s\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
         "        tensor<fp16, [1,%d,1,%d]> %s = slice_by_size(x=x,begin=b_%s,size=n_%s)[name=string(\"%s\")];\n",
        name,name,start,name,name,HIDDEN,width,HIDDEN,width,name,name,name,name];
}

static void transpose_product(NSMutableString *m, const char *dst, const char *w, const char *a, int rows) {
    [m appendFormat:
        @"        tensor<fp16, [1,1,%d,%d]> %s = matmul(transpose_x=bt,transpose_y=bf,x=%s,y=%s)[name=string(\"%s\")];\n",
        rows,SEQ,dst,w,a,dst];
}

static void channel_slice(NSMutableString *m, const char *source, const char *name, int channel, int count) {
    [m appendFormat:
        @"        tensor<int32, [4]> b_%s = const()[name=string(\"b_%s\"), val=tensor<int32, [4]>([0,%d,0,0])];\n"
         "        tensor<int32, [4]> n_%s = const()[name=string(\"n_%s\"), val=tensor<int32, [4]>([1,%d,1,%d])];\n"
         "        tensor<fp16, [1,%d,1,%d]> %s = slice_by_size(x=%s,begin=b_%s,size=n_%s)[name=string(\"%s\")];\n",
        name,name,channel,name,name,count,SEQ,count,SEQ,name,source,name,name,name];
}

static void activation_slice(NSMutableString *m, const char *name, int channel) {
    channel_slice(m,"y",name,channel,HIDDEN);
}

static NSString *fused_backward_mil(int activation_channels, bool shared_dy) {
    require_ok(shared_dy || Chunk*HIDDEN==Tokens,"Use shared dy for uneven FFN rows");
    bool shared_h=activation_channels!=0;
    NSMutableString *m = [NSMutableString stringWithString:MIL_HDR];
    if (shared_dy)
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x, tensor<fp16, [1,%d,1,%d]> y, tensor<fp16, [1,%d,1,%d]> z) {\n",
                        HIDDEN,3*DIM,activation_channels,SEQ,DIM+HIDDEN,SEQ];
    else if (shared_h)
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x, tensor<fp16, [1,%d,1,%d]> y) {\n",
                        HIDDEN,GradStride,activation_channels,SEQ];
    else
        [m appendFormat:@"    func main<ios18>(tensor<fp16, [1,%d,1,%d]> x) {\n", HIDDEN, Stride];
    [m appendString:
        @"        bool bt = const()[name=string(\"bt\"), val=bool(true)];\n"
         "        bool bf = const()[name=string(\"bf\"), val=bool(false)];\n"
         "        fp16 one = const()[name=string(\"one\"), val=fp16(1.0)];\n"];
    if (shared_h) {
        activation_slice(m,"h1",DIM);
        activation_slice(m,"h3",DIM+HIDDEN);
    } else {
        field(m,"h1",0,SEQ);
        field(m,"h3",SEQ,SEQ);
    }
    int start=shared_h ? 0 : 2*SEQ;
    if (shared_dy) {
        // The dW2 input is z = [dy, gate]. No dy chunks in the weight rows.
        channel_slice(m,"z","grad",0,DIM);
    } else {
        field(m,"grad",start,Chunk);
        start+=Chunk;
    }
    field(m,"w1",start,DIM);
    field(m,"w2",start+DIM,DIM);
    field(m,"w3",start+2*DIM,DIM);
    reshape(m,"w2m","w2",1,DIM,HIDDEN);
    reshape(m,"dy","grad",1,DIM,SEQ);
    transpose_product(m,"dgm","w2m","dy",HIDDEN);
    reshape(m,"dg","dgm",HIDDEN,1,SEQ);

    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> sig = sigmoid(x=h1)[name=string(\"sg\")];\n", HIDDEN, SEQ];
    const struct { const char *dst, *op, *x, *y; } ops[] = {
        {"oms","sub","one","sig"}, {"hs","mul","h1","oms"}, {"factor","add","one","hs"},
        {"slope","mul","sig","factor"}, {"tmp","mul","dg","h3"}, {"dh1","mul","tmp","slope"},
        {"silu","mul","h1","sig"}, {"dh3","mul","dg","silu"}
    };
    for (size_t i = 0; i < sizeof(ops)/sizeof(ops[0]); ++i)
        [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> %s = %s(x=%s,y=%s)[name=string(\"%s\")];\n",
            HIDDEN,SEQ,ops[i].dst,ops[i].op,ops[i].x,ops[i].y,ops[i].dst];
    reshape(m,"w1m","w1",1,HIDDEN,DIM);
    reshape(m,"w3m","w3",1,HIDDEN,DIM);
    reshape(m,"d1","dh1",1,HIDDEN,SEQ);
    reshape(m,"d3","dh3",1,HIDDEN,SEQ);
    transpose_product(m,"a","w1m","d1",DIM);
    transpose_product(m,"b","w3m","d3",DIM);
    [m appendFormat:@"        tensor<fp16, [1,1,%d,%d]> dxm = add(x=a,y=b)[name=string(\"dxm\")];\n",DIM,SEQ];
    reshape(m,"dx","dxm",DIM,1,SEQ);
    [m appendString:@"        int32 cax = const()[name=string(\"cax\"), val=int32(1)];\n"];
    [m appendFormat:@"        tensor<fp16, [1,%d,1,%d]> out = concat(axis=cax,interleave=bf,values=(dx,dh1,dh3))[name=string(\"out\")];\n",DIM+2*HIDDEN,SEQ];
    [m appendString:@"    } -> (out);\n}\n"];
    return replace_sigmoid(m);
}
