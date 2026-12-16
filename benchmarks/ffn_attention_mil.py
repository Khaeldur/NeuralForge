"""MIL for two shared attention programs. All runtime weights are frozen in this test."""
from pathlib import Path

D, H, A, S = 768, 12, 64, 256
X = (D, 1, S)
T = (H, A, S)
P = (H, S, S)
TAP = 4*D + H*S


def tensor(shape):
    return "tensor<fp16, [1,%d,%d,%d]>" % shape


class Graph:
    def __init__(self, back, *, projection_tail=False):
        self.lines = []
        self.back = back
        inputs = [f"{tensor((D+4*D*D//S,1,S))} packed"]
        if back:
            inputs.append(f"{tensor((TAP,1,S))} tape")
        if not projection_tail:
            self.lines.append("    func main<ios18>(" + ", ".join(inputs) + ") {")
            self.constant("yes","bool","true")
        self.constant("no","bool","false")
        if not projection_tail:
            self.constant("row","int32","-1")
        self.constant("ch","int32","1")
        self.constant("axis","int32","2")
        if not projection_tail:
            self.constant("scale","fp16","0.125")
            self.constant("reduce","tensor<int32, [1]>","[-1]")
        for name in ("cosine","sine"):
            self.blob(name,(1,A//2,S))

    def op(self, name, shape, fn, args):
        typ = shape if isinstance(shape,str) else tensor(shape)
        self.lines.append(f'        {typ} {name} = {fn}({args})[name=string("{name}")];')
        return name

    def constant(self, name, typ, value):
        self.lines.append(f'        {typ} {name} = const()[name=string("{name}"), val={typ}({value})];')
        return name

    def blob(self, name, shape):
        return self.constant(name,tensor(shape),f'BLOBFILE(path=string("@model_path/weights/{name}.bin"), offset=uint64(64))')

    def vec(self, name, v):
        return self.constant(name,"tensor<int32, [4]>","["+",".join(map(str,v))+"]")

    def part(self, name, src, shape, start, row=0):
        self.vec(name+"b",(0,start,row,0))
        self.vec(name+"size",(1,*shape))
        return self.op(name,shape,"slice_by_size",f"x={src},begin={name}b,size={name}size")

    def view(self, name, src, shape):
        self.vec(name+"shape",(1,*shape))
        return self.op(name,shape,"reshape",f"shape={name}shape,x={src}")

    def mm(self, name, shape, a, b, tx=False, ty=False):
        flags = ("no","yes")
        return self.op(name,shape,"matmul",f"transpose_x={flags[tx]},transpose_y={flags[ty]},x={a},y={b}")

    def binary(self, name, shape, fn, a, b):
        return self.op(name,shape,fn,f"x={a},y={b}")

    def cat(self, name, shape, vals, axis="ch"):
        return self.op(name,shape,"concat",f"axis={axis},interleave=no,values=({','.join(vals)})")

    def rotate(self, prefix, src, heads=H):
        # Q and K projection rows are stored as even channels then odd channels per head.
        half = (heads,A//2,S)
        u = self.part(prefix+"u",src,half,0)
        v = self.part(prefix+"v",src,half,0,A//2)
        uc, vs, vc, us = [self.binary(prefix+n,half,"mul",x,c) for n,x,c in
                          (("uc",u,"cosine"),("vs",v,"sine"),("vc",v,"cosine"),("us",u,"sine"))]
        real = self.binary(prefix+"r",half,"add" if self.back else "sub",uc,vs)
        imag = self.binary(prefix+"i",half,"sub" if self.back else "add",vc,us)
        return self.cat(prefix,(heads,A,S),[real,imag],"axis")

    def sdpa(self):
        self.mm("scores",P,"q","k",tx=True)
        self.binary("scaled",P,"mul","scores","scale")
        self.blob("mask",(1,S,S))
        self.binary("masked",P,"add","scaled","mask")
        self.op("probs",P,"softmax","axis=row,x=masked")
        self.mm("attention",T,"v","probs",ty=True)

    def make(self, compact=False):
        self.part("x","packed",X,0)
        for i,k in enumerate("qkvo"):
            self.part(k+"weights","packed",(D*D//S,1,S),D+i*(D*D//S))
            self.view("w"+k,k+"weights",(1,D,D))
        self.view("input2","x",(1,D,S))
        if not self.back:
            for k in "qkv":
                mm = self.mm(k+"proj",(1,D,S),"w"+k,"input2")
                self.view(k+"pre" if k!="v" else k,mm,T)
                if k!="v":
                    self.rotate(k,k+"pre")
            self.sdpa()
            self.view("a2","attention",(1,D,S))
            self.mm("o2",(1,D,S),"wo","a2")
            outs = [self.view("of","o2",X)]
            outs += [self.view(k+"f",k,X) for k in "qkv"]
            outs += [self.view("pf","probs",(H*S,1,S))]
            self.cat("out",(TAP,1,S),outs)
        else:
            for i,k in enumerate("qkv",1):
                self.part(k+"tap","tape",X,i*D)
                self.view(k,k+"tap",T)
            self.part("ptap","tape",(H*S,1,S),4*D)
            self.view("probs","ptap",P)
            self.mm("da2",(1,D,S),"wo","input2",tx=True)
            self.view("da","da2",T)
            self.mm("dv",T,"da","probs")
            self.mm("dp",P,"da","v",tx=True)
            self.binary("pdp",P,"mul","probs","dp")
            self.op("dot",(H,S,1),"reduce_sum","x=pdp,axes=reduce,keep_dims=yes")
            self.binary("delta",P,"sub","dp","dot")
            self.binary("raw",P,"mul","probs","delta")
            self.binary("ds",P,"mul","raw","scale")
            self.mm("dqrot",T,"k","ds",ty=True)
            self.mm("dkrot",T,"q","ds")
            for k in "qkv":
                if k!="v":
                    self.rotate("d"+k,"d"+k+"rot")
                self.view("d"+k+"2","d"+k,(1,D,S))
                self.mm("dx"+k,(1,D,S),"w"+k,"d"+k+"2",tx=True)
            self.binary("dxqk",(1,D,S),"add","dxq","dxk")
            self.binary("dx2",(1,D,S),"add","dxqk","dxv")
            if compact:
                self.view("out","dx2",X)
            else:
                outs = [self.view(k+"f",k,X) for k in ("dx2","dq","dk","dv","da")]
                self.cat("out",(5*D,1,S),outs)
        names = [line.split(" = ")[0].split()[-1] for line in self.lines[1:]]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate MIL identifier")
        return "\n".join(self.lines+["    } -> (out);","}",""])


def projection_rope(sdpa=False, *, wo=False):
    # y is the frozen convolution output. Rotate all 24 Q/K heads in one graph.
    if wo and not sdpa:
        raise ValueError("W_o needs SDPA output")
    g=Graph(False,projection_tail=True)
    g.part("qkraw","y",(2*D,1,S),0)
    g.part("values","y",X,2*D)
    g.view("qkin","qkraw",(2*H,A,S))
    g.rotate("rot","qkin",heads=2*H)
    if sdpa:
        g.constant("yes","bool","true")
        g.constant("row","int32","-1")
        g.constant("scale","fp16","0.125")
        g.part("q","rot",T,0)
        g.part("k","rot",T,H)
        g.view("v","values",T)
        g.sdpa()
        if wo:
            g.view("context","attention",X)
            g.constant("wo",f"tensor<fp16, [{D},{D},1,1]>",
                       'BLOBFILE(path=string("@model_path/weights/wo.bin"), offset=uint64(64))')
            g.op("out",X,"conv","dilations=dl,groups=gr,pad=pd,pad_type=pt,strides=st,weight=wo,x=context")
        else:
            g.view("out","attention",X)
    else:
        g.view("qkout","rot",(2*D,1,S))
        g.cat("out",(3*D,1,S),["qkout","values"])
    return "\n".join(g.lines+["    } -> (out);","}",""])


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "build"
    folder.mkdir(exist_ok=True)
    for name in ("forward","backward","compact"):
        (folder/f"attention_{name}.mil").write_text(Graph(name!="forward").make(name=="compact"))

