"""Time the entire MLX training sequence, including ANE input and output copies."""
import csv
import ctypes as ct
import hashlib
import math
import os
import sys
import time

from ffn_attention import ROOT, WEIGHTS, MODELS, CORPUS, native, make_mlx, mx, require, score, log

native.nf_prefix_init.argtypes = [ct.c_char_p, ct.c_char_p]
native.nf_prefix_init.restype = ct.c_double
native.nf_prefix.argtypes = [ct.c_int, ct.POINTER(ct.c_float), ct.c_int]
native.nf_prefix.restype = None
native.nf_prefix_end.restype = ct.c_int


def project(i, check=False):
    # Fresh storage for each pending window. Never reuse a buffer being read by MLX.
    buf = bytearray(3*768*256*4)
    native.nf_prefix(i,(ct.c_float*(3*768*256)).from_buffer(buf),check)
    return mx.array(memoryview(buf).cast("f")).reshape(3,768,256)


def main():
    require(mx.metal.is_available(),"Missing Metal device")
    mx.set_default_device(mx.gpu)
    require(hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==MODELS["110M"][0],"Unexpected model")
    require(hashlib.sha256(CORPUS.read_bytes()).hexdigest()==
            "8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1","Unexpected samples")
    log("MLX",mx.__version__,mx.default_device(),"prefix_setup_ms",
        native.nf_prefix_init(os.fsencode(WEIGHTS),os.fsencode(CORPUS)))
    native.nf_reset(0)
    start,step,copy,enqueue,gradients = make_mlx(pipeline=True)
    state = start()
    copy(state)
    initial = score()
    require(abs(initial[0]-0.6619872132)<1e-6 and initial[1]==797,"Unexpected initial score")
    log("initial",*initial)
    worst = 0.
    for i in range(12):
        qkv = project(i,True)
        errors = gradients(state,i,qkv)
        require(len(errors)==36 and all(math.isfinite(x) for x in errors),"Invalid gradient check")
        log("gradients",i,*errors)
        worst = max(worst,max(errors))
        _,state = step(state,i)
    log("max_gradient_l2",worst)
    hybrid = worst<=0.005
    if hybrid:
        val,state = enqueue(start(),0,project(0))
        mx.eval(val,state)
        mx.synchronize()
    else:
        log("Hybrid excluded by gradient threshold")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","ms","nll","correct","train_nll","prefix_calls"])
    baseline = None
    orders = [(0,1,2),(2,1,0),(1,0,2),(2,0,1),(0,2,1),(1,2,0)]
    labels = ["sync","async","async_ane"]
    for rnd,order in enumerate(orders,1):
        for pos,mode in enumerate(order,1):
            if mode==2 and not hybrid:
                continue
            state = start()
            pending = []
            begin = time.perf_counter_ns()
            for i in range(12):
                if mode==0:
                    val,state = step(state,i)
                elif mode==1:
                    val,state = enqueue(state,i)
                else:
                    val,state = enqueue(state,i,project(i))
                pending.append(val)
            if mode:
                mx.eval(pending,state)
                mx.synchronize()
                pending = [val.item() for val in pending]
            elapsed = (time.perf_counter_ns()-begin)/1e6
            require(all(map(math.isfinite,pending)), "Nonfinite loss")
            copy(state)
            nll,correct = score()
            if baseline is None:
                baseline = (pending,nll,correct)
            if mode!=2:
                require((pending,nll,correct)==baseline,"Async changed the MLX result")
            log("run",rnd,labels[mode],elapsed,nll,correct)
            if rnd==1:
                log("answers",labels[mode])
                native.nf_answers(os.fsencode(ROOT.parent/"models/tokenizer.bin"))
            writer.writerow([rnd,pos,labels[mode],elapsed,nll,correct,sum(pending)/12,12 if mode==2 else 0])
            sys.stdout.flush()
    calls = native.nf_prefix_end()
    require(calls==12+int(hybrid)*(1+12*len(orders)), "Unexpected ANE call count")
    log("prefix_calls",calls,"PASS")


if __name__=="__main__":
    main()
