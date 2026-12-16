"""Same Stories110M checkpoint, token windows, FFN updates and CPU scorer."""
import argparse
import csv
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import struct
import sys
import time
import mlx.core as mx
from ffn_sizes import ROOT, MODELS

WEIGHTS = ROOT.parent / "models/stories110M.bin"
CORPUS = ROOT.parent / "vendor/ANE/training/tinystories_data00.bin"
NAMES = ["mlx_gpu", "accelerate", "dyband16", "last16"]
bridge = ("ffn_apple" if os.environ.get("NF_APPLE")=="1" else
          "ffn_attention" if os.environ.get("NF_ATTENTION")=="1" else "ffn_standard")
native = ct.CDLL(str(ROOT / "build" / (bridge+".dylib")))
for name, ret, args in [
    ("prepare", ct.c_double, [ct.c_char_p, ct.c_char_p]),
    ("reset", None, [ct.c_int]),
    ("tokens", None, [ct.c_int, ct.POINTER(ct.c_uint16)]),
    ("native_step", ct.c_double, [ct.c_int]),
    ("copy_ffn", None, [ct.c_int, ct.c_char_p, ct.c_size_t]),
    ("score", ct.c_double, [ct.POINTER(ct.c_int)]),
    ("done", None, []),
]:
    fn = getattr(native, "nf_"+name)
    fn.restype, fn.argtypes = ret, args


def require(value, message):
    if not value:
        raise ValueError(message)


def make_mlx(pipeline=False, *, packed=False, experiment=False, loss_factory=None, prefix_rotated=False,
             projection_scale=None, training_ids=None, learning_rate=1e-5):
    require(math.isfinite(learning_rate) and learning_rate>0,"Invalid learning rate")
    with WEIGHTS.open("rb") as f:
        d, h, layers, heads, kv, vocab, ctx = struct.unpack("<7i", f.read(28))
        require((d,h,layers,heads,kv,vocab,ctx) == (768,2048,12,12,12,32000,1024), "Unexpected model")

        def read(*shape):
            buf = bytearray(math.prod(shape)*4)
            require(f.readinto(buf) == len(buf), "Short model")
            return mx.array(memoryview(buf).cast("f")).reshape(*shape)

        embed = read(vocab, d)
        att = [read(d) for _ in range(layers)]
        q, k, v, o = [[read(d,d) for _ in range(layers)] for _ in range(4)]
        norm = [read(d) for _ in range(layers)]
        ffn = [[read(*shape) for _ in range(layers)] for shape in ((h,d),(d,h),(h,d))]
        initial = [w for layer in zip(*ffn) for w in layer]
        final = read(d)
    hd = d//heads
    def pack(params):
        if not packed:
            return params
        out = []
        for i in range(0,len(params),3):
            out.extend((mx.concatenate((params[i],params[i+2]),axis=0),params[i+1]))
        return out

    def unpack(params):
        if not packed:
            return params
        out = []
        for i in range(0,len(params),2):
            w1,w3 = mx.split(params[i],2,axis=0)
            out.extend((w1,params[i+1],w3))
        return out

    if packed:
        initial = pack(initial)
        qkv = [mx.concatenate((a,b,c),axis=0) for a,b,c in zip(q,k,v)]
        mx.eval(qkv)
    windows, bias = [], []
    for i in range(12 if training_ids is None else len(training_ids)):
        if training_ids is None:
            ids = (ct.c_uint16*257)()
            native.nf_tokens(i, ids)
        else:
            ids = training_ids[i]
            require(len(ids)==257 and 0<=min(ids)<=max(ids)<vocab,"Invalid training window")
        windows.append(mx.array(list(ids), dtype=mx.int32))
        bias.append(mx.array([1-0.9**(i+1), 1-0.999**(i+1)], dtype=mx.float32))
    mx.eval(embed,att,q,k,v,o,norm,initial,final,windows,bias)

    def loss(p, ids, *prefix):
        x = embed[ids[:-1]]
        for i in range(layers):
            supplied = i==0 and bool(prefix)
            # MLX compiles a separate graph for the single-matrix SDPA surface.
            attended = supplied and prefix[0].shape==(1,d,256)
            if not supplied:
                z = mx.fast.rms_norm(x, att[i], 1e-5)
            def project(w):
                return (z @ w.T).reshape(1,256,heads,hd).transpose(0,2,1,3)
            def rope(a):
                return mx.fast.rope(a, hd, traditional=True, base=10000., scale=1., offset=0)
            if attended:
                context = prefix[0][0].T.astype(mx.float32)
            elif supplied:
                # Rotated prefixes preserve Q/K dot products in the same split basis.
                data = prefix[0].astype(mx.float32)
                query, key, value = [data[j].T.reshape(1,256,heads,hd).transpose(0,2,1,3)
                                     for j in range(3)]
            elif packed:
                projections = (z @ qkv[i].T).reshape(256,3,heads,hd).transpose(1,2,0,3)
                query, key, value = mx.split(projections,3,axis=0)
            else:
                query, key, value = project(q[i]), project(k[i]), project(v[i])
            if not attended:
                if not (supplied and prefix_rotated):
                    query,key=rope(query),rope(key)
                a = mx.fast.scaled_dot_product_attention(query,key,value,
                                                         scale=hd**-0.5, mask="causal")
                context = a.transpose(0,2,1,3).reshape(256,d)
            # Only the first layer can supply an already projected residual.
            if attended and projection_scale is not None:
                x = x + context * (1.0/projection_scale)
            else:
                x = x + context @ o[i].T
            z = mx.fast.rms_norm(x, norm[i], 1e-5)
            if packed:
                w13,w2 = p[2*i:2*i+2]
                y,up = mx.split(z @ w13.T,2,axis=-1)
            else:
                w1,w2,w3 = p[3*i:3*i+3]
                y,up = z @ w1.T, z @ w3.T
            x = x + (y*mx.sigmoid(y)*up) @ w2.T
        logits = mx.fast.rms_norm(x, final, 1e-5) @ embed.T
        selected = mx.take_along_axis(logits, ids[1:,None], axis=1).squeeze(1)
        return mx.mean(mx.logsumexp(logits, axis=1)-selected)

    if loss_factory is not None:
        require(not packed, "External model expects separate Q, K, V and FFN matrices")
        loss = loss_factory(embed,att,q,k,v,o,norm,final)
    grad = mx.value_and_grad(loss)

    @mx.compile
    def update(params, m, v2, ids, bc, *prefix):
        value, grads = grad(params, ids, *prefix)
        m = [0.9*a + 0.1*g for a,g in zip(m,grads)]
        v2 = [0.999*a + 0.001*g*g for a,g in zip(v2,grads)]
        params = [p - learning_rate*(a/bc[0])/(mx.sqrt(b/bc[1])+1e-8) for p,a,b in zip(params,m,v2)]
        return value, params, m, v2

    def start():
        state = (initial, [mx.zeros_like(p) for p in initial], [mx.zeros_like(p) for p in initial])
        mx.eval(state)
        mx.synchronize()
        return state

    def step(state, i):
        val, *new = update(*state, windows[i], bias[i])
        mx.eval(val,new)
        mx.synchronize()
        return val.item(), new

    def copy(state):
        for j, p in enumerate(unpack(state[0])):
            require(p.dtype == mx.float32, "Unexpected MLX dtype")
            data = memoryview(p).tobytes()
            native.nf_copy_ffn(j, data, len(data))

    if experiment:
        @mx.compile
        def all_gradients(params, ids, *prefix):
            return grad(params,ids,*prefix)[1]

        def inspect(reference_state,i,*prefix,already_packed=False):
            params=reference_state[0] if already_packed else pack(reference_state[0])
            return unpack(all_gradients(params,windows[i],*prefix))

        def schedule(state,i,extras,kind):
            val,*new = update(*state,windows[i],bias[i],*extras)
            if kind=="sync":
                mx.eval(val,new)
                mx.synchronize()
            elif kind=="async":
                mx.async_eval(val,new)
            return val,new
        return start, schedule, copy, inspect

    if pipeline:
        def enqueue(state, i, *prefix):
            val, *new = update(*state, windows[i], bias[i], *prefix)
            mx.async_eval(val,new)
            return val, new

        def gradients(state, i, qkv):
            _, a = grad(state[0], windows[i])
            _, b = grad(state[0], windows[i], qkv)
            return mx.stack([mx.sqrt(mx.sum((x-y)**2)/mx.sum(x*x)) for x,y in zip(a,b)]).tolist()
        return start, step, copy, enqueue, gradients
    return start, step, copy


def score():
    correct = ct.c_int()
    nll = native.nf_score(ct.byref(correct))
    require(math.isfinite(nll), "Invalid held-out NLL")
    return nll, correct.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    require(mx.metal.is_available(), "Missing GPU")
    mx.set_default_device(mx.gpu)
    require(hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == MODELS["110M"][0], "Weights changed")
    require(hashlib.sha256(CORPUS.read_bytes()).hexdigest() ==
            "8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1", "Corpus changed")
    ms = native.nf_prepare(os.fsencode(WEIGHTS), os.fsencode(CORPUS))
    print("MLX",mx.__version__,mx.default_device(),"ANE compile_ms",ms, file=sys.stderr)
    start, gpu_step, copy = make_mlx()
    native.nf_reset(0)
    initial = score()
    require(abs(initial[0]-0.6619872132)<1e-6 and initial[1]==797, "Initial CPU score")
    state = start()
    copy(state)
    require(score()==initial, "Different initial FFN")
    print("initial",initial,file=sys.stderr)
    first = []
    for mode,name in enumerate(NAMES):
        native.nf_reset(mode)
        if mode==0:
            loss,state = gpu_step(state,0)
            copy(state)
        else:
            loss = native.nf_native_step(1)
        validation = score()
        first.append(loss)
        print("warmup",name,loss,validation,file=sys.stderr,flush=True)
    require(max(first)-min(first)<0.002 and abs(first[0]-first[1])<1e-5, "First loss mismatch")
    if smoke:
        native.nf_done()
        return
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","step","tokens","step_ms","train_nll","valid_nll","correct"])
    # Balanced ordering. Each method occupies every position once.
    for rnd,order in enumerate(((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)),1):
        for position,mode in enumerate(order,1):
            native.nf_reset(mode)
            if mode==0:
                state = start()
            times, losses = [], []
            for i in range(12):
                before = time.perf_counter_ns()
                if mode==0:
                    loss,state = gpu_step(state,i)
                else:
                    loss = native.nf_native_step(i+1)
                times.append((time.perf_counter_ns()-before)/1e6)
                require(math.isfinite(loss), "Training error")
                losses.append(loss)
            if mode==0:
                copy(state)
            nll, correct = score()
            if mode>=2:
                require(abs(nll-0.662120258)<1e-6 and correct==799, "ANE archive mismatch")
            for i,(elapsed,loss) in enumerate(zip(times,losses),1):
                writer.writerow([rnd,position,NAMES[mode],i,i*256,elapsed,loss,
                                 nll if i==12 else "",correct if i==12 else ""])
            sys.stdout.flush()
            print(rnd,NAMES[mode],sum(times),nll,correct,file=sys.stderr,flush=True)
    native.nf_done()
    print("PASS",file=sys.stderr)


if __name__ == "__main__":
    main()
