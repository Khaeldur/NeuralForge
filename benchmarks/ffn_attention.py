"""Attention on ANE vs CPU with the same FFN backend, plus MLX GPU."""
import argparse
import ctypes as ct
import csv
import hashlib
import math
import os
import sys
import time

os.environ["NF_ATTENTION"] = "1"
from ffn_standard import (ROOT, WEIGHTS, CORPUS, MODELS, native, mx, require, score, make_mlx)

LABEL = {0:"mlx_gpu", 2:"dyband16", 4:"attention16"}
for name, ret, args in [
    ("attention_init", ct.c_double, [ct.c_char_p, ct.c_int, ct.c_int]),
    ("first_ane", None, [ct.c_int]),
    ("cost", None, [ct.POINTER(ct.c_double)]),
    ("diagnostics", ct.c_int, [ct.c_int]),
    ("answers", None, [ct.c_char_p]),
    ("attention_end", None, []),
]:
    fn = getattr(native, "nf_"+name)
    fn.restype, fn.argtypes = ret, args


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def compare(first):
    require(1<=first<12, "All-ANE mode is for diagnostics only")
    native.nf_first_ane(first)
    LABEL[4] = "mixed"
    start, gpu_step, copy = make_mlx()
    tokenizer = ROOT.parent/"models/tokenizer.bin"
    require(hashlib.sha256(tokenizer.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    stats = (ct.c_double*4)()
    initial = score()
    require(abs(initial[0]-0.6619872132)<1e-6 and initial[1]==797,"Wrong initial score")
    log("first_ane",first,"initial",*initial)
    for mode in LABEL:
        native.nf_reset(mode)
        if mode==0:
            state = start()
            copy(state)
            require(score()==initial, "Different initial weights")
            loss,state = gpu_step(state,0)
            copy(state)
        else:
            loss = native.nf_native_step(1)
            native.nf_cost(stats)
        log("warmup",LABEL[mode],loss,*score())
        require(abs(loss-0.46644)<0.002, "Unexpected first loss")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","step","tokens","step_ms","train_nll",
                     "attention_fwd_ms","attention_bwd_ms","ane_fwd_ms","ane_bwd_ms",
                     "valid_nll","correct","attention_ane_calls"])
    # All six permutations. Every backend starts with identical parameters and zero moments.
    orders = [(2,4,0),(0,4,2),(4,0,2),(2,0,4),(0,2,4),(4,2,0)]
    for rnd,order in enumerate(orders,1):
        for pos,mode in enumerate(order,1):
            native.nf_reset(mode)
            if mode==0:
                state = start()
            rows = []
            for i in range(12):
                before = time.perf_counter_ns()
                if mode==0:
                    loss,state = gpu_step(state,i)
                else:
                    loss = native.nf_native_step(i+1)
                elapsed = (time.perf_counter_ns()-before)/1e6
                require(math.isfinite(loss) and elapsed>0,"Invalid timed step")
                if mode:
                    native.nf_cost(stats)
                    require(0 < stats[0]+stats[1] < elapsed and stats[0]>=stats[2]
                            and stats[1]>=stats[3], "Invalid attention profile")
                rows.append([rnd,pos,LABEL[mode],i+1,256*(i+1),elapsed,loss,
                             *(list(stats) if mode else [""]*4)])
            if mode==0:
                copy(state)
            nll,correct = score()
            if mode==2:
                require(abs(nll-0.662120258)<1e-6 and correct==799, "ANE control changed")
            for row in rows:
                final = row[3]==12
                writer.writerow(row+[nll if final else "",correct if final else "",2*(12-first) if mode==4 else 0])
            sys.stdout.flush()
            log("series",rnd,LABEL[mode],sum(r[5] for r in rows),nll,correct)
            if rnd==1:
                log("answers",LABEL[mode])
                native.nf_answers(os.fsencode(tokenizer))
    native.nf_attention_end()
    log("PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--first", type=int, default=1)
    args = parser.parse_args()
    require(mx.metal.is_available(),"Missing GPU")
    mx.set_default_device(mx.gpu)
    require(hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==MODELS["110M"][0],"Unexpected model")
    require(hashlib.sha256(CORPUS.read_bytes()).hexdigest()==
            "8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1","Unexpected samples")
    log("MLX",mx.__version__,mx.default_device(),"ffn_compile_ms",
        native.nf_prepare(os.fsencode(WEIGHTS),os.fsencode(CORPUS)))
    log("attention_setup_ms", native.nf_attention_init(os.fsencode(ROOT/"build"),args.compact,args.check))
    native.nf_reset(4)
    if args.check:
        native.nf_first_ane(args.first)
        failed = sum(native.nf_diagnostics(i) for i in range(12))
        native.nf_attention_end()
        log("checks_failed_including_chain",failed)
        if failed:
            raise SystemExit(2)
        return
    compare(args.first)


if __name__ == "__main__":
    main()
