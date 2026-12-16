"""Stories110M Apple comparison. Run from an isolated benchmark directory."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
import sys
import time

os.environ["NF_APPLE"] = "1"
from ffn_standard import ROOT, WEIGHTS, CORPUS, MODELS, native, make_mlx, mx, require, score

py = ct.PyDLL(str(ROOT/"build/ffn_apple.dylib"))
for name, ret, types in [
    ("prefix_init",ct.c_double,[ct.c_char_p,ct.c_char_p]),
    ("prefix_load",None,[ct.c_char_p,ct.c_char_p]),
    ("prefix_program",ct.c_double,[]),
    ("prefix_end",ct.c_int,[]),
    ("slots_init",ct.c_int,[]), ("slots_reset",None,[]), ("slots_close",None,[]),
    ("slot_capsule",ct.py_object,[ct.c_int,ct.c_int]),
    ("alias",ct.c_int,[ct.py_object,ct.c_int]),
    ("project_slot",None,[ct.c_int,ct.POINTER(ct.c_double)]),
    ("read_slot",None,[ct.c_int,ct.c_void_p,ct.c_size_t]),
    ("apple_answers",None,[ct.c_char_p,ct.c_char_p]),
    ("energy_open",ct.c_int,[]),("energy_close",None,[]),
    ("energy_begin",ct.c_int,[]),("energy_end",ct.c_int,[ct.c_char_p,ct.c_size_t])
]:
    lib = py if name in ("slot_capsule","alias") else native
    f = getattr(lib,"nf_"+name)
    f.restype, f.argtypes = ret,types


def log(*a):
    print(*a,file=sys.stderr,flush=True)


class Slot:
    def __init__(self,index,metal=True):
        self.index = index
        self.metal = metal

    def __dlpack_device__(self):
        return (8 if self.metal else 1,0)

    def __dlpack__(self,stream=None,**kwargs):
        return py.nf_slot_capsule(self.index,self.metal)


def setup(programs=None):
    require(mx.metal.is_available(),"Missing GPU")
    mx.set_default_device(mx.gpu)
    require(hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==MODELS["110M"][0],"Unexpected model")
    require(hashlib.sha256(CORPUS.read_bytes()).hexdigest()==
            "8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1","Unexpected samples")
    paths = os.fsencode(WEIGHTS),os.fsencode(CORPUS)
    if programs is None:
        log("MLX",mx.__version__,mx.default_device(),"prefix_setup_ms",native.nf_prefix_init(*paths))
    else:
        log("MLX",mx.__version__,mx.default_device())
        native.nf_prefix_load(*paths)
        programs()
    native.nf_reset(0)
    count = native.nf_slots_init()
    require(count==12,f"Metal slot creation: {count}")
    arrays = []
    for i in range(count):
        a = mx.from_dlpack(Slot(i),copy=False)
        require(a.shape==(3,768,256) and a.dtype==mx.float16,"Invalid DLPack layout")
        require(py.nf_alias(a,i)==1,"MLX data pointer does not alias IOSurface")
        arrays.append(a)
    log("same_address",len(arrays))
    return arrays


def read_slot(i,half):
    count = 1 if i>=12 else 3
    size = count*768*256*(2 if half else 4)
    # Audit reads are outside timing. Protect the compact FP16 copy boundary.
    guard = b"\xa5"*64
    buf = bytearray(size)+guard
    native.nf_read_slot(i,(ct.c_ubyte*size).from_buffer(buf),size)
    require(buf[size:]==guard,"Output copy exceeded slot size")
    buf = memoryview(buf)[:size]
    if half:
        return mx.array(memoryview(buf).cast("H")).view(mx.float16).reshape(count,768,256)
    return mx.array(memoryview(buf).cast("f")).reshape(count,768,256)


def check_slots(arrays):
    for i,a in enumerate(arrays):
        times = (ct.c_double*2)()
        native.nf_project_slot(i,times)
        f32 = read_slot(i,False)
        f16 = read_slot(i,True)
        same = mx.all((a.astype(mx.float32)==f32) & (f16==a))
        require(same.item() and mx.all(mx.isfinite(a)).item() and mx.max(mx.abs(a)).item()>0,"GPU read mismatch")
    log("verified_elements",12*3*768*256)
    mx.synchronize()
    native.nf_slots_reset()


# Exactly one 256-token window per Adam update. No change to the learning rate.
# mode: combined projections, host synchronization policy, prefix source
MODES = {
    "sync": (False,"sync",None),
    "async": (False,"async",None),
    "copy32": (False,"async","fp32"),
    "copy16": (False,"async","fp16"),
    "share16": (False,"async","shared"),
    "fused": (True,"async",None),
    "fused_share16": (True,"async","shared"),
    "deferred": (True,"deferred",None),
}
TOKENIZER = ROOT.parent/"models/tokenizer.bin"
ENERGY = {
    "cpu": ("DIE_0_CPU Energy","DIE_1_CPU Energy"),
    "gpu": ("GPU Energy",),
    "ane": ("ANE0_0","ANE0_1"),
    "dram": ("DRAM0_0","DRAM0_1")
}


def energy_end():
    out = ct.create_string_buffer(150000)
    require(native.nf_energy_end(out,len(out))==0,"Energy counters unavailable")
    sample = json.loads(out.value)
    keys = [k for names in ENERGY.values() for k in names]
    raw = [(k,u,v) for k,u,v in sample["channels"] if k in keys]
    require(sorted(k for k,u,v in raw)==sorted(keys),f"Unexpected counter names {raw}")
    scale = {"nJ":1e-6, "uJ":1e-3, "mJ":1., "J":1000.}
    mj = {k:v*scale[u] for k,u,v in raw}
    require(all(v>=0 for v in mj.values()),"Negative hardware energy delta")
    return sample["ns"]/1e6,{k:sum(mj[n] for n in names) for k,names in ENERGY.items()},raw


def idle(tag):
    mx.synchronize()
    require(native.nf_energy_begin()==0,"No energy baseline")
    time.sleep(1.25)
    elapsed,mj,raw = energy_end()
    log("idle",tag,elapsed,mj,"watts",sum(mj.values())/elapsed)
    log("counters",tag,json.dumps(raw))


def projected(i, source, slots, profile):
    if not source:
        return ()
    stages = (ct.c_double*2)()
    native.nf_project_slot(i, stages)
    t = time.perf_counter_ns()
    x = slots[i] if source=="shared" else read_slot(i,source=="fp16")
    profile[2] += (time.perf_counter_ns()-t)/1e6
    profile[0] += stages[0]
    profile[1] += stages[1]
    return (x,)


def sequence(config, slots, runners, initial):
    packed,policy,source = MODES[config]
    schedule = runners[packed][1]
    native.nf_slots_reset()
    state = initial[packed]
    pending, profile = [],[0.,0.,0.]
    for i in range(12):
        value,state = schedule(state,i,projected(i,source,slots,profile),policy)
        pending.append(value)
    # All writes to the 12 slots are complete and all consumers must finish
    # before another sequence can reuse the slots.
    mx.eval(pending,state)
    mx.synchronize()
    return state,pending,profile


def audit(slots,runners,initial):
    ref = initial[False]
    for i in range(12):
        profile = [0.,0.,0.]
        prefix = projected(i,"shared",slots,profile)
        ref_grads = runners[False][3](ref,i)
        mx.eval(ref_grads)
        for mode,packed,args in (("share16",False,prefix),("fused",True,()),("fused_share16",True,prefix)):
            other = runners[packed][3](ref,i,*args)
            errors = mx.stack([mx.sqrt(mx.sum((a-b)**2)/mx.sum(a*a))
                               for a,b in zip(ref_grads,other)]).tolist()
            log("grad",mode,i,*errors)
            require(len(errors)==36 and all(math.isfinite(e) and e<=0.005 for e in errors),
                    f"FFN gradient limit exceeded: {mode} window {i}")
        _,ref = runners[False][1](ref,i,(),"sync")
    mx.synchronize()
    native.nf_slots_reset()


def quality(config, state, pending, runners, questions):
    vals = [x.item() for x in pending]
    require(all(map(math.isfinite,vals)), "Nonfinite training loss")
    runners[MODES[config][0]][2](state)
    nll,correct = score()
    if questions:
        log("answers",config)
        native.nf_apple_answers(os.fsencode(TOKENIZER),config.encode())
    return vals,nll,correct


native.nf_predictions.restype=ct.c_double
native.nf_predictions.argtypes=[ct.POINTER(ct.c_uint16),ct.POINTER(ct.c_uint16),ct.POINTER(ct.c_int)]


def extra_quality(mode,reference):
    with CORPUS.open("rb") as f:
        start=(CORPUS.stat().st_size//2)*3//4
        for i in range(32):
            f.seek(2*(start+2048*i))
            block=memoryview(f.read(4096)).cast("H")
            pos=list(block).index(1)
            require(len(block)==2048 and pos+257<=2048,"Missing independent validation window")
            ids=(ct.c_uint16*257)(*block[pos:pos+257])
            top=(ct.c_uint16*256)()
            correct=ct.c_int()
            nll=native.nf_predictions(ids,top,ct.byref(correct))
            require(math.isfinite(nll) and correct.value==sum(a==b for a,b in zip(top,ids[1:])),"Bad predictions")
            if mode=="fused":
                reference.append(list(top))
            changed=sum(a!=b for a,b in zip(top,reference[i]))
            log("heldout",mode,i,start+2048*i+pos,nll,correct.value,changed,hashlib.sha256(bytes(top)).hexdigest())


def benchmark(slots, runners, initial, smoke):
    # Reject the path before timing if the gradient or prediction checks fail.
    reference = {}
    for mode in MODES:
        s,p,_ = sequence(mode,slots,runners,initial)
        reference[mode] = quality(mode,s,p,runners,not smoke)
        vals,nll,correct = reference[mode]
        log("warm",mode,sum(vals)/12,nll,correct)
        require(abs(nll-reference["sync"][1])<1e-5
                and correct==799, f"Unexpected validation {mode}")
    require(reference["sync"]==reference["async"],"Async changed MLX results")
    require(reference["copy32"]==reference["copy16"]==reference["share16"],"FP16 handoff mismatch")
    require(reference["deferred"]==reference["fused"],"Deferred GPU evaluation changed results")
    del s,p
    repeats = 1 if smoke else 5
    rounds = 1 if smoke else len(MODES)
    names = list(MODES)
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","steps","tokens","ms","counter_ms","cpu_mj","gpu_mj",
                     "ane_mj","dram_mj","peak_mlx_bytes","cpu_input_ms","ane_call_ms","host_transfer_ms",
                     "nll","correct","train_nll"])
    idle("before")
    # Balanced Latin square: equal positions and ordered predecessor pairs.
    pattern = (0,1,7,2,6,3,5,4)
    for rnd in range(rounds):
        for pos,index in enumerate(pattern):
            mode = names[(index+rnd)%len(names)]
            mx.synchronize()
            mx.reset_peak_memory()
            totals = [0.,0.,0.]
            require(native.nf_energy_begin()==0,"Missing counter sample")
            started = time.perf_counter_ns()
            for rep in range(repeats):
                state,pending,profile = sequence(mode,slots,runners,initial)
                totals = [x+y for x,y in zip(totals,profile)]
                if rep+1<repeats:
                    del state,pending
            elapsed = (time.perf_counter_ns()-started)/1e6
            counter_ms,mj,raw = energy_end()
            peak = mx.get_peak_memory()
            vals = [x.item() for x in pending]
            require(vals==reference[mode][0],f"Different training losses {mode}")
            if rnd==rounds-1:
                require(quality(mode,state,pending,runners,False)==reference[mode], "Final score changed")
            del state,pending
            nll,correct = reference[mode][1:]
            writer.writerow([rnd+1,pos+1,mode,repeats*12,repeats*3072,elapsed,counter_ms,
                             *(mj[k] for k in ENERGY),peak,*totals,nll,correct,sum(vals)/12])
            sys.stdout.flush()
            log("counters",rnd+1,mode,json.dumps(raw))
            log("measured",rnd+1,mode,"ms/step",elapsed/(repeats*12),"mJ/token",sum(mj.values())/(3072*repeats))
        if rnd==3:
            idle("middle")
    idle("after")
    return 12+12+4*12*(1+rounds*repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    require(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    slots = setup()
    check_slots(slots)
    require(native.nf_energy_open()==0,"Energy subscription unavailable")
    runners = {k:make_mlx(packed=k,experiment=True) for k in (False,True)}
    initial = {k:r[0]() for k,r in runners.items()}
    for k,r in runners.items():
        r[2](initial[k])
        nll,correct = score()
        require(abs(nll-0.6619872132)<1e-6 and correct==797,"Different initial weights")
        log("initial",k,nll,correct)
    audit(slots,runners,initial)
    expected = benchmark(slots,runners,initial,args.smoke)
    mx.synchronize()
    native.nf_energy_close()
    native.nf_slots_close()
    calls = native.nf_prefix_end()
    require(calls==expected,"Unexpected number of ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    main()
