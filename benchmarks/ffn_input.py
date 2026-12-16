"""Compare first-layer input preparation on the same Stories110M FFN trajectory."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
import sys
import time

from ffn_apple import (ROOT, TOKENIZER, ENERGY, native, mx, require, setup, check_slots,
                       read_slot, make_mlx, score, log, idle, energy_end)

MODES = ("fused", "fused_share16", "metal_table", "metal_direct")
FIXED_MODES = MODES+("fixed_table","fixed_direct")
PACK = {name:i for i,name in enumerate(FIXED_MODES[2:])}
PACK["rope_table"] = 4
PACK["sdpa_table"] = 5
PACK["wo_table"] = 6
Triple = ct.c_double*3
for name, ret, types in [
    ("open", ct.c_size_t, [ct.c_char_p]),
    ("base", ct.c_size_t, [ct.c_char_p]), ("bank", ct.c_size_t, [ct.c_int]),
    ("table", ct.c_size_t, []), ("direct", ct.c_size_t, []),
    ("pack", None, [ct.c_int, ct.POINTER(ct.c_double)]),
    ("project", None, [ct.c_int, ct.POINTER(ct.c_double)]),
    ("check", None, [ct.c_int, ct.POINTER(ct.c_double)]), ("close", None, [])
]:
    f = getattr(native, "nf_input_"+name)
    f.restype, f.argtypes = ret, types


native.nf_fixed_program.restype, native.nf_fixed_program.argtypes = ct.c_size_t,[]


def measure_setup(part,func,*args):
    require(native.nf_energy_begin()==0, "Setup counters")
    start = time.perf_counter_ns()
    size = func(*args)
    elapsed = (time.perf_counter_ns()-start)/1e6
    counter_ms, mj, raw = energy_end()
    log("setup", part, size, elapsed, counter_ms, sum(mj.values()))
    log("counters", "setup", part, json.dumps(raw))


def programs(reverse):
    def dynamic():
        native.nf_prefix_program()
        return 0
    jobs = [("dynamic",dynamic),("fixed",native.nf_fixed_program)]
    for job in jobs[::-1] if reverse else jobs:
        measure_setup(*job)


def prepare(fixed=False,reverse=False):
    source = (ROOT/"ffn_input.metal").read_bytes()
    if fixed:
        measure_setup("base",native.nf_input_base,source)
        for i in ((1,0) if reverse else (0,1)):
            measure_setup(("wide","compact")[i],native.nf_input_bank,i)
    else:
        measure_setup("open",native.nf_input_open,source)
    measure_setup("table",native.nf_input_table)
    measure_setup("direct",native.nf_input_direct)


def inspect_inputs(slots,modes=MODES):
    # Regenerate CPU-prepared QKV after check_slots() has released the slots.
    for i in range(12):
        native.nf_project_slot(i,Triple())
    refs = [read_slot(i,True) for i in range(12)]
    mx.eval(refs)
    mx.synchronize()
    native.nf_slots_reset()
    outputs = {"fused_share16":refs}
    for mode in modes[2:]:
        native.nf_input_pack(PACK[mode], Triple())
        outputs[mode] = []
        for i in range(12):
            stats = Triple()
            native.nf_input_check(i,stats)
            native.nf_input_project(i,Triple())
            actual = read_slot(i,True)
            reference = refs[i]
            a,b = reference.astype(mx.float32),actual.astype(mx.float32)
            delta = a-b
            err = mx.sqrt(mx.sum(delta*delta)/mx.sum(a*a)).item()
            peak = mx.max(mx.abs(delta)).item()
            n = mx.sum(reference.view(mx.uint16)!=actual.view(mx.uint16)).item()
            require(mx.all(actual.view(mx.uint16)==slots[i].view(mx.uint16)).item(), "Alias mismatch")
            log("audit",mode,i,*stats,n,err,peak)
            require(stats[1]<=0.005 and err<=0.005, "Input or QKV drift")
            if mode=="metal_table":
                require(stats[0]==0 and n==0, "Table must preserve the FP16 bits")
            if mode.startswith("fixed_"):
                base = outputs[mode.replace("fixed_","metal_")][i]
                changed = mx.sum(base.view(mx.uint16)!=actual.view(mx.uint16)).item()
                error = mx.sqrt(mx.sum((base.astype(mx.float32)-b)**2)/mx.sum(b*b)).item()
                log("paired_qkv",mode,i,changed,error)
                require(changed==0 and error==0 and (mode!="fixed_table" or stats[0]==0),
                        "Changing the weight location altered the fixed projection")
            outputs[mode].append(actual)
        mx.synchronize()
        native.nf_slots_reset()
    return outputs


def audit(runner, initial, outputs):
    # Unpack only the common reference for the inspect() API. Adam advances
    # once per window on the optimized MLX trajectory.
    state = initial
    _,schedule,_,inspect = runner
    for i in range(12):
        params = []
        for w13,w2 in zip(state[0][::2],state[0][1::2]):
            w1,w3 = mx.split(w13,2,axis=0)
            params.extend((w1,w2,w3))
        ref = inspect((params,),i)
        mx.eval(ref)
        errors_by_mode = {}
        for mode,arrays in outputs.items():
            other = inspect((params,),i,arrays[i])
            errors = mx.stack([mx.sqrt(mx.sum((a-b)**2)/mx.sum(a*a))
                               for a,b in zip(ref,other)]).tolist()
            log("grad",mode,i,*errors)
            require(len(errors)==36 and all(math.isfinite(e) and e<=0.005 for e in errors),
                    f"FFN gradient limit exceeded: {mode} window {i}")
            errors_by_mode[mode] = errors
        require(errors_by_mode["metal_table"]==errors_by_mode["fused_share16"], "Table gradient drift")
        _,state = schedule(state,i,(),"sync")
    mx.synchronize()


def sequence(mode, slots, schedule, initial):
    native.nf_slots_reset()
    state = initial
    pending = []
    pack, stages = Triple(),Triple()
    cpu_ms = ane_ms = 0.
    if mode in PACK:
        native.nf_input_pack(PACK[mode],pack)
    project = native.nf_project_slot if mode=="fused_share16" else native.nf_input_project
    for i in range(12):
        extras = ()
        if mode!="fused":
            project(i,stages)
            cpu_ms += stages[0]
            ane_ms += stages[1]
            extras = (slots[i],)
        val,state = schedule(state,i,extras,"async")
        pending.append(val)
    mx.eval(pending,state)
    mx.synchronize()
    return state,pending,[cpu_ms,ane_ms,*pack]


def validate(mode, state, pending, copy, answers):
    vals = [v.item() for v in pending]
    require(all(map(math.isfinite,vals)), "Nonfinite losses")
    copy(state)
    nll,correct = score()
    if answers:
        native.nf_apple_answers(os.fsencode(TOKENIZER),mode.encode())
    h = hashlib.sha256()
    for tensor in state[0]:
        h.update(memoryview(tensor).cast("B"))
    return vals,nll,correct,h.hexdigest()


def benchmark(slots, runner, initial, smoke, modes=MODES, reverse=False):
    _,schedule,copy,_ = runner
    reference = {}
    for mode in modes:
        state,pending,_ = sequence(mode,slots,schedule,initial)
        result = validate(mode,state,pending,copy,not smoke)
        reference[mode] = result
        log("warm",mode,sum(result[0])/12,*result[1:])
        require(abs(result[1]-reference["fused"][1])<1e-5 and result[2]==799,
                f"Validation drift: {mode}")
        del state,pending
    require(reference["metal_table"]==reference["fused_share16"], "FFN state mismatch")
    for mode in modes:
        if mode.startswith("fixed_"):
            require(reference[mode]==reference[mode.replace("fixed_","metal_")],"Fixed FFN state mismatch")
    pattern = (0,1,5,2,4,3) if modes==FIXED_MODES else (0,1,3,2)
    rounds,repeats = (1,1) if smoke else (6 if modes==FIXED_MODES else 8,10)
    require(len(pattern)==len(modes),"Bad paired comparison")
    order = pattern[::-1] if reverse else pattern
    orders = [[modes[(index+rnd)%len(modes)] for index in order] for rnd in range(rounds)]
    timed(slots,{m:runner for m in modes},initial,reference,orders,repeats)
    return len(modes)*12+(len(modes)-1)*12*(1+rounds*repeats)


def timed(slots,runners,initial,reference,orders,repeats):
    rounds = len(orders)
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","steps","tokens","ms","counter_ms","cpu_mj","gpu_mj",
                     "ane_mj","dram_mj","peak_mlx_bytes","cpu_input_ms","ane_call_ms","pack_wall_ms",
                     "pack_submit_ms","pack_gpu_ms","nll","correct","train_nll","process_cpu_ms"])
    idle("before")
    for rnd,order in enumerate(orders):
        for pos,mode in enumerate(order):
            _,schedule,copy,_ = runners[mode]
            outputs = slots[mode] if isinstance(slots,dict) else slots
            mx.synchronize()
            mx.reset_peak_memory()
            totals,losses = [0.]*5,[]
            require(native.nf_energy_begin()==0, "Missing energy sample")
            cpu_started = time.process_time_ns()
            started = time.perf_counter_ns()
            for rep in range(repeats):
                state,pending,profile = sequence(mode,outputs,schedule,initial)
                totals = [x+y for x,y in zip(totals,profile)]
                losses.append(pending)
                if rep+1<repeats:
                    del state
            elapsed = (time.perf_counter_ns()-started)/1e6
            process_cpu = (time.process_time_ns()-cpu_started)/1e6
            counter_ms,mj,raw = energy_end()
            peak = mx.get_peak_memory()
            vals,nll,correct,_ = reference[mode]
            require(all([v.item() for v in seq]==vals for seq in losses), f"Loss mismatch: {mode}")
            if rnd==rounds-1:
                require(validate(mode,state,pending,copy,False)==reference[mode],"Final weights or score changed")
            del state,pending,losses
            writer.writerow([rnd+1,pos+1,mode,repeats*12,repeats*3072,elapsed,counter_ms,
                             *(mj[k] for k in ENERGY),peak,*totals,nll,correct,sum(vals)/12,process_cpu])
            sys.stdout.flush()
            log("counters",rnd+1,mode,json.dumps(raw))
            log("measured",rnd+1,mode,"ms/step",elapsed/(repeats*12),"mJ/token",sum(mj.values())/(3072*repeats))
        if rnd+1==rounds//2:
            idle("middle")
    idle("after")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--fixed",action="store_true",help="Include the constant QKV convolution")
    parser.add_argument("--reverse",action="store_true",help="Reverse paired and ANE startup order")
    args = parser.parse_args()
    require(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    require(native.nf_energy_open()==0, "Energy subscription unavailable")
    slots = setup((lambda: programs(args.reverse)) if args.fixed else None)
    check_slots(slots)
    modes = FIXED_MODES if args.fixed else MODES
    prepare(args.fixed,args.reverse)
    outputs = inspect_inputs(slots,modes)
    runner = make_mlx(packed=True,experiment=True)
    initial = runner[0]()
    runner[2](initial)
    nll,correct = score()
    require(abs(nll-0.6619872132)<1e-6 and correct==797,"Different initial weights")
    log("initial",nll,correct)
    audit(runner,initial,outputs)
    del outputs
    expected = benchmark(slots,runner,initial,args.smoke,modes,args.reverse)
    mx.synchronize()
    native.nf_energy_close()
    native.nf_input_close()
    native.nf_slots_close()
    calls = native.nf_prefix_end()
    require(calls==expected,"Unexpected number of ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    main()
