"""Continuous 256-step Stories110M FFN trajectories. Frozen W_o stays on GPU."""
import argparse
import csv
import ctypes as ct
from hashlib import sha256
import json
import math
import os
import sys
import time

from ffn_apple import energy_end, idle, ENERGY
from ffn_sdpa import compact_slots, projection_rope
from ffn_input import (ROOT,TOKENIZER,native,mx,require,setup,check_slots,read_slot,
                       make_mlx,score,log,measure_setup,Triple)
from ffn_stream_windows import STEPS,SEQ,SLOTS,CHECKPOINTS,windows

MODES=("fused","sdpa_table")
native.nf_stream_pack.restype=None
native.nf_stream_pack.argtypes=[ct.POINTER(ct.c_uint16),ct.c_int,ct.POINTER(ct.c_double)]


def emit(tag,*values):
    log("stream",json.dumps([tag,*values],allow_nan=False,separators=(",",":")))


def programs():
    native.nf_prefix_program()  # CPU-input audit only, outside measured runs.
    measure_setup("sdpa",native.nf_sdpa_program,projection_rope(sdpa=True).encode())


def batches(ids):
    for start in range(0,len(ids),SLOTS):
        rows=ids[start:start+SLOTS]
        data=(ct.c_uint16*(len(rows)*(SEQ+1)))(*(v for row in rows for v in row))
        yield start,len(rows),data


def digest(state):
    # Include the two Adam buffers, not just the final weights.
    result=[]
    for group in state:
        h=sha256()
        for p in group:
            require(p.dtype==mx.float32,"Non-FP32 state")
            h.update(memoryview(p))
        result.append(h.hexdigest())
    return result


def quality(step,mode,state,copy,valid,reference,baseline):
    copy(state)
    if step==0:
        nll,correct=score()
        require(abs(nll-0.6619872132)<1e-6 and correct==797,"Wrong starting model")
    for i,ids in enumerate(valid):
        raw=(ct.c_uint16*(SEQ+1))(*ids)
        top=(ct.c_uint16*SEQ)()
        count=ct.c_int()
        nll=native.nf_predictions(raw,top,ct.byref(count))
        require(math.isfinite(nll) and count.value==sum(a==b for a,b in zip(top,ids[1:])),"Invalid scorer")
        if mode=="fused":
            reference.append(list(top))
        changed=sum(a!=b for a,b in zip(top,reference[i]))
        emit("heldout",step,mode,i,nll,count.value,changed,sha256(bytes(top)).hexdigest())
        if step==0:
            baseline.append(list(top))
        else:
            differences=[(a,b,y) for a,b,y in zip(baseline[i],top,ids[1:]) if a!=b]
            emit("vs_initial",step,mode,i,len(differences),
                 sum(b==y for a,b,y in differences),sum(a==y for a,b,y in differences))
    native.nf_apple_answers(os.fsencode(TOKENIZER),f"{mode}_{step}".encode())
    log("quality_done",step,mode)


def norm_pairs(reference,other):
    # Relative L2 per matrix and pooled L2 weighted by reference energy.
    ref=mx.stack([mx.sum(x*x) for x in reference])
    diff=mx.stack([mx.sum((y-x)**2) for x,y in zip(reference,other)])
    return mx.sqrt(diff/ref),mx.sqrt(mx.sum(diff)/mx.sum(ref))


def state_drift(step,initial,a,b):
    pooled=[norm_pairs(x,y)[1] for x,y in zip(a,b)]
    move=[x-z for x,z in zip(a[0],initial[0])]
    relative_move=norm_pairs(initial[0],a[0])[1]
    distance=mx.sqrt(sum(mx.sum((y-x)**2) for x,y in zip(a[0],b[0]))/
                     sum(mx.sum(v*v) for v in move))
    emit("state",step,*mx.stack([*pooled,relative_move,distance]).tolist())


def inspect_gradients(step,i,inspect,a,b,slot,probe=False):
    # (1) Same weights, different engines. (2) Independently trained weights.
    # (3) Same ANE computation, only the weight trajectory differs.
    ref=inspect(a,i,already_packed=True)
    shared=inspect(a,i,slot,already_packed=True)
    own=inspect(b,i,slot,already_packed=True)
    require(len(ref)==len(shared)==len(own)==36,"Incomplete FFN gradient set")
    results=[norm_pairs(x,y) for x,y in ((ref,shared),(ref,own),(shared,own))]
    mx.eval(results)
    for label,(per_matrix,pooled) in zip(("shared","trajectory","history"),results):
        emit("probe" if probe else "gradient",step,label,pooled.item(),per_matrix.tolist())
    # Release the graph before reusing the surface.
    mx.synchronize()


def fitted_rate(initial,state):
    # Infer the scalar multiplier from the first observed update and Adam
    # moments. The FP32 parameter subtraction introduces small rounding errors.
    params,m,v=state
    direction=[(a/0.1)/(mx.sqrt(b/0.001)+1e-8) for a,b in zip(m,v)]
    numerator=sum(mx.sum((p-q)*d) for p,q,d in zip(initial[0],params,direction))
    denominator=sum(mx.sum(d*d) for d in direction)
    return (numerator/denominator).item()


def audit(runner,initial,slots,blocks,ids,valid,smoke,learning_rate):
    _,schedule,copy,inspect=runner
    states=[initial,initial]
    losses=[[],[]]
    hashes={}
    baseline=[]
    n=len(ids)
    points=(0,n) if smoke else CHECKPOINTS
    # The same held-out window probes drift at each checkpoint. No update.
    probe=next(batches(valid[:1]))[2]
    def examine(step):
        if step:
            state_drift(step,initial,*states)
        top=[]
        for mode,state in zip(MODES,states):
            hashes[mode]=digest(state)
            emit("checkpoint",step,mode,hashes[mode])
            if not step and mode=="sdpa_table":
                continue
            quality(step,mode,state,copy,valid[:4] if smoke else valid,top,baseline)
        native.nf_slots_reset()
        native.nf_stream_pack(probe,1,Triple())
        native.nf_input_project(0,Triple())
        inspect_gradients(step,n,inspect,*states,slots[0],probe=True)
        native.nf_slots_reset()

    examine(0)
    checks=0
    # Split the diagnostic pass at checkpoints. The timed pass has no probes,
    # scoring, gradient comparisons or intermediate weight copies.
    for left,right in zip(points,points[1:]):
        for offset,count,data in batches(ids[left:right]):
            native.nf_slots_reset()
            native.nf_stream_pack(data,count,Triple())
            for j in range(count):
                i=left+offset+j
                stats=Triple()
                native.nf_input_check(j,stats)
                require(not any(stats),"Unexpected gathered FP16 activation")
                native.nf_input_project(j,Triple())
                out=read_slot(SLOTS+j,True)
                require(mx.all(out.view(mx.uint16)==slots[j].view(mx.uint16)).item() and
                        mx.all(mx.isfinite(out)).item(),"ANE output mismatch")
                checks+=1
                inspect_gradients(i+1,i,inspect,*states,slots[j])
                for k,extra in enumerate(((),(slots[j],))):
                    val,states[k]=schedule(states[k],i,extra,"sync")
                    losses[k].append(val.item())
                    if i==0:
                        estimate=fitted_rate(initial,states[k])
                        emit("first_rate",MODES[k],estimate)
                        require(math.isclose(estimate,learning_rate,rel_tol=1e-3),"Wrong Adam step size")
                emit("loss",i+1,losses[0][-1],losses[1][-1])
        examine(right)
    require(checks==sum(block[1] for block in blocks)==n,"Incomplete audit")
    emit("verified",checks,checks*768*SEQ)
    return dict(zip(MODES,losses)),hashes


def train(mode,schedule,initial,slots,blocks):
    # Exactly one initialization per entire trajectory. Fence both modes at
    # identical boundaries before recycling the twelve shared I/O surfaces.
    state=initial
    pending=[]
    pack,dispatch=Triple(),Triple()
    ane_ms=pack_ms=0.
    for start,count,data in blocks:
        if mode=="sdpa_table":
            native.nf_slots_reset()
            native.nf_stream_pack(data,count,pack)
            pack_ms+=pack[0]
        for j in range(count):
            extras=()
            if mode=="sdpa_table":
                native.nf_input_project(j,dispatch)
                ane_ms+=dispatch[1]
                extras=(slots[j],)
            loss,state=schedule(state,start+j,extras,"async")
            pending.append(loss)
        mx.eval(pending[-count:],state)
        mx.synchronize()
    return state,pending,pack_ms,ane_ms


def measure(runner,initial,slots,blocks,reference,hashes,pairs,reverse):
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["pair","position","mode","steps","tokens","ms","counter_ms",
                     *[k+"_mj" for k in ENERGY],"pack_ms","ane_ms","first_loss","last_loss","mean_loss"])
    idle("before")
    for rnd in range(pairs):
        order=MODES[::-1] if bool(rnd%2)^reverse else MODES
        for position,mode in enumerate(order,1):
            mx.synchronize()
            require(native.nf_energy_begin()==0,"No measurement")
            started=time.perf_counter_ns()
            state,pending,pack,ane=train(mode,runner[1],initial,slots,blocks)
            elapsed=(time.perf_counter_ns()-started)/1e6
            counter_ms,mj,raw=energy_end()
            values=[loss.item() for loss in pending]
            require(values==reference[mode],"Timed losses differ from diagnostic trajectory")
            fingerprint=digest(state)
            require(fingerprint==hashes[mode],"Timed weights or Adam buffers changed")
            emit("timed",rnd+1,mode,raw,fingerprint)
            n=len(values)
            writer.writerow([rnd+1,position,mode,n,n*SEQ,elapsed,counter_ms,*(mj[k] for k in ENERGY),
                             pack,ane,values[0],values[-1],sum(values)/n])
            sys.stdout.flush()
            log("measured",rnd+1,mode,elapsed/n,sum(mj.values())/(n*SEQ))
            del pending,state
    idle("after")


def main(smoke,reverse,learning_rate=1e-5):
    require(sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    ids,valid,manifest=windows()
    if smoke:
        ids=ids[:16]
    n=len(ids)
    pairs=1 if smoke else 4
    emit("run",n,pairs,reverse)
    emit("learning_rate",learning_rate)
    emit("windows",manifest)
    require(native.nf_energy_open()==0,"Missing energy counters")
    wide=setup(programs)
    check_slots(wide)
    slots=compact_slots()
    measure_setup("base",native.nf_input_base,(ROOT/"ffn_input.metal").read_bytes())
    measure_setup("compact",native.nf_input_bank,1)
    measure_setup("table",native.nf_input_table)
    runner=make_mlx(packed=True,experiment=True,training_ids=ids+valid[:1],learning_rate=learning_rate)
    initial=runner[0]()
    start_hash=digest(initial)
    blocks=list(batches(ids))
    reference,hashes=audit(runner,initial,slots,blocks,ids,valid,smoke,learning_rate)
    for mode in MODES:
        _,losses,_,_=train(mode,runner[1],initial,slots,blocks[:1])
        require([v.item() for v in losses]==reference[mode][:SLOTS],"Warm-up mismatch")
    measure(runner,initial,slots,blocks,reference,hashes,pairs,reverse)
    require(digest(initial)==start_hash,"Initial state mutated")
    native.nf_energy_close()
    native.nf_input_close()
    native.nf_slots_close()
    calls=native.nf_prefix_end()
    require(calls==2*SLOTS+n*(1+pairs)+(2 if smoke else len(CHECKPOINTS)),"Unexpected ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--learning-rate",type=float,default=1e-5,help="Adam step size in both modes")
    options=parser.parse_args()
    main(options.smoke,options.reverse,options.learning_rate)
