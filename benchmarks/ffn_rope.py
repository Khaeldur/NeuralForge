"""First-layer fixed QKV + RoPE on ANE, with attention remaining on MLX."""
import argparse
import ctypes as ct
import hashlib
import itertools
import math
from ffn_apple import extra_quality
from ffn_attention_mil import projection_rope
from ffn_input import (ROOT,TOKENIZER,native,mx,require,setup,check_slots,read_slot,
                       make_mlx,score,log,measure_setup,sequence,validate,timed,PACK,Triple)

MODES=("fused","fixed_table","rope_table")
native.nf_rope_program.restype=ct.c_size_t
native.nf_rope_program.argtypes=[ct.c_char_p]


def programs(reverse):
    # The dynamic program supplies only the independent CPU-input sanity check.
    native.nf_prefix_program()
    jobs=[("fixed",native.nf_fixed_program),("rope",native.nf_rope_program,projection_rope().encode())]
    for args in jobs[::-1] if reverse else jobs:
        measure_setup(*args)


def project(slots,mode):
    native.nf_input_pack(PACK[mode],Triple())
    outputs=[]
    for i,slot in enumerate(slots):
        stats=Triple()
        native.nf_input_check(i,stats)
        require(not any(stats),"Unexpected FP16 input")
        native.nf_input_project(i,Triple())
        out=read_slot(i,True)
        require(mx.all(out.view(mx.uint16)==slot.view(mx.uint16)).item() and
                mx.all(mx.isfinite(out)).item(),"FP16 output or alias failure")
        outputs.append(out)
    mx.synchronize()
    native.nf_slots_reset()
    return outputs


def heads(x):
    return [t.astype(mx.float32).T.reshape(1,256,12,64).transpose(0,2,1,3) for t in x]


def relative(a,b):
    return mx.sqrt(mx.sum((a-b)**2)/mx.sum(a*a))


def projections(fixed,rotated):
    for i,(before,after) in enumerate(zip(fixed,rotated)):
        q,k,v=heads(before)
        qr,kr,vr=heads(after)
        require(mx.all(before[2].view(mx.uint16)==after[2].view(mx.uint16)).item(),"V was modified")
        # Undo the within-head permutation for direct comparison with traditional RoPE.
        def interleaved(x):
            return mx.stack([x[...,:32],x[...,32:]],axis=-1).reshape(x.shape)
        def rotate(x):
            return mx.fast.rope(x,64,traditional=True,base=10000.,scale=1.,offset=0)
        q0,k0=rotate(q),rotate(k)
        def attend(a,b,c):
            return mx.fast.scaled_dot_product_attention(a,b,c,mask="causal",scale=0.125)
        for component,ref,got in (("Q",q0,interleaved(qr)),("K",k0,interleaved(kr)),
                                  ("SDPA",attend(q0,k0,v),attend(qr,kr,vr))):
            err=relative(ref,got).item()
            peak=mx.max(mx.abs(ref-got)).item()
            require(math.isfinite(err) and err<=0.005,"Projection drift")
            if component!="SDPA":
                require(mx.all(ref[:,:,0]==got[:,:,0]).item(),"Unexpected turn at position zero")
            log("projection",component,i,err,peak)
    log("v_unchanged",12*256*768)


def gradient_audit(runners,initial,fixed,rotated):
    state=initial
    _,schedule,_,inspect=runners["fused"]
    for i in range(12):
        unpacked=[]
        for w13,w2 in zip(state[0][::2],state[0][1::2]):
            a,b=mx.split(w13,2,axis=0)
            unpacked.extend((a,w2,b))
        ref=inspect((unpacked,),i)
        prev=inspect((unpacked,),i,fixed[i])
        cur=runners["rope_table"][3]((unpacked,),i,rotated[i])
        for name,x,y in (("fixed_table",ref,prev),("rope_table",ref,cur),("rope_vs_fixed",prev,cur)):
            errors=mx.stack([relative(a,b) for a,b in zip(x,y)]).tolist()
            log("grad",name,i,*errors)
            require(len(errors)==36 and all(math.isfinite(e) and e<=0.005 for e in errors),
                    f"FFN gradient limit: {name}, step {i}")
        _,state=schedule(state,i,(),"sync")
    mx.synchronize()


def main(smoke,reverse,interleave):
    require(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    require(native.nf_energy_open()==0,"No energy counters")
    slots=setup(lambda: programs(reverse))
    check_slots(slots)
    measure_setup("base",native.nf_input_base,(ROOT/"ffn_input.metal").read_bytes())
    measure_setup("compact",native.nf_input_bank,1)
    measure_setup("table",native.nf_input_table)
    fixed=project(slots,"fixed_table")
    rotated=project(slots,"rope_table")
    projections(fixed,rotated)
    ref=make_mlx(packed=True,experiment=True)
    rope=make_mlx(packed=True,experiment=True,prefix_rotated=True)
    runners=dict(fused=ref,fixed_table=ref,rope_table=rope)
    initial=ref[0]()
    ref[2](initial)
    nll,correct=score()
    require(abs(nll-0.6619872132)<1e-6 and correct==797,"Different initial weights")
    log("initial","fused",nll,correct)
    gradient_audit(runners,initial,fixed,rotated)
    del fixed,rotated
    reference,top={},[]
    for name in MODES:
        _,schedule,copy,_=runners[name]
        state,pending,_=sequence(name,slots,schedule,initial)
        result=reference[name]=validate(name,state,pending,copy,not smoke)
        log("warm",name,sum(result[0])/12,*result[1:])
        if not smoke:
            extra_quality(name,top)
        del state,pending
        require(abs(result[1]-reference["fused"][1])<1e-5 and result[2]==799,
                f"Held-out drift: {name}")
    orders=list(itertools.permutations(MODES))
    if interleave:
        orders*=5
    if reverse:
        orders.reverse()
    if smoke:
        orders=orders[:1]
    repeats=1 if smoke else (2 if interleave else 10)
    timed(slots,runners,initial,reference,orders,repeats)
    mx.synchronize()
    native.nf_energy_close()
    native.nf_input_close()
    native.nf_slots_close()
    calls=native.nf_prefix_end()
    require(calls==12*(5+2*len(orders)*repeats),"Unexpected ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--interleave",action="store_true",help="30 rounds of 24 steps per mode")
    args=parser.parse_args()
    main(args.smoke,args.reverse,args.interleave)
