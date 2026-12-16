"""Frozen first-layer QKV, RoPE, causal SDPA and optional W_o in one ANE graph."""
import argparse
import ctypes as ct
import hashlib
from itertools import permutations
import math
import struct
from ffn_apple import extra_quality, Slot, py, WEIGHTS
from ffn_attention_mil import projection_rope
from ffn_input import (ROOT,TOKENIZER,native,mx,require,setup,check_slots,read_slot,
                       make_mlx,score,log,measure_setup,sequence,validate,timed,PACK,Triple)
from ffn_rope import heads,project,relative

MODES=("fused","fixed_table","rope_table","sdpa_table")
WO_MODES=("fused","sdpa_table","wo_table")
native.nf_sdpa_program.restype=ct.c_size_t
native.nf_sdpa_program.argtypes=[ct.c_char_p]
native.nf_wo_program.restype=ct.c_size_t
native.nf_wo_program.argtypes=[ct.c_char_p,ct.c_int]
native.nf_sdpa_slots.restype=ct.c_size_t
native.nf_sdpa_slots.argtypes=[]
native.nf_sdpa_causal.restype=ct.c_int
native.nf_sdpa_causal.argtypes=[ct.c_int]


def programs(reverse,wo,scale):
    native.nf_prefix_program()  # Independent input/slot sanity control only.
    jobs=[("fixed",native.nf_fixed_program),("rope",native.nf_rope_program,projection_rope().encode()),
          ("sdpa",native.nf_sdpa_program,projection_rope(sdpa=True).encode())]
    if wo:
        log("wo_scale",scale)
        jobs.append(("wo",native.nf_wo_program,projection_rope(sdpa=True,wo=True).encode(),scale))
    for args in jobs[::-1] if reverse else jobs:
        measure_setup(*args)


def compact_slots():
    measure_setup("attention_output",native.nf_sdpa_slots)
    slots=[]
    for i in range(12,24):
        arr=mx.from_dlpack(Slot(i),copy=False)
        require(arr.shape==(1,768,256) and arr.dtype==mx.float16,"Invalid attention layout")
        require(py.nf_alias(arr,i)==1,"Attention output copied")
        slots.append(arr)
    log("attention_aliases",len(slots))
    return slots


def output_weight():
    # Independent row-major FP32 reference from the original checkpoint.
    with WEIGHTS.open("rb") as f:
        d,_,layers,heads,kv,vocab,_=struct.unpack("<7i",f.read(28))
        require((d,layers,heads,kv,vocab)==(768,12,12,12,32000),"Unexpected attention layout")
        f.seek(28+4*(vocab*d+layers*d+3*layers*d*d))
        data=bytearray(f.read(4*d*d))
        require(len(data)==4*d*d,"Missing W_o")
        return mx.array(memoryview(data).cast("f")).reshape(d,d)


def attention_check(compact,rotated,contexts=None,*,diagnose=False,scale=1):
    projected=contexts is not None
    if projected:
        wo=output_weight()
    native.nf_input_pack(PACK["wo_table" if projected else "sdpa_table"],Triple())
    outputs=[]
    for i,slot in enumerate(compact):
        stats=Triple()
        native.nf_input_check(i,stats)
        require(not any(stats),"Unexpected input to attention")
        native.nf_input_project(i,Triple())
        out=read_slot(12+i,True)
        require(mx.all(out.view(mx.uint16)==slot.view(mx.uint16)).item() and
                mx.all(mx.isfinite(out)).item(),"Invalid compact output")
        q,k,v=heads(rotated[i])
        expected=mx.fast.scaled_dot_product_attention(q,k,v,mask="causal",scale=0.125)
        if projected:
            actual=out[0].astype(mx.float32)*(1.0/scale)
            # Separate W_o rounding from the accumulated SDPA and W_o error.
            fp32=expected.transpose(0,1,3,2).reshape(768,256)
            for label,ref in (("Wo",wo@contexts[i][0].astype(mx.float32)),
                              ("SDPA_Wo",wo@fp32),
                              ("Wo_first",wo@v[:,:,0].reshape(768,1))):
                result=actual[:,:1] if label=="Wo_first" else actual
                err=relative(ref,result).item()
                peak=mx.max(mx.abs(ref-result)).item()
                log("projection",label,i,err,peak)
                require(math.isfinite(err) and math.isfinite(peak),"Nonfinite projection")
                if not diagnose:
                    require(err<=.005,f"Projection drift: {label}")
            if diagnose:
                context=contexts[i][0].astype(mx.float32)
                ref=wo@context
                zeros=(actual==0)
                log("residual",i,"zero_fraction",mx.mean(zeros.astype(mx.float32)).item(),
                    "nonzero_l2",relative(ref,mx.where(zeros,ref,actual)).item(),
                    "max_ref",mx.max(mx.abs(ref)).item())
        else:
            actual=heads(out)[0]
            err=relative(expected,actual).item()
            peak=mx.max(mx.abs(expected-actual)).item()
            first=mx.max(mx.abs(v[:,:,0]-actual[:,:,0])).item()
            log("attention",i,err,peak,first)
            require(err<=.005 and first==0,"SDPA drift or first token differs from V")
        outputs.append(out)
    mx.synchronize()
    # Zero each possible future suffix on the same program, using scratch I/O.
    for i in range(12):
        count=native.nf_sdpa_causal(i)
        require(count==255,"Causal boundary coverage")
        log("causal_wo" if projected else "causal",i,count)
    native.nf_slots_reset()
    return outputs


def gradients(runners,initial,outputs):
    state=initial
    worst=0.
    pairs=[("fused",name) for name in runners if name!="fused"]
    if "wo_table" in runners:
        pairs.append(("sdpa_table","wo_table"))
    else:
        pairs.extend([("rope_table","sdpa_table"),("fixed_table","sdpa_table")])
    for i in range(12):
        unpacked=[]
        for w13,w2 in zip(state[0][::2],state[0][1::2]):
            a,b=mx.split(w13,2,axis=0)
            unpacked.extend((a,w2,b))
        g={mode:runners[mode][3]((unpacked,),i,*(() if mode=="fused" else (outputs[mode][i],)))
           for mode in runners}
        for base,name in pairs:
            errors=mx.stack([relative(a,b) for a,b in zip(g[base],g[name])]).tolist()
            label=name if base=="fused" else name.split("_")[0]+"_vs_"+base.split("_")[0]
            log("grad",label,i,*errors)
            require(len(errors)==36 and all(map(math.isfinite,errors)),"Missing or nonfinite gradients")
            worst=max(worst,max(errors))
        del g
        _,state=runners["fused"][1](state,i,(),"sync")
    mx.synchronize()
    log("worst_grad",worst)
    require(worst<=0.005,"FFN gradient limit exceeded")


def main(smoke,reverse,wo=False,diagnose=False,scale=128):
    modes=WO_MODES if wo else MODES
    require(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    require(native.nf_energy_open()==0,"No energy counters")
    wide=setup(lambda:programs(reverse,wo,scale))
    check_slots(wide)
    compact=compact_slots()
    measure_setup("base",native.nf_input_base,(ROOT/"ffn_input.metal").read_bytes())
    measure_setup("compact",native.nf_input_bank,1)
    measure_setup("table",native.nf_input_table)
    slots={m:compact if m in ("sdpa_table","wo_table") else wide for m in modes}
    outputs={m:project(wide,m) for m in (("rope_table",) if wo else ("fixed_table","rope_table"))}
    outputs["sdpa_table"]=attention_check(compact,outputs["rope_table"])
    if wo:
        outputs["wo_table"]=attention_check(compact,outputs["rope_table"],outputs["sdpa_table"],
                                             diagnose=diagnose,scale=scale)
    ml=make_mlx(packed=True,experiment=True)
    runners=dict.fromkeys(modes,ml)
    if wo:
        runners["wo_table"]=make_mlx(packed=True,experiment=True,projection_scale=scale)
    else:
        runners["rope_table"]=make_mlx(packed=True,experiment=True,prefix_rotated=True)
    initial=ml[0]()
    ml[2](initial)
    nll,correct=score()
    require(abs(nll-0.6619872132)<1e-6 and correct==797,"Different initial weights")
    log("initial","fused",nll,correct)
    gradients(runners,initial,outputs)
    del outputs
    if diagnose:
        native.nf_energy_close()
        native.nf_input_close()
        native.nf_slots_close()
        log("diagnostic_only",native.nf_prefix_end())
        return
    reference,top={},[]
    for name in modes:
        _,schedule,copy,_=runners[name]
        state,pending,_=sequence(name,slots[name],schedule,initial)
        result=reference[name]=validate(name,state,pending,copy,not smoke)
        log("warm",name,sum(result[0])/12,*result[1:])
        if not smoke:
            extra_quality(name,top)
        del state,pending
        require(abs(result[1]-reference["fused"][1])<1e-5 and result[2]==799,
                f"Held-out drift: {name}")
    orders=list(permutations(modes))*(4 if wo else 1)
    if reverse:
        orders.reverse()
    if smoke:
        orders=orders[:1]
    repeats=1 if smoke else 2
    timed(slots,runners,initial,reference,orders,repeats)
    mx.synchronize()
    native.nf_energy_close()
    native.nf_input_close()
    native.nf_slots_close()
    calls=native.nf_prefix_end()
    audit=2*255+6 if wo else 255+7
    require(calls==12*(audit+(len(modes)-1)*len(orders)*repeats),"Unexpected ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--wo",action="store_true",help="Compare fused MLX, ANE SDPA and ANE SDPA+W_o")
    parser.add_argument("--diagnose",action="store_true",help="Collect W_o errors without timing or quality runs")
    parser.add_argument("--wo-scale",type=int,choices=[2**i for i in range(11)],default=128,
                        help="Power-of-two W_o scale, inverted in the GPU residual (default: 128)")
    args=parser.parse_args()
    main(args.smoke,args.reverse,args.wo or args.diagnose,args.diagnose,args.wo_scale)
