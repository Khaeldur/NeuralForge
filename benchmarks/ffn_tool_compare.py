"""Same Stories110M, 12 FFN updates and CPU evaluation across MLX, MLX-LM, ANE and PyTorch."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

# Local wheel directories only. Do not fetch models, write checkpoints or enable CPU fallback.
base=Path(__file__).resolve().parent/"build"
os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",PYTORCH_ENABLE_MPS_FALLBACK="0",
                  TOKENIZERS_PARALLELISM="false")
sys.path.extend(str(base/s) for s in ("qkv-torch","qkv-mlx-lm"))
from ffn_input import (ROOT,TOKENIZER,ENERGY,native,mx,require,setup,check_slots,make_mlx,
                       score,log,idle,energy_end,sequence,Triple)
from ffn_tool_models import MPS,torch,llama_loss
from ffn_apple import extra_quality
from importlib.metadata import version

MODES=("fused","fixed_table","mlx_lm","torch_mps")


def verify(mode,runner,state,pending,answers):
    vals=[v.item() for v in pending]
    require(len(vals)==12 and all(map(math.isfinite,vals)),"Nonfinite training loss")
    if mode=="torch_mps":
        runner.copy(state)
    else:
        runner[2](state)
    nll,correct=score()
    if answers:
        native.nf_apple_answers(os.fsencode(TOKENIZER),mode.encode())
    return vals,nll,correct


def audit(ref,lm,pt,slots,initial):
    state=initial
    native.nf_input_pack(2,Triple())
    for i in range(12):
        native.nf_input_project(i,Triple())
        params=[]
        for w13,w2 in zip(state[0][::2],state[0][1::2]):
            a,b=mx.split(w13,2,axis=0)
            params.extend((a,w2,b))
        g=ref[3]((params,),i)
        mx.eval(g)
        for name,other in (("fixed_table",ref[3]((params,),i,slots[i])),
                           ("mlx_lm",lm[3]((params,),i)),("torch_mps",pt.gradients(state[0],i))):
            errors=mx.stack([mx.sqrt(mx.sum((a-b)**2)/mx.sum(a*a)) for a,b in zip(g,other)]).tolist()
            log("grad",name,i,*errors)
            require(len(errors)==36 and all(math.isfinite(e) and e<=0.005 for e in errors),
                    f"Gradient limit {name} window {i}")
        _,state=ref[1](state,i,(),"sync")
    mx.synchronize()
    native.nf_slots_reset()


def main(smoke):
    require(hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()==
            "50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361","Unexpected tokenizer")
    def programs():
        native.nf_prefix_program()
        require(native.nf_fixed_program()==3539072,"Bad QKV blob")
    slots=setup(programs)
    check_slots(slots)
    native.nf_input_base((ROOT/"ffn_input.metal").read_bytes())
    require(native.nf_input_bank(1)==4718592,"Unexpected input allocation")
    native.nf_input_table()
    require(native.nf_energy_open()==0,"No power counters")
    log("versions","torch",torch.__version__,"mlx",mx.__version__,"mlx-lm",version("mlx-lm"))
    ml=make_mlx(packed=True,experiment=True)
    lm=make_mlx(experiment=True,loss_factory=llama_loss)
    pt=MPS()
    runners=dict(fused=ml,fixed_table=ml,mlx_lm=lm,torch_mps=pt)
    initial={id(r):r[0]() for r in (ml,lm)}
    for mode,r in (("fused",ml),("mlx_lm",lm),("torch_mps",pt)):
        if r is pt:
            pt.copy(pt.initial)
        else:
            r[2](initial[id(r)])
        nll,correct=score()
        require(abs(nll-0.6619872132)<1e-6 and correct==797,"Initial checkpoint mismatch")
        log("initial",mode,nll,correct)
    audit(ml,lm,pt,slots,initial[id(ml)])
    top_reference=[]
    def run(mode,prepared):
        runner=runners[mode]
        if runner is pt:
            return pt.run(prepared)
        return sequence("fixed_table" if mode=="fixed_table" else "fused",
                        slots,runner[1],initial[id(runner)])[:2]
    reference={}
    for mode in MODES:
        state,pending=run(mode,pt.prepare() if mode=="torch_mps" else None)
        result=reference[mode]=verify(mode,runners[mode],state,pending,not smoke)
        if not smoke:
            extra_quality(mode,top_reference)
        log("warm",mode,sum(result[0])/12,*result[1:])
        require(abs(result[1]-reference["fused"][1])<1e-5 and result[2]==799,
                f"Validation drift {mode}")
        del state,pending
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["round","position","mode","steps","tokens","ms","counter_ms",
                     "cpu_mj","gpu_mj","ane_mj","dram_mj","nll","correct","train_nll"])
    rounds,reps=(1,1) if smoke else (8,3)
    idle("before")
    for rnd in range(rounds):
        for pos,idx in enumerate((0,1,3,2)):
            mode=MODES[(idx+rnd)%4]
            prepared=[pt.prepare() if mode=="torch_mps" else None for _ in range(reps)]
            mx.synchronize()
            torch.mps.synchronize()
            traces=[]
            require(native.nf_energy_begin()==0,"Missing energy")
            start=time.perf_counter_ns()
            for item in prepared:
                state,pending=run(mode,item)
                traces.append(pending)
            elapsed=(time.perf_counter_ns()-start)/1e6
            counter,mj,raw=energy_end()
            vals,nll,correct=reference[mode]
            require(all([v.item() for v in seq]==vals for seq in traces),f"Changed losses {mode}")
            if rnd==rounds-1:
                require(verify(mode,runners[mode],state,pending,False)==reference[mode],"Score mismatch")
            writer.writerow([rnd+1,pos+1,mode,reps*12,reps*3072,elapsed,counter,*(mj[k] for k in ENERGY),
                             nll,correct,sum(vals)/12])
            sys.stdout.flush()
            log("counters",rnd+1,mode,json.dumps(raw))
            log("measured",rnd+1,mode,"ms/step",elapsed/(reps*12),"mJ/token",sum(mj.values())/(3072*reps))
            del prepared,item,traces,state,pending
        if rnd==3:
            idle("middle")
    idle("after")
    native.nf_energy_close()
    native.nf_input_close()
    native.nf_slots_close()
    calls=native.nf_prefix_end()
    require(calls==12*(3+rounds*reps),"Unexpected ANE evaluations")
    log("ane_calls",calls,"PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
