"""Check the head-to-head tool benchmark without needing MLX or PyTorch."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys
from ffn_apple_summary import ROOT, RAILS, check, number, write
from ffn_input_summary import channels
from ffn_qkv_summary import compare

MODES=("fused","fixed_table","mlx_lm","torch_mps")


def read_evidence(lines,modes,nblocks,ninitial,gradient_groups=3):
    warm,initial,grads,counters,answers,margins={},{},{},{},{},{}
    holdout={}
    for line in lines:
        words=line.split()
        if not words:
            continue
        if words[0]=="initial":
            initial[words[1]]=tuple(map(number,words[2:]))
        if words[0]=="warm":
            warm[words[1]]=tuple(map(number,words[2:5]))
        if words[0]=="heldout":
            _,mode,i,pos,nll,correct,changed,digest=words
            key=mode,int(i)
            check(key not in holdout and 0<=int(correct)<=256 and 0<=int(changed)<=256,key)
            holdout[key]=(int(pos),number(nll),int(correct),int(changed),digest)
        if words[0]=="grad":
            key=words[1],int(words[2])
            check(key not in grads and len(words)==39,key)
            grads[key]=list(map(number,words[3:]))
            check(max(grads[key])<=.005,key)
        if words[0]=="counters" and words[1].isdigit():
            key=int(words[1]),words[2]
            check(key not in counters,key)
            counters[key]=channels(json.loads(line.split(maxsplit=3)[3]))
        if words[0] in ("choice","generation"):
            f=dict(w.split("=",1) for w in words[1:])
            key=f["mode"],words[0],int(f["id"])
            check(key not in answers,key)
            if words[0]=="generation":
                answers[key]=f["tokens"]
                check(len(f["tokens"].split("-"))==16,key)
            else:
                answers[key]=int(f["correct"])
                gap=float(f["logp_yes"])-float(f["logp_no"])
                check(math.isfinite(gap) and (gap>0)==answers[key],key)
                margins[f["mode"],key[2]]=gap
    check(len(grads)==12*gradient_groups and len(answers)==12*len(modes) and len(counters)==nblocks,"missing evidence")
    check(len(initial)==ninitial and len(set(initial.values()))==1,"starting scores")
    check(len(holdout)==32*len(modes),"extra validation windows")
    positions=[holdout["fused",i][0] for i in range(32)]
    previous=[int(line.split()[1].split("=")[1]) for line in lines if line.startswith("window=")]
    check(len(previous)==16 and positions[0]>max(previous)+256 and all(b-a>256 for a,b in zip(positions,positions[1:])),
          "overlapping extra windows")
    for (mode,i),(pos,nll,correct,changed,digest) in holdout.items():
        ref=holdout["fused",i]
        check(pos==ref[0] and (changed==0)==(digest==ref[4]) and abs(correct-ref[2])<=changed,(mode,i))
    return warm,initial,grads,counters,answers,margins,holdout


def main(base):
    lines=base.with_suffix(".txt").read_text().splitlines()
    check(lines[-1]=="ane_calls 324 PASS","incomplete execution")
    warm,initial,grads,counters,answers,margins,holdout=read_evidence(lines,MODES,32,3)
    records=list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    rows={(int(r["round"]),r["mode"]):r for r in records}
    check(len(rows)==len(records)==32,"incomplete rounds")
    for rnd in range(8):
        for pos,idx in enumerate((0,1,3,2)):
            mode=MODES[(idx+rnd)%4]
            key=rnd+1,mode
            r=rows[key]
            check(int(r["position"])==pos+1 and int(r["steps"])==36 and int(r["tokens"])==9216,key)
            check(tuple(number(r[k]) for k in ("train_nll","nll","correct"))==warm[mode],key)
            check(abs(number(r["counter_ms"])/number(r["ms"])-1)<.01,key)
            for rail,mj in counters[key].items():
                check(math.isclose(mj,number(r[rail+"_mj"]),abs_tol=1e-6),key)
                check(mj>0 or (rail=="ane" and mode!="fixed_table"),key)
            r["energy_mj"]=sum(counters[key].values())
            r["ane_call_ms"]=0

    def samples(mode,field):
        return [number(rows[i,mode][field]) for i in range(1,9)]
    out=[]
    for mode in MODES:
        duration=samples(mode,"ms")
        energy=samples(mode,"energy_mj")
        steps=288
        check(warm[mode][2]==799 and abs(warm[mode][1]-warm["fused"][1])<1e-5,mode)
        choices=[answers[mode,"choice",i] for i in range(8)]
        matches=sum(answers[mode,"generation",i]==answers["fused","generation",i] for i in range(4))
        item=dict(mode=mode,steps=steps,tokens=steps*256,total_s=sum(duration)/1000,total_j=sum(energy)/1000,
                  step_ms=sum(duration)/steps,median_step_ms=median(duration)/36,tokens_s=steps*256000/sum(duration),
                  mj_token=sum(energy)/(steps*256),median_mj_token=median(energy)/9216,
                  max_grad_l2=max((max(v) for (m,i),v in grads.items() if m==mode),default=0),
                  nll=warm[mode][1],correct=warm[mode][2],choice_correct=sum(choices),
                  correct_lt=sum(choices[-2:]),matching_continuations=matches,
                  max_margin_delta=max(abs(margins[mode,i]-margins["fused",i]) for i in range(8)))
        for k in RAILS:
            item[k+"_mj_token"]=sum(samples(mode,k+"_mj"))/(256*steps)
        extra=[holdout[mode,i] for i in range(32)]
        item.update(extra_tokens=8192,extra_nll=sum(t[1] for t in extra)/32,
                    extra_correct=sum(t[2] for t in extra),extra_changed_vs_mlx=sum(t[3] for t in extra))
        out.append(item)
        print(mode,*[round(item[k],7) for k in ("step_ms","mj_token","max_grad_l2","nll","choice_correct","matching_continuations")])
    pairs=compare("tools",samples,[(m,"fixed_table") for m in MODES if m!="fixed_table"])
    detail=[dict(mode=m,step=i+1,layer=j//3,gradient="dW"+str(j%3+1),relative_l2=e)
            for (m,i),g in grads.items() for j,e in enumerate(g)]
    for suffix,data in (("summary",out),("pairs",pairs),("gradients",detail)):
        write(base.parent/(base.name+"-"+suffix+".csv"),data)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"ffn-tools-2026-12-16")
