"""Verify continuous FFN runs from local logs. Requires only the Python standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random
from statistics import mean,median

from ffn_apple_summary import ROOT,RAILS,check,number,write
from ffn_input_summary import channels
from ffn_stream_windows import CORPUS,STEPS,SLOTS,SEQ,CHECKPOINTS,windows
from ffn_rope_summary import paired_interval

MODES=("fused","sdpa_table")
KINDS=("shared","trajectory","history")
LIMIT=.005
PAIRS=4
TOKENS=STEPS*SEQ
SIZES=dict(sdpa=3703296,attention_output=4718592,base=6144,compact=4718592,table=49152000)


def parse(base,reverse,manifest,expected_rate=1e-5):
    lines=base.with_suffix(".txt").read_text().splitlines()
    calls=2*SLOTS+STEPS*(1+PAIRS)+len(CHECKPOINTS)
    check(lines[-1]==f"ane_calls {calls} PASS","incomplete execution")
    for marker in ("same_address 12","verified_elements 7077888","attention_aliases 12"):
        check(lines.count(marker)==1,marker)
    audit={}
    timed,setup,counters,answers,background={},{},{},{},{}
    key_lengths=dict(run=0,learning_rate=0,first_rate=1,vs_initial=3,
                     windows=0,verified=0,checkpoint=2,state=1,heldout=3,probe=2,
                     gradient=2,loss=1,timed=2)
    for line in lines:
        fields=line.split()
        if not fields:
            continue
        if fields[0]=="stream":
            tag,*data=json.loads(line[7:])
            n=key_lengths[tag]
            store=timed if tag=="timed" else audit
            key=(tag,*data[:n])
            check(key not in store,key)
            store[key]=data[n:]
        elif fields[0] in ("choice","generation"):
            item=dict(v.split("=",1) for v in fields[1:])
            mode,step=item["mode"].rsplit("_",1)
            key=int(step),mode,fields[0],int(item["id"])
            check(key not in answers,key)
            if fields[0]=="choice":
                margin=float(item["logp_yes"])-float(item["logp_no"])
                check(math.isfinite(margin) and (margin>0)==int(item["correct"]),key)
                answers[key]=margin
            else:
                seq=list(map(int,item["tokens"].split("-")))
                check(0<len(seq)<=16 and (len(seq)==16 or seq[-1]==2) and all(0<=v<32000 for v in seq),key)
                answers[key]=seq
        elif fields[0]=="setup":
            _,part,size,ms,sample,mj=fields
            check(part not in setup and int(size)==SIZES[part] and abs(number(sample)-number(ms))<1,part)
            setup[part]=number(ms),number(mj)
        elif fields[:2]==["counters","setup"]:
            counters[fields[2]]=sum(channels(json.loads(line.split(maxsplit=3)[3])).values())
        elif fields[0]=="idle":
            background[fields[1]]=number(fields[-1])
    check(set(setup)==set(counters)==set(SIZES),"startup components")
    check(all(math.isclose(setup[k][1],v) for k,v in counters.items()),"startup energy")
    check(set(background)=={"before","after"},"background")
    check(audit["run",]==[STEPS,PAIRS,reverse],"run order")
    del audit["run",]
    if ("learning_rate",) in audit:
        check(audit["learning_rate",]==[expected_rate],"unexpected learning rate")
        for mode in MODES:
            estimate,=audit["first_rate",mode]
            check(math.isclose(number(estimate),expected_rate,rel_tol=1e-3),"Adam update size")
        check(sum(k[0]=="vs_initial" for k in audit)==(len(CHECKPOINTS)-1)*2*36,
              "incomplete comparisons to starting predictions")
    else:
        # Original archived run used a hard-coded 1e-5 Adam multiplier.
        check(expected_rate==1e-5 and not any(k[0] in ("first_rate","vs_initial") for k in audit),
              "missing learning rate")
    check(audit["windows",]==[[list(r) for r in manifest]],"training or validation data changed")
    check(audit["verified",]==[STEPS,STEPS*768*SEQ],"activation coverage")
    check(audit["checkpoint",0,"fused"]==audit["checkpoint",0,"sdpa_table"],"different initial states")
    for mode in MODES:
        hashes=[audit["checkpoint",step,mode][0] for step in CHECKPOINTS]
        check(all(len(x)==3 and all(len(v)==64 for v in x) for x in hashes),mode)
        check(all(len(set(component))==len(CHECKPOINTS) for component in zip(*hashes)),"state stalled")
    check(len(timed)==2*PAIRS and len(answers)==(2*len(CHECKPOINTS)-1)*12,"timing or answer coverage")
    rows=list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    check(len(rows)==2*PAIRS,"missing run")
    results=[]
    for i,r in enumerate(rows):
        pair,pos=i//2+1,i%2+1
        mode=MODES[(pos-1)^((pair-1)%2)^reverse]
        check((int(r["pair"]),int(r["position"]),r["mode"])==(pair,pos,mode),"order")
        check((int(r["steps"]),int(r["tokens"]))==(STEPS,TOKENS),"step count")
        raw,digest=timed["timed",pair,mode]
        check(digest==audit["checkpoint",STEPS,mode][0],"final weights or moments")
        energy=channels(raw)
        for key,v in energy.items():
            check(math.isclose(v,number(r[key+"_mj"]),abs_tol=1e-6) and
                  (v>0 or key=="ane" and mode=="fused"),"energy counter mismatch")
        duration=number(r["ms"])
        check(abs(number(r["counter_ms"])/duration-1)<.01,"misaligned energy sample")
        check(all((number(r[k])>0)==(mode=="sdpa_table") for k in ("ane_ms","pack_ms")),"incorrect path")
        losses=[number(audit["loss",step][MODES.index(mode)]) for step in range(1,STEPS+1)]
        check([number(r[key]) for key in ("first_loss","last_loss","mean_loss")]==
              [losses[0],losses[-1],sum(losses)/STEPS],"loss trace")
        results.append(dict(mode=mode,ms=duration,mj=sum(energy.values()),ane_ms=number(r["ane_ms"]),
                            pack_ms=number(r["pack_ms"]),**energy))
    print(base.name,"idle W",background)
    return (audit,answers),results,setup


def accuracy(audit,answers):
    quality,gradients,stats,states,losses=[],[],[],[],[]
    for step in CHECKPOINTS:
        if step:
            w,m,v,movement,delta=map(number,audit["state",step])
            # w uses the current MLX weights. Movement uses their initial norm.
            # delta * movement / w = ||W_current|| / ||W_initial||.
            check(movement>0 and (w==delta==0 or w>0 and
                  abs(delta*movement/w-1)<=movement+1e-6),"inconsistent parameter drift")
            states.append(dict(step=step,weight_l2=w,adam_m_l2=m,adam_v_l2=v,
                               mlx_change_l2=movement,gap_over_mlx_change=delta))
        for mode in (MODES if step else MODES[:1]):
            held=[audit["heldout",step,mode,i] for i in range(36)]
            for i,(nll,correct,changed,digest) in enumerate(held):
                ref=audit["heldout",step,"fused",i]
                check(number(nll)>0 and 0<=correct<=SEQ and abs(correct-ref[1])<=changed<=SEQ and
                      len(digest)==64 and (changed==0)==(digest==ref[3]),"held-out predictions")
            def choices(m):
                return [answers[step,m,"choice",i]>0 for i in range(8)]
            same=sum(answers[step,mode,"generation",i]==answers[step,"fused","generation",i] for i in range(4))
            original=sum(answers[step,mode,"generation",i]==answers[0,"fused","generation",i] for i in range(4))
            quality.append(dict(step=step,mode=mode,nll=mean(h[0] for h in held),
                    correct=sum(h[1] for h in held),changed_vs_mlx=sum(h[2] for h in held),
                    main_nll=mean(h[0] for h in held[:4]),main_correct=sum(h[1] for h in held[:4]),
                    extra_nll=mean(h[0] for h in held[4:]),extra_correct=sum(h[1] for h in held[4:]),
                    choices=sum(choices(mode)),lt=sum(choices(mode)[-2:]),
                    matching_choices=sum(x==y for x,y in zip(choices(mode),choices("fused"))),
                    matching_continuations=same,matching_initial=original))
            if ("learning_rate",) in audit:
                counters=[0,0,0]
                if step:
                    for i,h in enumerate(held):
                        initial=audit["heldout",0,"fused",i]
                        changed,fixed,lost=audit["vs_initial",step,mode,i]
                        check(0<=fixed<=SEQ-initial[1] and 0<=lost<=initial[1] and
                              fixed+lost<=changed<=SEQ and fixed-lost==h[1]-initial[1] and
                              (changed==0)==(initial[3]==h[3]),"invalid starting prediction comparison")
                        counters=[a+b for a,b in zip(counters,(changed,fixed,lost))]
                quality[-1].update(changed_vs_initial=counters[0],fixed=counters[1],lost=counters[2],
                                   matching_initial_choices=sum(v==(answers[0,"fused","choice",i]>0)
                                                                for i,v in enumerate(choices(mode))))
    check(abs(quality[0]["main_nll"]-.6619872132)<1e-6 and quality[0]["main_correct"]==797,"checkpoint")
    for i in range(1,STEPS+1):
        a,b=audit["loss",i]
        losses.append(dict(step=i,fused=a,sdpa_table=b,delta=b-a))
    for tag,points in (("gradient",range(1,STEPS+1)),("probe",CHECKPOINTS)):
        for i in points:
            for kind in KINDS:
                pooled,errors=audit[tag,i,kind]
                check(len(errors)==36 and min(map(number,errors))<=number(pooled)<=max(errors),"gradient L2")
                if i==(1 if tag=="gradient" else 0) and kind=="history":
                    check(max(errors)==0,"nonzero initial history")
                for j,error in enumerate(errors):
                    gradients.append(dict(sample=tag,step=i,comparison=kind,layer=j//3,gradient="dW"+str(1+j%3),
                                          relative_l2=error,over_limit=int(error>LIMIT)))
        spans=[(i,i) for i in points] if tag=="probe" else [(1,STEPS)]+[(s+1,s+64) for s in range(0,STEPS,64)]
        for start,end in spans:
            for kind in KINDS:
                data=[audit[tag,i,kind] for i in range(start,end+1)]
                peak,i,j=max((v,i,j) for i,(_,a) in enumerate(data) for j,v in enumerate(a))
                stats.append(dict(sample=tag,start=start,end=end,comparison=kind,matrices=len(data)*36,
                    over_limit=sum(v>LIMIT for _,a in data for v in a),
                    steps_over=sum(max(a)>LIMIT for _,a in data),peak=peak,step=start+i,layer=j//3,
                    gradient="dW"+str(j%3+1),median_step_peak=median(max(a) for _,a in data),
                    median_pooled=median(p for p,_ in data),max_pooled=max(p for p,_ in data)))
    return dict(quality=quality,gradients=gradients,errors=stats,states=states,losses=losses)


def performance(runs,setups):
    results,comparisons=[],[]
    for label,indices in (("first",[0]),("reverse",[1]),("both",[0,1])):
        metrics={}
        for mode in MODES:
            samples=[r for i in indices for r in runs[i] if r["mode"]==mode]
            def vector(key):
                return [r[key] for r in samples]
            metrics[mode]=dict(time=vector("ms"),energy=vector("mj"))
            duration=mean(vector("ms"))
            energy=mean(vector("mj"))
            def setup_avg(j):
                return mean(sum(v[j] for v in setups[i].values()) for i in indices) if mode=="sdpa_table" else 0
            results.append(dict(scope=label,mode=mode,trajectories=len(samples),
                steps_each=STEPS,tokens_each=TOKENS,total_s=sum(vector("ms"))/1000,total_j=sum(vector("mj"))/1000,
                seconds_256=duration/1000,joules_256=energy/1000,step_ms=duration/STEPS,
                median_step_ms=median(vector("ms"))/STEPS,tokens_s=1000*TOKENS/duration,
                mj_token=energy/TOKENS,median_mj_token=median(vector("mj"))/TOKENS,
                ane_step_ms=mean(vector("ane_ms"))/STEPS,pack_step_ms=mean(vector("pack_ms"))/STEPS,
                ane_setup_ms=setup_avg(0),ane_setup_j=setup_avg(1)/1000,
                seconds_256_with_setup=(duration+setup_avg(0))/1000,joules_256_with_setup=(energy+setup_avg(1))/1000,
                **{rail+"_mj_token":mean(vector(rail))/TOKENS for rail in RAILS}))
        row=dict(scope=label,pairs=PAIRS*len(indices))
        for key in ("time","energy"):
            a,b=[metrics[mode][key] for mode in MODES]
            savings=[100*(1-y/x) for x,y in zip(a,b)]
            low,high=paired_interval(a,b,PAIRS)
            for title,v in dict(saved_pct=100*(1-sum(b)/sum(a)),median_pct=median(savings),
                     wins=sum(d>0 for d in savings),min_pct=min(savings),max_pct=max(savings),
                     low_pct=low,high_pct=high).items():
                row[key+"_"+title]=v
        comparisons.append(row)
    return dict(summary=results,pairs=comparisons)


def paired_runs(base,repeat,manifest,rate):
    a,r,s=parse(base,False,manifest,rate)
    b,r2,s2=parse(repeat,True,manifest,rate)
    check(a==b,"replayed inputs, losses, gradients, weights, moments or answers changed")
    tables=accuracy(*a)
    tables.update(performance([r,r2],[s,s2]))
    return a,tables


def rate_comparison(reference,current,rate):
    (old,old_answers),old_tables=reference
    (new,new_answers),new_tables=current
    # Check that both rates start from the exact same optimizer, windows,
    # pre-update loss, gradients, evaluation predictions and answers.
    for key,value in old.items():
        if (key[0] in ("windows","verified") or
                (key[0] in ("checkpoint","heldout","probe") and key[1]==0) or
                (key[0] in ("gradient","loss") and key[1]==1)):
            check(new[key]==value,("baseline changed",key))
    check({k:v for k,v in old_answers.items() if k[0]==0}==
          {k:v for k,v in new_answers.items() if k[0]==0},"initial answers changed")
    for mode in MODES:
        check(new["checkpoint",STEPS,mode]!=old["checkpoint",STEPS,mode],"unchanged final state across rates")
    rows=[]
    for lr,tables in ((1e-5,old_tables),(rate,new_tables)):
        for mode in MODES:
            src=next(x for x in tables["summary"] if x["scope"]=="both" and x["mode"]==mode)
            q=next(x for x in tables["quality"] if x["step"]==STEPS and x["mode"]==mode)
            start=tables["quality"][0]
            row=dict(learning_rate=lr,mode=mode,seconds_256=src["seconds_256"],joules_256=src["joules_256"],
                     step_ms=src["step_ms"],mj_token=src["mj_token"],nll=q["nll"],correct=q["correct"],
                     nll_change=q["nll"]-start["nll"],net_correct=q["correct"]-start["correct"],
                     choices=q["choices"],matching_initial=q["matching_initial"])
            for entry in tables["errors"]:
                if entry["sample"]=="gradient" and entry["start"]==1 and entry["end"]==STEPS:
                    name=entry["comparison"]
                    row[name+"_max_l2"]=entry["peak"] if mode=="sdpa_table" else ""
                    row[name+"_over_limit"]=entry["over_limit"] if mode=="sdpa_table" else ""
            rows.append(row)
    # Resample matched windows, never treat 9,216 adjacent tokens or
    # deterministic replays as independent observations.
    diffs=[]
    for mode in MODES:
        for label,control,step in (("initial",new,0),("1e-5",old,STEPS)):
            before=[control["heldout",step,mode if step else "fused",i] for i in range(36)]
            after=[new["heldout",STEPS,mode,i] for i in range(36)]
            for j,metric in enumerate(("nll","correct")):
                delta=[b[j]-a[j] for a,b in zip(before,after)]
                rng=Random(20261216)
                divisor=1 if j else len(delta)
                samples=sorted(sum(rng.choices(delta,k=36))/divisor for _ in range(10000))
                diffs.append(dict(mode=mode,control=label,metric=metric,delta=sum(delta)/divisor,
                                  low=samples[249],high=samples[9749],lower_windows=sum(d<0 for d in delta),
                                  equal_windows=delta.count(0),higher_windows=sum(d>0 for d in delta)))
    return dict(rates=rows,quality_deltas=diffs)


def main(base,repeat,rate=1e-5,reference=None):
    check(hashlib.sha256(CORPUS.read_bytes()).hexdigest()==
          "8fed3d0b55e1b47bbb0a854cd5988d6a4bcc2a2d48e3bee44359ce4ae84d26f1","different corpus")
    _,_,manifest=windows()
    current=paired_runs(base,repeat,manifest,rate)
    tables=current[1]
    if reference:
        original=paired_runs(*reference,manifest,1e-5)
        tables.update(rate_comparison(original,current,rate))
    tables["windows"]=[dict(split="train" if i<STEPS else "eval",index=i+1 if i<STEPS else i-STEPS+1,
                            offset=pos,sha256=digest) for i,(pos,digest) in enumerate(manifest)]
    for name,rows in tables.items():
        write(base.parent/(base.name+"-"+name+".csv"),rows)
    print("Verified",len(tables["windows"]),"windows;",len(tables["gradients"]),"gradient comparisons")
    print(tables["pairs"][-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate",type=float,default=1e-5)
    parser.add_argument("--reference",type=Path,nargs=2,help="Original 1e-5 log stems")
    parser.add_argument("bases",type=Path,nargs="*")
    args=parser.parse_args()
    def archived(stem):
        return [ROOT/f"ffn-stream{stem}-2026-12-16{suffix}" for suffix in ("","-repeat")]
    if not args.bases and args.learning_rate not in (1e-5,3e-6):
        parser.error("provide both log stems for a custom learning rate")
    bases=args.bases or archived("-lr3" if args.learning_rate==3e-6 else "")
    check(len(bases)==2,"expected two runs")
    reference=args.reference or (archived("") if args.learning_rate!=1e-5 else None)
    main(*bases,rate=args.learning_rate,reference=reference)
