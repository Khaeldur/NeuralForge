"""Verify the paired RoPE, SDPA or W_o experiment and rebuild its tables using only Python."""
import csv
from itertools import permutations
import json
import math
from pathlib import Path
from random import Random
from statistics import mean,median
import sys
from ffn_apple_summary import ROOT,RAILS,check,number,write
from ffn_input_summary import channels
from ffn_qkv_summary import compare
from ffn_tool_summary import read_evidence

MODES=("fused","fixed_table","rope_table")
WO_MODES=("fused","sdpa_table","wo_table")
PAIRS=(("fixed_table","rope_table"),("fused","rope_table"),("fused","fixed_table"))


def paired_interval(control,candidate,rounds,*,include_median=False):
    """Resample whole paired rounds within each run, keeping run weights fixed."""
    rng=Random(20261216)
    runs=[range(i,i+rounds) for i in range(0,len(control),rounds)]
    savings=[]
    medians=[]
    ratios=[100*(1-y/x) for x,y in zip(control,candidate)]
    for _ in range(10000):
        indexes=[i for run in runs for i in rng.choices(run,k=rounds)]
        savings.append(100*(1-sum(candidate[i] for i in indexes)/sum(control[i] for i in indexes)))
        if include_median:
            medians.append(median(ratios[i] for i in indexes))
    savings.sort()
    if include_median:
        medians.sort()
        return savings[249],savings[9749],medians[249],medians[9749]
    return savings[249],savings[9749]


def read_run(base,reverse,interleave=False,sdpa=False,wo=False):
    sdpa=sdpa or wo
    if wo:
        modes,cycles,calls=WO_MODES,4,7344
        groups=modes[1:]+("wo_vs_sdpa",)
    elif sdpa:
        modes,cycles,calls=MODES+("sdpa_table",),1,4872
        groups=modes[1:]+("sdpa_vs_rope","sdpa_vs_fixed")
    else:
        modes,cycles,calls=MODES,5 if interleave else 1,1500
        groups=modes[1:]+("rope_vs_fixed",)
    orders=list(permutations(modes))*cycles
    block_steps=24 if sdpa else 720//len(orders)
    lines=base.with_suffix(".txt").read_text().splitlines()
    check(lines[-1]==f"ane_calls {calls} PASS","incomplete execution")
    for marker in ("same_address 12","verified_elements 7077888","attention_aliases 12" if sdpa else "v_unchanged 2359296"):
        check(marker in lines,marker)
    warm,initial,grads,counters,answers,margins,extra=read_evidence(lines,modes,len(modes)*len(orders),1,len(groups))
    check(abs(initial["fused"][0]-0.6619872132)<1e-6 and initial["fused"][1]==797,"checkpoint")
    check(set(grads)=={(m,i) for m in groups for i in range(12)},"gradient coverage")
    causal={"causal":set(),"causal_wo":set()}
    setup,hashes,projection,idle,raw_setup={},{},{},[],{}
    for line in lines:
        items=line.split()
        if not items:
            continue
        if items[0]=="attention":
            _,i,rel,peak,first=items
            key="SDPA",int(i)
            check(key not in projection and number(first)==0 and 0<=number(rel)<=.005 and number(peak)>=0,key)
            projection[key]=number(rel),number(peak)
        elif items[0] in causal:
            label,i,count=items
            check(int(count)==255 and int(i) not in causal[label],"causal boundaries")
            causal[label].add(int(i))
        elif items[0]=="projection":
            _,name,i,rel,peak=items
            key=name,int(i)
            check(key not in projection and number(rel)<=.005,key)
            projection[key]=number(rel),number(peak)
        elif items[0]=="setup":
            _,part,size,wall,counter,energy=items
            check(part not in setup and abs(number(counter)-number(wall))<1,part)
            setup[part]=int(size),number(wall),number(energy)
        elif items[:2]==["counters","setup"]:
            raw_setup[items[2]]=sum(channels(json.loads(line.split(maxsplit=3)[3])).values())
        elif items[0]=="warm":
            check(len(items[5])==64,items[1])
            hashes[items[1]]=items[5]
        elif items[0]=="idle":
            idle.append(number(items[-1]))
    check(len(idle)==3,"idle measurements")
    print(base.name,"idle W",idle)
    components=("SDPA",) if sdpa else ("Q","K","SDPA")
    if wo:
        components+=("Wo","SDPA_Wo","Wo_first")
        check([line for line in lines if line.startswith("wo_scale ")]==["wo_scale 128"],"W_o scale")
        check(causal["causal_wo"]==set(range(12)),"incomplete W_o mask test")
        check(lines.count(f"worst_grad {max(map(max,grads.values()))}")==1,"gradient maximum")
    check(set(projection)=={(k,i) for k in components for i in range(12)},"projection coverage")
    kernels=["fixed","rope"]
    sizes=dict(fixed=3539072,rope=3572096,base=6144,compact=4718592,table=49152000)
    if sdpa:
        check(causal["causal"]==set(range(12)),"incomplete mask test")
        kernels.append("sdpa")
        sizes.update(sdpa=3703296,attention_output=4718592)
    if wo:
        kernels.append("wo")
        sizes["wo"]=sizes["sdpa"]+768*768*2+128
    check(list(setup)[:len(kernels)]==(kernels[::-1] if reverse else kernels),"startup order")
    for name,length in sizes.items():
        check(setup[name][0]==length and math.isclose(setup[name][2],raw_setup[name]),name)

    records=list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    rows={(int(r["round"]),r["mode"]):r for r in records}
    check(len(records)==len(rows)==len(modes)*len(orders),"missing comparison blocks")
    for rnd,order in enumerate(orders[::-1] if reverse else orders,1):
        for pos,mode in enumerate(order,1):
            key=rnd,mode
            r=rows[key]
            check(int(r["position"])==pos and int(r["steps"])==block_steps and int(r["tokens"])==block_steps*256,key)
            check(tuple(number(r[k]) for k in ("train_nll","nll","correct"))==warm[mode],key)
            check(abs(number(r["counter_ms"])/number(r["ms"])-1)<.01,key)
            check(number(r["cpu_input_ms"])==0,key)
            for k in ("ane_call_ms","pack_wall_ms","pack_gpu_ms","pack_submit_ms"):
                check((number(r[k])>0)==(mode!="fused"),key)
            for rail,mj in counters[key].items():
                check(math.isclose(mj,number(r[rail+"_mj"]),abs_tol=1e-6),key)
                check(mj>0 or (rail=="ane" and mode=="fused"),key)
            r["energy_mj"]=sum(counters[key].values())
    return (warm,grads,answers,margins,extra,hashes,projection),rows,setup


def scale_comparison(base,scaled_grads,scaled_projection):
    """Keep the rejected, unscaled diagnostic separate from accepted timing runs."""
    path=base.parent/(base.name+"-unscaled.txt")
    if not path.exists():
        return
    lines=path.read_text().splitlines()
    check(lines[-1]=="ValueError: FFN gradient limit exceeded","expected rejected W_o control")
    raw_grads,raw_projection={},{}
    for line in lines:
        fields=line.split()
        if not fields:
            continue
        if fields[0]=="grad":
            key=fields[1],int(fields[2])
            check(key not in raw_grads and len(fields)==39,key)
            raw_grads[key]=list(map(number,fields[3:]))
        elif fields[0]=="projection":
            key=fields[1],int(fields[2])
            check(key not in raw_projection,key)
            raw_projection[key]=number(fields[3]),number(fields[4])
        elif fields[0]=="attention":
            key="SDPA",int(fields[1])
            check(key not in raw_projection and number(fields[4])==0,key)
            raw_projection[key]=number(fields[2]),number(fields[3])
    check(raw_grads.keys()==scaled_grads.keys() and raw_projection.keys()==scaled_projection.keys(),
          "unscaled W_o diagnostic coverage")
    for i in range(12):
        check(raw_grads["sdpa_table",i]==scaled_grads["sdpa_table",i] and
              raw_projection["SDPA",i]==scaled_projection["SDPA",i],"SDPA control changed")
    check(max(map(max,raw_grads.values()))>.005,"unscaled gradient threshold")
    records=[]
    for scale,grad,proj in [(1,raw_grads,raw_projection),(128,scaled_grads,scaled_projection)]:
        for label in ("Wo","SDPA_Wo","Wo_first","sdpa_table","wo_table","wo_vs_sdpa"):
            errors=([proj[label,i][0] for i in range(12)] if (label,0) in proj else
                    [v for i in range(12) for v in grad[label,i]])
            records.append(dict(scale=scale,comparison=label,count=len(errors),max_relative_l2=max(errors),
                                over_0_005=sum(v>.005 for v in errors)))
    write(base.parent/(base.name+"-scale.csv"),records)


def main(base,repeat,interleaved=None,*,sdpa=False,wo=False,recheck=None):
    sdpa=sdpa or wo
    if wo:
        modes=WO_MODES
        comparisons=[("sdpa_table","wo_table"),("fused","wo_table"),("fused","sdpa_table")]
    else:
        modes=MODES+("sdpa_table",) if sdpa else MODES
        comparisons=[(m,"sdpa_table") for m in ("rope_table","fixed_table","fused")] if sdpa else PAIRS
    evidence,rows,setup=read_run(base,False,sdpa=sdpa,wo=wo)
    other,rows2,setup2=read_run(repeat,True,sdpa=sdpa,wo=wo)
    check(evidence==other,"repeated projections, gradients, weights or answers changed")
    warm,grads,answers,margins,extra,hashes,projection=evidence
    gradients=[dict(comparison=m,step=i+1,layer=j//3,gradient="dW"+str(1+j%3),relative_l2=v)
               for (m,i),g in grads.items() for j,v in enumerate(g)]
    projections=[dict(component=name,step=i+1,relative_l2=v[0],max_abs=v[1])
                 for (name,i),v in projection.items()]
    out,pairs=[],[]
    scopes=[("first",[rows],[setup]),("reverse",[rows2],[setup2]),
            ("both",[rows,rows2],[setup,setup2])]
    if recheck:
        check(wo and len(recheck)==2,"expected a second W_o pair")
        reruns=[]
        starts=[]
        for i,path in enumerate(recheck):
            audit,run,init=read_run(path,bool(i),wo=True)
            check(audit==evidence,"W_o recheck changed accuracy or final weights")
            scopes.append(("recheck_reverse" if i else "recheck_first",[run],[init]))
            reruns.append(run)
            starts.append(init)
        scopes.extend([("recheck",reruns,starts),
                       ("forward_runs",[rows,reruns[0]],[setup,starts[0]]),
                       ("reverse_runs",[rows2,reruns[1]],[setup2,starts[1]]),
                       ("all",[rows,rows2,*reruns],[setup,setup2,*starts])])
    if interleaved:
        audit,third,setup3=read_run(interleaved,False,True)
        check(audit==evidence,"interleaved results changed")
        scopes.append(("interleaved",[third],[setup3]))
    if wo:
        scale_comparison(base,grads,projection)
    for name,blocks,setups in scopes:
        rounds=len(blocks[0])//len(modes)
        block_steps=int(blocks[0][1,"fused"]["steps"])
        def samples(mode,field):
            return [number(b[i,mode][field]) for b in blocks for i in range(1,rounds+1)]
        for m in modes:
            check(warm[m][2]==799 and abs(warm[m][1]-warm["fused"][1])<1e-5,m)
            choices=[answers[m,"choice",i] for i in range(8)]
            matches=sum(answers[m,"generation",i]==answers["fused","generation",i] for i in range(4))
            held=[extra[m,i] for i in range(32)]
            duration=samples(m,"ms")
            energy=samples(m,"energy_mj")
            steps=block_steps*len(duration)
            pieces=[] if m=="fused" else [m.split("_")[0],"base","compact","table"]
            if wo and pieces:
                pieces.append("attention_output")
            def startup(j):
                return mean(sum(s[p][j] for p in pieces) for s in setups)
            r=dict(scope=name,mode=m,steps=steps,tokens=steps*256,total_s=sum(duration)/1000,total_j=sum(energy)/1000,
                   block_steps=block_steps,step_ms=mean(duration)/block_steps,median_step_ms=median(duration)/block_steps,
                   tokens_s=256000*steps/sum(duration),mj_token=mean(energy)/(block_steps*256),
                   median_mj_token=median(energy)/(block_steps*256),ane_setup_ms=startup(1),ane_setup_j=startup(2)/1000)
            r[f"ms_{rounds*block_steps}_with_ane_setup"]=sum(duration)/len(blocks)+startup(1)
            r[f"j_{rounds*block_steps}_with_ane_setup"]=(sum(energy)/len(blocks)+startup(2))/1000
            for rail in RAILS:
                r[rail+"_mj_token"]=sum(samples(m,rail+"_mj"))/(256*steps)
            for k in ("pack_wall_ms","pack_gpu_ms","ane_call_ms","process_cpu_ms"):
                r[k+"_step"]=mean(samples(m,k))/block_steps
            r.update(max_grad_l2=max((max(g) for (mode,i),g in grads.items() if mode==m),default=0),
                     max_grad_l2_vs_fixed=max((max(g) for (comparison,i),g in grads.items()
                                                if comparison==m.split("_")[0]+"_vs_fixed"),default=""),
                     nll=warm[m][1],correct=warm[m][2],extra_nll=mean(h[1] for h in held),
                     extra_correct=sum(h[2] for h in held),extra_changed_vs_mlx=sum(h[3] for h in held),
                     choice_correct=sum(choices),correct_lt=sum(choices[-2:]),matching_continuations=matches,
                     matching_choices=sum(v==answers["fused","choice",i] for i,v in enumerate(choices)),
                     max_margin_delta=max(abs(margins[m,i]-margins["fused",i]) for i in range(8)),ffn_sha256=hashes[m])
            if wo:
                del r["max_grad_l2_vs_fixed"]
                r["max_grad_l2_vs_sdpa"]=max(max(grads["wo_vs_sdpa",i]) for i in range(12)) if m=="wo_table" else ""
                r["output_bytes_step"]=0 if m=="fused" else 768*256*2
                r["wo_scale"]=128 if m=="wo_table" else ""
            elif sdpa:
                r["max_grad_l2_vs_rope"]=max(max(grads["sdpa_vs_rope",i]) for i in range(12)) if m=="sdpa_table" else ""
                r["output_bytes_step"]=dict(fused=0,sdpa_table=768*256*2).get(m,3*768*256*2)
            out.append(r)
        compared=compare(name,samples,comparisons)
        if sdpa:
            for row in compared:
                for label,field in (("time","ms"),("energy","energy_mj")):
                    interval=paired_interval(samples(row["control"],field),samples(row["candidate"],field),
                                             rounds,include_median=wo)
                    row[label+"_bootstrap_low_pct"],row[label+"_bootstrap_high_pct"]=interval[:2]
                    if wo:
                        row[label+"_median_low_pct"],row[label+"_median_high_pct"]=interval[2:]
        pairs.extend(compared)
    for suffix,data in (("summary",out),("pairs",pairs),("gradients",gradients),("projections",projections)):
        write(base.parent/(base.name+"-"+suffix+".csv"),data)


if __name__=="__main__":
    if sys.argv[1:2] in (["--sdpa"],["--wo"]):
        name=sys.argv[1][2:]
        suffixes=("","-repeat","-recheck","-recheck-repeat") if name=="wo" else ("","-repeat")
        bases=list(map(Path,sys.argv[2:])) or [ROOT/f"ffn-{name}-2026-12-16{s}" for s in suffixes]
        check(len(bases)==2 or (name=="wo" and len(bases)==4),"expected paired runs")
        main(*bases[:2],sdpa=True,wo=name=="wo",recheck=bases[2:])
    elif len(sys.argv)>1:
        main(*map(Path,sys.argv[1:]))
    else:
        main(ROOT/"ffn-rope-2026-12-16",ROOT/"ffn-rope-2026-12-16-repeat",ROOT/"ffn-rope-2026-12-16-interleaved")
