"""Verify the paired input benchmark, including counters, gradients and predictions."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

from ffn_apple_summary import ROOT, RAILS, ROUNDS, check, number, write

MODES = ("fused","fused_share16","metal_table","metal_direct")
STEPS = 120
TOKENS = STEPS*256


def channels(raw):
    scale = {"nJ":1e-6,"uJ":1e-3,"mJ":1.,"J":1000.}
    check(len(raw)==7,"power channels")
    values = {k:number(v)*scale[u] for k,u,v in raw}
    return {rail:sum(values[k] for k in keys) for rail,keys in RAILS.items()}


def parse_log(lines, fixed=False):
    modes = MODES+("fixed_table","fixed_direct") if fixed else MODES
    expected = 3732 if fixed else 2964
    check(lines[-1]==f"ane_calls {expected} PASS","incomplete run or request count")
    check("same_address 12" in lines and "verified_elements 7077888" in lines,"surface integrity")
    answers = {m:{} for m in modes}
    margins = {m:{} for m in modes}
    projection_checks = set()
    gradients, warm, counters, idle, audits, setup = {},{},{},[],{},{}
    for line in lines:
        words = line.split()
        if not words:
            continue
        if words[0]=="grad":
            _,mode,i,*values = words
            key = mode,int(i)
            check(len(values)==36 and key not in gradients,line)
            gradients[key] = [number(v) for v in values]
            check(max(gradients[key])<=0.005,key)
        elif words[0]=="paired_qkv":
            _,mode,i,changed,err = words
            check(int(changed)==0 and number(err)==0,line)
            projection_checks.add((mode,int(i)))
        elif words[0]=="audit":
            _,mode,i,*values = words
            key = mode,int(i)
            check(len(values)==6 and key not in audits,key)
            audits[key] = [number(v) for v in values]
            check(max(audits[key][1::3])<=0.005,key)
        elif words[0] in ("choice","generation"):
            f = dict(word.split("=",1) for word in words[1:])
            a = answers[f["mode"]]
            key = words[0],int(f["id"])
            check(key not in a,key)
            a[key] = f["tokens"] if key[0]=="generation" else int(f["correct"])
            if key[0]=="choice":
                margin = float(f["logp_yes"])-float(f["logp_no"])
                check(math.isfinite(margin) and (margin>0)==a[key],key)
                margins[f["mode"]][key[1]]=margin
        elif words[0]=="warm":
            warm[words[1]]=tuple(number(v) for v in words[2:5])+(words[5],)
        elif words[0]=="setup":
            _,part,size,wall,counter,energy = words
            check(abs(number(counter)-number(wall))<1,part)
            setup[part] = (int(size),number(wall),number(energy))
        elif words[0]=="counters" and (words[1].isdigit() or words[1]=="setup"):
            raw = channels(json.loads(line.split(maxsplit=3)[3]))
            if words[1]=="setup":
                check(math.isclose(setup[words[2]][2],sum(raw.values())),line)
                key = "setup",words[2]
            else:
                key = int(words[1]),words[2]
            check(key not in counters,key)
            counters[key] = raw
        elif words[0]=="idle":
            idle.append(number(words[-1]))
    check(len(counters)==(43 if fixed else 35) and len(idle)==3,"missing power samples")
    print("Idle rail sums (W)",[round(x,3) for x in idle])
    check(len(gradients)==12*(len(modes)-1) and len(audits)==12*(len(modes)-2),"missing audits")
    if fixed:
        check(projection_checks=={(m,i) for m in modes[4:] for i in range(12)},"missing QKV checks")
        for mode,base in zip(modes[4:],modes[2:4]):
            check(warm[mode]==warm[base] and margins[mode]==margins[base],mode)
            for i in range(12):
                check(gradients[mode,i]==gradients[base,i] and audits[mode,i]==audits[base,i],mode)
    for mode in modes:
        a = answers[mode]
        check(a==answers["fused"] and len(a)==12,(mode,"answers"))
        check([a["choice",i] for i in range(8)]==[1]*6+[0]*2,"unexpected cloze")
        check(all(len(a["generation",i].split("-"))==16 for i in range(4)),mode)
        check(warm[mode][2]==799 and abs(warm[mode][1]-warm["fused"][1])<1e-5,mode)
    check(warm["fused_share16"]==warm["metal_table"],"FFN weight digest or loss")
    for i in range(12):
        check(not any(audits["metal_table",i]),"FP16 bits")
        check(gradients["metal_table",i]==gradients["fused_share16",i],"gradient errors")
    return warm,counters,gradients,audits,setup,margins


def load_run(base):
    records = list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    warm,counters,gradients,audits,setup,margins = parse_log(base.with_suffix(".txt").read_text().splitlines())
    rows = {(int(r["round"]),r["mode"]):r for r in records}
    check(len(rows)==len(records)==32,"incomplete rounds")
    for rnd in ROUNDS:
        for pos,idx in enumerate((0,1,3,2)):
            m = MODES[(idx+rnd-1)%4]
            check(int(rows[rnd,m]["position"])==pos+1,"unbalanced order")
    for key,r in rows.items():
        mode = r["mode"]
        check(int(r["tokens"])==TOKENS and int(r["steps"])==STEPS,key)
        check(0<number(r["ms"]) and abs(number(r["counter_ms"])/number(r["ms"])-1)<0.01,key)
        check(tuple(number(r[k]) for k in ("train_nll","nll","correct"))==warm[mode][:3],key)
        for k,mj in counters[key].items():
            check(math.isclose(mj,number(r[k+"_mj"]),abs_tol=1e-6),key)
        check((number(r["ane_call_ms"])>0)==(mode!="fused"),key)
        check((number(r["cpu_input_ms"])>0)==(mode=="fused_share16"),key)
        for field in ("pack_wall_ms","pack_submit_ms","pack_gpu_ms"):
            check((number(r[field])>0)==mode.startswith("metal_"),key)
        check(all(number(r[k+"_mj"])>0 for k in ("gpu","cpu","dram")),key)
        r["system_mj"] = sum(counters[key].values())
    return (warm,gradients,audits,margins),rows,setup


def summarize(scope,checks,runs):
    warm,gradients,audits,margins = checks
    setup = {part:tuple(map(mean,zip(*(s[part] for _,s in runs))))
             for part in ("open","table","direct")}
    print(scope)

    def samples(mode,field):
        return [number(rows[i,mode][field]) for rows,_ in runs for i in ROUNDS]

    out,detail = {},[]
    for mode in MODES:
        duration = samples(mode,"ms")
        energy = samples(mode,"system_mj")
        if mode!="fused":
            check(sum(samples(mode,"ane_mj"))>0,"ANE counter stalled")
            for i in range(12):
                for j,v in enumerate(gradients[mode,i]):
                    detail.append(dict(mode=mode,step=i+1,layer=j//3,gradient="dW"+str(1+j%3),relative_l2=v))
        item = dict(scope=scope,mode=mode,rounds=len(duration),steps=STEPS*len(duration),
                    tokens=TOKENS*len(duration),elapsed_ms=sum(duration),
                    total_j=sum(energy)/1000,step_ms=mean(duration)/STEPS,
                    median_step_ms=median(duration)/STEPS,tokens_s=TOKENS*1000/mean(duration),
                    mj_token=mean(energy)/TOKENS)
        for k in RAILS:
            item[k+"_mj_token"]=mean(samples(mode,k+"_mj"))/TOKENS
        for k in ("cpu_input_ms","ane_call_ms","pack_wall_ms","pack_submit_ms","pack_gpu_ms"):
            item[k+"_step"]=mean(samples(mode,k))/STEPS
        has_cpu = all("process_cpu_ms" in rows[i,mode] for rows,_ in runs for i in ROUNDS)
        item["process_cpu_ms_step"] = mean(samples(mode,"process_cpu_ms"))/STEPS if has_cpu else ""
        # Incremental to the shared ANE baseline, excluding common MLX/ANE startup.
        extra = (0,0,0)
        if mode.startswith("metal_"):
            extra = tuple(a+b for a,b in zip(setup["open"],setup[mode.split("_")[1]]))
        item.update(extra_bytes=extra[0],extra_setup_ms=extra[1],extra_setup_mj=extra[2],
                    peak_mlx_bytes=max(samples(mode,"peak_mlx_bytes")),
                    max_grad_l2=max((r["relative_l2"] for r in detail if r["mode"]==mode),default=0),
                    nll=warm[mode][1],correct=warm[mode][2],choice_correct=6,matching_continuations=4)
        item["choice_max_margin_delta"]=max(abs(margins[mode][i]-margins["fused"][i]) for i in range(8))
        for k,offset in (("input",0),("qkv",3)):
            group = [audits[m,i] for m,i in audits if m==mode]
            item[k+"_changed_elements"] = int(sum(v[offset] for v in group)) if group else ""
            item[k+"_max_l2"] = max((v[offset+1] for v in group),default="")
            item[k+"_max_abs"] = max((v[offset+2] for v in group),default="")
        print(mode,*[round(item[k],6) for k in ("step_ms","tokens_s","mj_token","cpu_input_ms_step",
              "pack_wall_ms_step","max_grad_l2")])
        out[mode]=item
    pairs=[]
    for a,b in (("fused","fused_share16"),("fused","metal_table"),("fused","metal_direct"),
                ("fused_share16","metal_table"),("fused_share16","metal_direct"),("metal_table","metal_direct")):
        p = dict(scope=scope,control=a,candidate=b,rounds=len(duration),
                 speedup=out[a]["step_ms"]/out[b]["step_ms"])
        for metric,field in (("time","ms"),("energy","system_mj")):
            x,y=samples(a,field),samples(b,field)
            p[metric+"_saved_pct"]=100*(1-mean(y)/mean(x))
            p[metric+"_wins"]=sum(i>j for i,j in zip(x,y))
            p[metric+"_median_pct"]=median(100*(1-j/i) for i,j in zip(x,y))
            p[metric+"_min_pct"]=min(100*(1-j/i) for i,j in zip(x,y))
            p[metric+"_max_pct"]=max(100*(1-j/i) for i,j in zip(x,y))
            # The only comparison with both startup costs on the same basis.
            if a=="fused_share16":
                cost=out[b]["extra_setup_"+("ms" if metric=="time" else "mj")]
                saving=(mean(x)-mean(y))/STEPS
                p[metric+"_break_even_steps"]=12*math.ceil(cost/(12*saving)) if saving>0 else ""
                p[metric+"_saved_pct_960_steps_incl_setup"]=100*(1-(mean(y)*8+cost)/(mean(x)*8))
            else:
                p[metric+"_break_even_steps"]=p[metric+"_saved_pct_960_steps_incl_setup"]=""
        print(a,b,*[round(p[k],3) for k in ("time_saved_pct","time_wins","energy_saved_pct","energy_wins")])
        pairs.append(p)
    return list(out.values()),pairs,detail


def main(base,repeat=None):
    checks,rows,setup = load_run(base)
    runs = [(rows,setup)]
    scopes = [("first",runs[:])]
    if repeat:
        other,rows,setup = load_run(repeat)
        check(other==checks,"repeated gradients, weights or validation changed")
        runs.append((rows,setup))
        scopes.extend([("repeat",runs[1:]),("both",runs)])
    out,pairs=[],[]
    for scope,group in scopes:
        modes,comparisons,detail=summarize(scope,checks,group)
        out.extend(modes)
        pairs.extend(comparisons)
    for suffix,data in (("summary",out),("pairs",pairs),("gradients",detail)):
        write(base.parent/(base.name+"-"+suffix+".csv"),data)


if __name__=="__main__":
    if len(sys.argv)>1:
        main(*map(Path,sys.argv[1:]))
    else:
        main(ROOT/"ffn-input-2026-12-16",ROOT/"ffn-input-2026-12-16-repeat")
