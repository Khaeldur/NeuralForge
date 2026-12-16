"""Verify the M3 Ultra raw results and regenerate the energy and speed tables."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parent
MODES = ("sync","async","copy32","copy16","share16","fused","fused_share16","deferred")
USES_ANE = {"copy32","copy16","share16","fused_share16"}
RAILS = {"cpu":("DIE_0_CPU Energy","DIE_1_CPU Energy"),"gpu":("GPU Energy",),
         "ane":("ANE0_0","ANE0_1"),"dram":("DRAM0_0","DRAM0_1")}
ROUNDS = range(1,9)


def check(test, note):
    if not test:
        raise ValueError(f"Verification failed: {note}")


def number(x):
    v = float(x)
    check(math.isfinite(v) and v>=0,x)
    return v


def parse_log(lines):
    check(lines[-1]=="ane_calls 1992 PASS","incomplete run or request count")
    check("same_address 12" in lines and "verified_elements 7077888" in lines,"surface integrity")
    answers = {m:{} for m in MODES}
    gradients, warm, counters, idle = {},{},{},[]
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
        elif words[0] in ("choice","generation"):
            f = dict(word.split("=",1) for word in words[1:])
            a = answers[f["mode"]]
            key = words[0],int(f["id"])
            check(key not in a,key)
            a[key] = f["tokens"] if key[0]=="generation" else int(f["correct"])
        elif words[0]=="warm":
            warm[words[1]]=tuple(number(v) for v in words[2:])
        elif words[0]=="counters" and words[1].isdigit():
            key = int(words[1]),words[2]
            raw = json.loads(line.split(maxsplit=3)[3])
            check(key not in counters and len(raw)==7,key)
            scale = {"nJ":1e-6,"uJ":1e-3,"mJ":1.,"J":1000.}
            values = {name:number(value)*scale[unit] for name,unit,value in raw}
            counters[key]={rail:sum(values[k] for k in keys) for rail,keys in RAILS.items()}
        elif words[0]=="idle":
            idle.append(number(words[-1]))
    check(len(counters)==64 and len(idle)==3,"missing power samples")
    print("Idle rail sums (W)",[round(x,3) for x in idle])
    check(len(gradients)==36,"missing gradients")
    detailed = []
    for mode in ("share16","fused","fused_share16"):
        for i in range(12):
            values=gradients[mode,i]
            for j,v in enumerate(values):
                detailed.append(dict(mode=mode,step=i+1,layer=j//3,gradient="dW"+str(1+j%3),relative_l2=v))
        print(mode,"max gradient L2 (%)",max(r["relative_l2"] for r in detailed if r["mode"]==mode)*100)
    for mode in MODES:
        a = answers[mode]
        check(a==answers["async"] and len(a)==12,(mode,"answers"))
        check([a["choice",i] for i in range(8)]==[1]*6+[0]*2,"unexpected cloze")
        check(all(0<len(a["generation",i].split("-"))<=16 for i in range(4)),mode)
        check(warm[mode][2]==799 and abs(warm[mode][1]-warm["async"][1])<1e-5,mode)
    for group in (("sync","async"),("copy32","copy16","share16"),("fused","deferred")):
        check(len({warm[m] for m in group})==1,group)
    return warm,counters,detailed


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(base):
    records=list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    warm,counters,gradients=parse_log(base.with_suffix(".txt").read_text().splitlines())
    rows={(int(r["round"]),r["mode"]):r for r in records}
    check(len(rows)==len(records)==64,"incomplete rounds")
    for group in [[rows[i,m] for m in MODES] for i in ROUNDS]+[[rows[i,m] for i in ROUNDS] for m in MODES]:
        check(sorted(int(r["position"]) for r in group)==list(ROUNDS),"unbalanced order")
    for key,r in rows.items():
        mode=r["mode"]
        check(int(r["tokens"])==15360 and int(r["steps"])==60,key)
        check(0<number(r["ms"]) and abs(number(r["counter_ms"])/number(r["ms"])-1)<0.01,key)
        check(tuple(number(r[k]) for k in ("train_nll","nll","correct"))==warm[mode],key)
        for k,mj in counters[key].items():
            check(math.isclose(mj,number(r[k+"_mj"]),abs_tol=1e-6),key)
        check((number(r["ane_call_ms"])>0)==(mode in USES_ANE),key)
        check(number(r["gpu_mj"])>0 and number(r["cpu_mj"])>0 and number(r["dram_mj"])>0,key)
        r["system_mj"]=sum(counters[key].values())
    def samples(mode,field):
        return [float(rows[i,mode][field]) for i in ROUNDS]
    out=[]
    for mode in MODES:
        duration=samples(mode,"ms")
        energy=samples(mode,"system_mj")
        if mode in USES_ANE:
            check(sum(samples(mode,"ane_mj"))>0,"ANE energy counter stalled")
        item=dict(mode=mode,rounds=len(duration),tokens=15360*8,step_ms=mean(duration)/60,
                  median_step_ms=median(duration)/60,min_step_ms=min(duration)/60,max_step_ms=max(duration)/60,
                  tokens_s=15360000/mean(duration),mj_token=mean(energy)/15360,
                  rail_watts=sum(energy)/sum(samples(mode,"counter_ms")))
        for k in RAILS:
            item[k+"_mj_token"]=mean(samples(mode,k+"_mj"))/15360
        for k in ("cpu_input_ms","ane_call_ms","host_transfer_ms"):
            item[k+"_step"]=mean(samples(mode,k))/60
        item.update(peak_mlx_bytes=max(samples(mode,"peak_mlx_bytes")),nll=warm[mode][1],
                    correct=warm[mode][2],choice_correct=6,matching_continuations=4)
        print(mode,*[round(item[k],4) for k in ("step_ms","tokens_s","mj_token","rail_watts",
              "ane_mj_token","host_transfer_ms_step")])
        out.append(item)
    pairs=[]
    for a,b in (("sync","async"),("copy32","copy16"),("copy16","share16"),("copy32","share16"),
                ("async","share16"),("async","fused"),("fused","fused_share16"),("async","fused_share16"),
                ("fused","deferred"),("async","deferred"),("sync","fused"),("sync","fused_share16"),
                ("sync","deferred")):
        p = dict(control=a,candidate=b)
        for metric,field in (("time","ms"),("energy","system_mj")):
            x,y=samples(a,field),samples(b,field)
            p[metric+"_saved_pct"]=100*(1-mean(y)/mean(x))
            p[metric+"_wins"]=sum(i>j for i,j in zip(x,y))
            p[metric+"_min_pct"]=min(100*(1-j/i) for i,j in zip(x,y))
            p[metric+"_max_pct"]=max(100*(1-j/i) for i,j in zip(x,y))
        print(a,b,*[round(p[k],3) for k in ("time_saved_pct","time_wins","energy_saved_pct","energy_wins")])
        pairs.append(p)
    for suffix,data in (("summary",out),("pairs",pairs),("gradients",gradients)):
        write(base.parent/(base.name+"-"+suffix+".csv"),data)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"ffn-apple-2026-12-16")

