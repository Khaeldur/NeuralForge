"""Verify fixed and dynamic QKV runs and tabulate paired time, energy and accuracy."""
import csv
import math
from pathlib import Path
from statistics import mean, median
import sys
from ffn_apple_summary import ROOT, RAILS, check, number, write
from ffn_input_summary import MODES, parse_log

NAMES = MODES+("fixed_table","fixed_direct")
PAIRS = (("metal_table","fixed_table"),("metal_direct","fixed_direct"),
         ("fused","fixed_table"),("fused","fixed_direct"),("fixed_table","fixed_direct"),
         ("fused_share16","fixed_table"),("fused_share16","fixed_direct"))


def read_run(base,reverse):
    lines = base.with_suffix(".txt").read_text().splitlines()
    warm,counters,grads,audits,setup,margins = parse_log(lines,fixed=True)
    order = ["fixed","dynamic"] if reverse else ["dynamic","fixed"]
    check(list(setup)[:2]==order, "ANE startup order")
    for k,n in (("wide",12*768*2560*2),("compact",12*768*256*2),("fixed",3*768*768*2+128),
                ("table",32000*768*2),("direct",(32000+1)*768*4),("base",12*256*2)):
        check(setup[k][0]==n,k)
    records = list(csv.DictReader(base.with_suffix(".csv").read_text().splitlines()))
    rows = {(int(r["round"]),r["mode"]):r for r in records}
    check(len(rows)==len(records)==36,"missing blocks")
    pattern = (0,1,5,2,4,3)
    for rnd in range(6):
        for pos,idx in enumerate(pattern[::-1] if reverse else pattern):
            mode = NAMES[(idx+rnd)%6]
            key = rnd+1,mode
            r = rows[key]
            check(int(r["position"])==pos+1 and int(r["steps"])==120 and int(r["tokens"])==30720,key)
            check(abs(number(r["counter_ms"])/number(r["ms"])-1)<0.01,key)
            check(tuple(number(r[k]) for k in ("train_nll","nll","correct"))==warm[mode][:3],key)
            for rail,mj in counters[key].items():
                check(math.isclose(mj,number(r[rail+"_mj"]),abs_tol=1e-6),key)
                check(mj>0 or (rail=="ane" and mode=="fused"),key)
            check((number(r["ane_call_ms"])>0)==(mode!="fused"),key)
            check((number(r["cpu_input_ms"])>0)==(mode=="fused_share16"),key)
            for field in ("pack_wall_ms","pack_submit_ms","pack_gpu_ms"):
                check((number(r[field])>0)==(mode in NAMES[2:]),key)
            r["energy_mj"]=sum(counters[key].values())
    return (warm,grads,audits,margins),rows,setup


def compare(scope,samples,pairs):
    results = []
    for a,b in pairs:
        row = dict(scope=scope,control=a,candidate=b,rounds=len(samples(a,"ms")),
                   speedup=mean(samples(a,"ms"))/mean(samples(b,"ms")))
        for key,field in (("time","ms"),("energy","energy_mj"),("ane_call","ane_call_ms")):
            x,y = samples(a,field),samples(b,field)
            if not all(x) or not all(y):
                continue
            savings = [100*(1-j/i) for i,j in zip(x,y)]
            row.update({key+"_saved_pct":100*(1-mean(y)/mean(x)),key+"_wins":sum(k>0 for k in savings),
                        key+"_median_pct":median(savings),key+"_min_pct":min(savings),key+"_max_pct":max(savings)})
        results.append(row)
        print(scope,a,b,*[round(row[k],3) for k in ("time_saved_pct","time_wins","energy_saved_pct","energy_wins")])
    return results


def main(base,repeat,recheck=None):
    checks,rows,setup = read_run(base,False)
    other,rows2,setup2 = read_run(repeat,True)
    check(checks==other,"gradients, predictions, weights or inputs changed on repeat")
    warm,grads,_,margins = checks
    details = [dict(mode=m,step=i+1,layer=j//3,gradient="dW"+str(j%3+1),relative_l2=e)
               for (m,i),g in grads.items() for j,e in enumerate(g)]
    out,pairs=[],[]
    scopes=[("first",[rows],[setup]),("reverse",[rows2],[setup2])]
    blocks_all,setups_all=[rows,rows2],[setup,setup2]
    if recheck is not None:
        third,rows3,setup3=read_run(recheck,True)
        check(checks==third,"recheck changed gradients or scores")
        blocks_all.append(rows3)
        setups_all.append(setup3)
        scopes.extend([("recheck",[rows3],[setup3]),("first_and_recheck",[rows,rows3],[setup,setup3])])
    scopes.append(("all",blocks_all,setups_all))
    for name,blocks,setups in scopes:
        def samples(mode,field):
            return [number(block[i,mode][field]) for block in blocks for i in range(1,7)]
        for m in NAMES:
            total=sum(samples(m,"ms"))
            energy=sum(samples(m,"energy_mj"))
            steps=len(blocks)*720
            fixed=m.startswith("fixed_")
            pieces=[] if m=="fused" else ["fixed" if fixed else "dynamic"]
            if m in NAMES[2:]:
                pieces.extend(("base","compact" if fixed else "wide",m.split("_")[1]))
            def extra(j):
                return mean(sum(s[p][j] for p in pieces) for s in setups)
            item=dict(scope=name,mode=m,steps=steps,tokens=steps*256,total_s=total/1000,total_j=energy/1000,
                      step_ms=total/steps,tokens_s=steps*256000/total,mj_token=energy/(steps*256),
                      median_step_ms=median(samples(m,"ms"))/120,
                      median_ane_ms=median(samples(m,"ane_call_ms"))/120,
                      median_mj_token=median(samples(m,"energy_mj"))/30720,
                      bank_bytes=setup["compact" if fixed else "wide"][0] if m in NAMES[2:] else 0,
                      constant_bytes=setup["fixed"][0] if fixed else 0,
                      ane_setup_ms=extra(1),ane_setup_j=extra(2)/1000,
                      ms_720_with_ane_setup=total/len(blocks)+extra(1),
                      j_720_with_ane_setup=(energy/len(blocks)+extra(2))/1000)
            for k in RAILS:
                item[k+"_mj_token"]=sum(samples(m,k+"_mj"))/(256*steps)
            for k in ("cpu_input_ms","pack_wall_ms","pack_gpu_ms","ane_call_ms","process_cpu_ms"):
                item[k+"_step"]=sum(samples(m,k))/steps
            item.update(max_grad_l2=max((max(g) for (mode,i),g in grads.items() if mode==m),default=0),
                        nll=warm[m][1],correct=warm[m][2],choice_correct=6,matching_continuations=4,
                        max_margin_delta=max(abs(margins[m][i]-margins["fused"][i]) for i in range(8)),
                        ffn_sha256=warm[m][3])
            out.append(item)
        pairs.extend(compare(name,samples,PAIRS))
    for suffix,data in (("summary",out),("pairs",pairs),("gradients",details)):
        write(base.parent/(base.name+"-"+suffix+".csv"),data)


if __name__=="__main__":
    if len(sys.argv)>1:
        main(*map(Path,sys.argv[1:]))
    else:
        main(ROOT/"ffn-qkv-2026-12-16",ROOT/"ffn-qkv-2026-12-16-repeat",ROOT/"ffn-qkv-2026-12-16-recheck")
