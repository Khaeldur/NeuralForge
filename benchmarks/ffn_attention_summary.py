"""Verify the offline results of the attention and MLX scheduling experiments."""
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
LIMIT = 0.005
ROUNDS = range(1,7)
MODES = ("dyband16","mixed","mlx_gpu")


def need(condition, details):
    if not condition:
        raise ValueError(details)


def path(tag, ext):
    return ROOT / f"ffn-{tag}-2026-12-16.{ext}"


def save(tag, data):
    with path(tag,"csv").open("w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(data[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def fields(line):
    return dict(word.split("=",1) for word in line.split() if "=" in word)


def check_layers(kind):
    tag = "attention-check-"+kind
    log = path(tag,"txt").read_text().splitlines()
    values = {}
    identical = []
    windows = []
    for line in log:
        f = fields(line)
        if line.startswith("diagnostic window="):
            window = int(f["window"])
            windows.append(window)
            need(int(f["first_ane"]) == (0 if kind=="12" else 1),line)
        elif line.startswith(("tensor ","chain ")):
            key = line.split()[0], int(f["layer"]), f["name"]
            entry = values.setdefault(key,{})
            rel, peak = float(f["l2"]), float(f["abs"])
            need(window not in entry and math.isfinite(rel+peak) and min(rel,peak)>=0,line)
            entry[window] = rel,peak
        elif line.startswith("compact_equal "):
            identical.append((window,int(f["layer"])))
    need(windows==list(range(12)),tag)
    required = [(part,l,k) for l in range(12) for part,keys in [
        ("tensor","mid prob dx_ffn dh1 dh3 dw1 dw2 dw3 dx_proj dx_att dq dk dv da"),
        ("chain","dw1 dw2 dw3")] for k in keys.split()]
    need(set(required)==set(values),tag)
    need(identical==([(w,l) for w in range(12) for l in range(11,0,-1)] if kind=="compact" else []),tag)
    out = []
    for part,l,k in required:
        entries = values[part,l,k]
        need(len(entries)==12,(part,l,k))
        worst = max(entries,key=lambda w:entries[w][0])
        out.append(dict(scope=part,layer=l,tensor=k,windows=12,max_l2=entries[worst][0],worst_window=worst,
                        max_abs=max(x[1] for x in entries.values()),over_limit=sum(x[0]>LIMIT for x in entries.values())))
    local = [r for r in out if r["scope"]=="tensor"]
    total = sum(r["over_limit"] for r in local)
    all_failed = sum(r["over_limit"] for r in out)
    need(log[-1] in (f"check_complete {total}",f"checks_failed_including_chain {all_failed}"),tag)
    if kind=="12":
        need(total>0 and all(r["layer"]==0 for r in local if r["over_limit"]),tag)
    else:
        need(all(not r["over_limit"] for r in out),tag)
    save(tag,out)
    for name,group in (("local",local),("FFN",[r for r in local if r["tensor"] in ("dx_ffn","dh1","dh3","dw1","dw2","dw3")]),
                       ("chain",[r for r in out if r["scope"]=="chain"])):
        print(kind,name,"failures",sum(r["over_limit"] for r in group),"max",max(r["max_l2"] for r in group))
    return values


def answers(log, modes):
    by_mode = {}
    for line in log:
        if line.startswith("answers "):
            mode = line.split()[1]
            by_mode[mode] = {}
        if line.startswith(("choice ","generation ")):
            f = fields(line)
            key = line.split()[0], int(f["id"])
            need(key not in by_mode[mode],key)
            by_mode[mode][key] = f["tokens"] if key[0]=="generation" else int(f["correct"])
    need(set(by_mode)==set(modes),"missing model")
    baseline = by_mode[modes[0]]
    need(all(baseline==out and len(out)==12 for out in by_mode.values()),"changed answers")
    need([baseline["choice",i] for i in range(8)]==[1]*6+[0]*2,"cloze")
    return [baseline["generation",i] for i in range(4)]


def compare(tag):
    prefix = tag=="prefix"
    modes = ("sync","async","async_ane") if prefix else MODES
    log = path(tag,"txt").read_text().splitlines()
    need(log[-1]==("prefix_calls 85 PASS" if prefix else "PASS"),tag)
    generated = answers(log,modes)
    if prefix:
        qkv = [float(fields(s)["l2"]) for s in log if s.startswith("prefix window=")]
        grads = [float(x) for line in log if line.startswith("gradients ") for x in line.split()[2:]]
        need(len(qkv)==36 and len(grads)==432 and all(0<=v<=LIMIT for v in qkv+grads),tag)
        print("prefix max L2",max(qkv),max(grads))
    with path(tag,"csv").open() as f:
        rows = list(csv.DictReader(f))
    need(len(rows)==(18 if prefix else 216),tag)
    results, elapsed, scores = [],{},{}
    for mode in modes:
        times, fwd, bwd, dispatch, positions = [],[],[],[],[]
        for rnd in ROUNDS:
            batch = [r for r in rows if r["mode"]==mode and int(r["round"])==rnd]
            need(len(batch)==(1 if prefix else 12),mode)
            positions.append(int(batch[0]["position"]))
            if not prefix:
                for i,r in enumerate(batch,1):
                    need(int(r["step"])==i and int(r["tokens"])==256*i and
                         int(r["attention_ane_calls"])==(22 if mode=="mixed" else 0),r)
                    if mode!="mlx_gpu":
                        fwd.append(float(r["attention_fwd_ms"]))
                        bwd.append(float(r["attention_bwd_ms"]))
                        dispatch.append(float(r["ane_fwd_ms"])+float(r["ane_bwd_ms"]))
                        need(0<=dispatch[-1]<=fwd[-1]+bwd[-1]<=float(r["step_ms"]),r)
            else:
                need(int(batch[0]["prefix_calls"])==(12 if mode=="async_ane" else 0),mode)
            times.append(sum(float(r["ms" if prefix else "step_ms"]) for r in batch))
            last = batch[-1]
            score = float(last["nll" if prefix else "valid_nll"]),int(last["correct"])
            need(score==scores.setdefault(mode,score) and score[1]==799 and math.isfinite(score[0]),score)
            need(all(math.isfinite(float(r["train_nll"])) for r in batch),mode)
        need(sorted(positions)==[1,1,2,2,3,3] and all(0<t<math.inf for t in times),mode)
        elapsed[mode]=times
        avg = mean(times)
        row = dict(experiment=tag,mode=mode,rounds=len(times),step_ms=avg/12,tokens_s=3072000/avg,
                   train_ms=avg,min_ms=min(times),max_ms=max(times),valid_nll=score[0],correct=score[1],
                   forward_ms=mean(fwd) if fwd else "",backward_ms=mean(bwd) if bwd else "",
                   ane_eval_ms=mean(dispatch) if dispatch else "",cloze_correct=6,same_generations=4)
        results.append(row)
        print(tag,mode,"step, tokens/s, nll",round(avg/12,4),round(3072000/avg),score[0],
              "att_ms",round(mean(fwd)+mean(bwd),4) if fwd else "-")
    for a,b in [(modes[0],modes[1]),(modes[0],modes[2]),(modes[1],modes[2])]:
        x,y = elapsed[a],elapsed[b]
        print(a,b,"saved, ratio, wins",round(100*(1-mean(y)/mean(x)),3),round(mean(x)/mean(y),4),
              sum(i>j for i,j in zip(x,y)))
    return results,generated


if __name__=="__main__":
    check_layers("12")
    detailed = check_layers("11")
    compact = check_layers("compact")
    need(detailed==compact,"Different layer diagnostics")
    data,reference = compare("attention-train")
    for tag in ("attention-compact","prefix"):
        more,generated = compare(tag)
        need(reference==generated,"Changed completions across experiments")
        data.extend(more)
    save("attention-summary",data)
