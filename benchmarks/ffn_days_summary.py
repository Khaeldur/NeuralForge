"""Audit the local paired and fresh-process comparisons. Rebuild parameter tables."""
import csv
from collections import Counter
import math
import json
from pathlib import Path
from statistics import mean, median
from ffn_stories_summary import check, verify, DAYS, PARTS, TENSORS

ROOT = Path(__file__).resolve().parent
DATE = "2026-12-16"
ALL = ("github", *DAYS)
N = 768*256


def table(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def records(name, prefix):
    text = (ROOT / (name + ".txt")).read_text()
    return [dict(word.split("=", 1) for word in line.split() if "=" in word)
            for line in text.splitlines() if line.startswith(prefix)]


def name(mode, i):
    return f"ffn-{mode}-{i}-{DATE}"


def write(stem, header, rows):
    with (ROOT / f"ffn-{stem}-{DATE}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for row in rows:
            writer.writerow([round(x, 10) if isinstance(x, float) else x for x in row])


def synthetic():
    def key(r):
        return r["seed"], r["set"], r["case"]
    ref = {}
    for mode, file in zip(DAYS, ["ffn-dh-shared16-2026-12-15", "ffn-dy-band-dyband16-2026-12-16"]):
        ref[mode] = {key(r): r for r in table(file)}
        check(len(ref[mode]) == 192, file)
    pairs = []
    for i in (1, 2):
        src = name("days-ffn", i)
        log = (ROOT / (src+".txt")).read_text()
        rows = table(src)
        check(len(rows) == 2304 and "bitwise_equal=1152 comparisons=1152" in log and
              "bitwise_equal_peaks_and_scales=1872" in log and "compiles=8 " in log, src)
        seen = Counter()
        for j in range(0, len(rows), 2):
            pair = sorted(rows[j:j+2], key=lambda r: DAYS.index(r["mode"]))
            a, b = pair
            check(key(a) == key(b) and a["round"] == b["round"] and a["passes"] == b["passes"]
                  and a["dy_splits"] == b["dy_splits"], (src, j))
            seen[key(a), a["position"]] += 1
            for old, r in zip([1, 0], pair):
                mode = DAYS[1-old]
                check(all(r[k] == v for k, v in ref[mode][key(r)].items()) and
                      r["result"] == "PASS", (src, j, mode))
                p = int(r["passes"])
                splits = int(r["dy_splits"])
                expected = dict(calls=1+3*p, dy_peak_scans=p*(1+old), dy_converted=N*p*(1+old),
                                gate_copy_bytes=old*2**20, h_converted=old*(p+1)*2**20,
                                dw_scratch_bytes=old*12*2**20, dw_staged_bytes=old*p*18*2**20,
                                dx_staged_bytes=old*p*N*4, dy_group_scratch_bytes=old*N*4,
                                dy_group_bytes=old*N*4*splits, dy_fused_splits=(1-old)*splits,
                                dy_initial_copy_bytes=old*N*4, dy_remainder_copy_bytes=old*(p-1)*N*4)
                check(all(int(r[k]) == v for k, v in expected.items()), (src, j, "layout"))
                check(abs(sum(float(r[k]) for k in ("forward_ms", "prep_ms", "grad_ane_ms",
                          "io_other_ms", "accumulate_ms"))-float(r["total_ms"])) < 4e-6, "FFN budget")
            pairs.append(pair)
        check(len(seen) == 384 and set(seen.values()) == {3}, "balanced order")
    return pairs


def check_single(mode, run, archive, offsets):
    src = name(mode, run)
    rows = table(src)
    gh = mode == "github"
    windows = records(src, "window=")
    check([int(r["offset"]) for r in windows] == offsets*(4 if gh else 1), "data windows")
    check(len(rows) == 12, src)
    for step, r in enumerate(rows, 1):
        check(r["mode"] == mode and int(r["step"]) == step and int(r["tokens"]) == 256*step and
              int(r["eval_tokens"]) == 1024 and int(r["compiles"]) == (24 if gh else 4*(step == 1)), src)
        check(0 < float(r["adam_ms"]) < float(r["step_ms"]) and
              abs(math.exp(float(r["nll"]))-float(r["ppl"])) < 1e-8, src)
        if not gh:
            check(all(r[k] == archive[step][k] for k in ("nll", "train_nll", "ppl", "correct")), src)
    resumes = records(src, "resume ")
    check([int(r["step"]) for r in resumes] == ([0, 3, 6, 9] if gh else [0]), src)
    for r in resumes:
        t = int(r["step"])
        prev = rows[t-1] if t else archive[0]
        check((r["nll"], r["correct"]) == (prev["nll"], prev["correct"]), "resume state")
    if gh:
        check(len(records(src, "batch ")) == 4 and len(records(src, "program_ms=")) == 1, src)
    answers = records(src, "choice ")
    gen = records(src, "generation ")
    check(len(answers) == 8 and len(gen) == 4 and all(r["mode"] == mode for r in answers+gen), src)
    check(all(int(r["correct"]) == (float(r["logp_yes"]) > float(r["logp_no"])) for r in answers), src)
    scores = tuple(int(r["correct"]) for r in answers)
    tokens = tuple(r["tokens"] for r in gen)
    times = {k: sum(float(r[k]) for r in rows) for k in
             ("compile_ms", "step_ms", "release_ms", "eval_ms", "adam_ms", "compiles")}
    times["total"] = sum(times[k] for k in ("compile_ms", "step_ms", "release_ms"))
    times["with_eval"] = times["total"] + times["eval_ms"] + float(resumes[0]["eval_ms"])
    return rows, scores, tokens, times


def analyze():
    synth = synthetic()
    earlier = table("ffn-stories-"+DATE)
    archive = {int(r["step"]): r for r in earlier if r["mode"] == DAYS[1]}
    series = [verify(ROOT / (name("days-train", i)+".csv")) for i in range(1, 5)]
    check(all(s[3] == series[0][3] for s in series), "trajectory")
    steps = [p for item in series for p in item[0]]
    blocks = [p for item in series for p in item[1]]
    for pair in steps:
        for r in pair:
            check(all(r[k] == archive[int(r["step"])][k] for k in
                      ("train_nll", "nll", "ppl", "correct", "splits", "passes")), "archived quality")
    single = {m: [check_single(m, i, archive, series[0][3][0]) for i in range(1, 4)] for m in ALL}
    for mode, tests in single.items():
        check(all((item[1], item[2]) == (tests[0][1], tests[0][2]) and
                  all(r[k] == q[k] for r, q in zip(item[0], tests[0][0])
                      for k in ("nll", "train_nll", "correct")) for item in tests), mode)
    check(single[DAYS[0]][0][1:3] == single[DAYS[1]][0][1:3], "dynamic answers")
    matched, warm, diagnosis = [], [], []
    for i in range(1, 4):
        src = name("github", i)
        e, w, d = (records(src, tag) for tag in ("matched ", "warm ", "diagnosis "))
        check(len(e) == 192 and len(w) == 72 and len(d) == (0 if i == 1 else 12), src)
        check({(int(r["layer"]), r["mode"], r["tensor"]) for r in e} ==
              {(l, mode, k) for l in range(12) for mode in ("github", DAYS[1]) for k in TENSORS}, src)
        matched.extend(e)
        warm.extend(w)
        diagnosis.extend(d)

    check(all(float(x["scaled_l2"]) < .005 and int(x["zero_fp32"]) == 0
              and int(x["zero"]) > int(x["zero_scaled"]) for x in diagnosis), "scale control")
    check(all(0 < float(x["github_ms"]) and 0 < float(x["dyband16_ms"]) for x in warm), "warm")
    states = [records(name("github", i), "state ") for i in range(1,4)]
    check([r["step"] for r in states[0]] == ["3", "6", "9"] and states[0] == states[1] == states[2],
          "serialized FFN weights and optimizer moments")
    output = []
    def add(group, field, unit, values):
        a,b,c = values
        # Relative change vs each baseline. Negative numbers mean a reduction.
        def pct(start):
            return 100*(c/start-1) if start and isinstance(start, (int,float)) and isinstance(c, (int,float)) else ""
        output.append([group, field, unit, a,b,c,pct(a),pct(b)])

    def paired(group, label, pairs, col):
        add(group, label, "ms", [None]+[mean(float(p[j][col]) for p in pairs) for j in (0,1)])

    rows = table("ffn-accumulation-"+DATE)
    check(len(rows)==9, "accumulation series")
    accumulated = []
    for mode in ALL:
        group = [r for r in rows if r["mode"] == mode]
        check(sorted(r["position"] for r in group) == ["1","2","3"] and
              [r["run"] for r in group] == ["1","2","3"], "accumulation order")
        check(len({(r["weights_sha256"],r["train_nll"],r["nll"]) for r in group}) == 1, mode)
        for r in group:
            check((r["windows"], r["tokens"], r["updates"]) == ("10","2560","1") and
                  r["initial_nll"] == archive[0]["nll"] and int(r["compiles"]) == (24 if mode=="github" else 4)
                  and abs(math.exp(float(r["nll"]))-float(r["ppl"])) < 1e-8, mode)
            check(abs(sum(float(r[k]) for k in ("compile_ms","step_ms","release_ms"))-
                      float(r["total_ms"])) < 3e-6 and 0 < float(r["adam_ms"]) < float(r["step_ms"]), mode)
        entries = [dict(total=float(r["total_ms"]), **{k:float(r[k]) for k in
                   ("compiles","compile_ms","step_ms","release_ms","nll","ppl","correct")}) for r in group]
        accumulated.append(entries)
    check(len({r["weights_sha256"] for r in rows if r["mode"] in DAYS})==1, "dynamic accumulated weights")
    for col, label, unit in (("compiles","FFN kompiliavimai","vnt."), ("compile_ms","Paruošimas","ms"),
                             ("step_ms","Mokymas","ms"), ("release_ms","Atlaisvinimas","ms"),
                             ("total","Bendra trukmė","ms"), ("nll","NLL",""), ("ppl","PPL",""),
                             ("correct","Teisinga prognozė","iš 1024")):
        add("10 langų · 1 atnaujinimas", label, unit, [median(r[col] for r in g) for g in accumulated])
    for label, unit, value in [("Sluoksniai", "vnt.", 12), ("D", "vnt.", 768),
            ("H", "vnt.", 2048), ("Sekos ilgis", "žetonai", 256), ("Žodynas", "žetonai", 32000),
            ("Atnaujinami FFN parametrai", "vnt.", 56623104), ("Žingsniai", "vnt.", 12),
            ("Mokymo žetonai", "vnt.", 3072), ("Kontroliniai žetonai", "vnt.", 1024),
            ("Adam mokymosi sparta", "", .00001)]:
        add("Sąlygos", label, unit, [value]*3)
    add("FFN", "Svoriai", "", ["Statiniai", "Dinaminiai", "Dinaminiai"])
    add("FFN", "dW1, dW2, dW3", "", ["CPU Accelerate", "ANE", "ANE"])
    add("FFN", "dy mastelis", "", ["Nėra", "Iki 4 grupių", "Iki 4 grupių"])
    add("FFN", "Paslėptos aktyvacijos", "", ["FP16 kopija", "Per FP32", "Bendras FP16"])
    add("FFN", "ANE kvietimai per 12 žingsnių", "vnt.", [2*12*12]+[
        sum(int(pair[j]["ane_calls"]) for pair in series[0][0]) for j in (0,1)])
    def metric(k):
        return [median(test[3][k] for test in single[m]) for m in ALL]
    for k,label in [("compiles","Kompiliavimai"), ("compile_ms","Programų paruošimas"),
                    ("step_ms","12 žingsnių be kompiliavimo"), ("adam_ms","Iš jų Adam"),
                    ("release_ms","Atlaisvinimas"), ("total","12 žingsnių su programų paruošimu ir atlaisvinimu"),
                    ("with_eval","Papildomai įtraukus 13 kokybės patikrų")]:
        add("Atskiri procesai · mediana", label, "vnt." if k=="compiles" else "ms", metric(k))
    add("Atskiri procesai · mediana", "Sparta su paruošimu", "žet./s", [3072000/v for v in metric("total")])
    for m in ALL:
        print(m, "setup/steps/release/total/with validation")
        for r in single[m]:
            print(*[round(r[3][k], 3) for k in ("compile_ms","step_ms","release_ms","total","with_eval")])
    for k in TENSORS:
        a,c = [100*max(float(r["l2"]) for r in matched if r["tensor"]==k and r["mode"]==m)
               for m in ("github", DAYS[1])]
        b = 100*max(float(r["l2"]) for s in series for r in s[2] if r["tensor"]==k)
        check(abs(b-c)<1e-7, k)
        add("Didžiausia L2 prieš FP32", k, "%", [a,b,c])
    add("Blokas · paruoštos programos", "Be kompiliavimo", "ms",
        [mean(float(r["github_ms"]) for r in warm), None, mean(float(r["dyband16_ms"]) for r in warm)])
    def zero_rate(k):
        return 100*sum(int(r[k]) for r in diagnosis)/sum(int(r["elements"]) for r in diagnosis)
    add("Diagnostika", "Nulinių dx reikšmių dalis", "%", [zero_rate("zero"),None,zero_rate("zero_now")])
    add("Diagnostika", "Atskira kontrolė · GitHub su masteliu", "%",
        [zero_rate("zero_scaled"),None,None])
    print("diagnostic",[(k, sum(int(r[k]) for r in diagnosis)) for k in
                          ("elements","zero","zero_fp32","zero_now","zero_scaled")],
          max(float(r["scaled_l2"]) for r in diagnosis))
    for k in ("nll","ppl","correct"):
        add("Kokybė", "Teisinga prognozė" if k=="correct" else k.upper(), "iš 1024" if k=="correct" else "", [float(single[m][0][0][-1][k]) for m in ALL])
    add("Kokybė", "Pradinė NLL", "", [float(archive[0]["nll"])]*3)
    add("Kokybė", "Pasirinkimai", "iš 8", [sum(single[m][0][1]) for m in ALL])
    add("Kokybė", "Tęsiniai sutampa su gruodžio 16 d.", "iš 4",
        [sum(a==b for a,b in zip(single[m][0][2],single[DAYS[1]][0][2])) for m in ALL])
    print("choices", [single[m][0][1] for m in ALL])
    print("generation matches", [a==b for a,b in zip(single["github"][0][2],single[DAYS[1]][0][2])])
    for group in (0,1,2,4):
        subset = [p for p in synth if not group or int(p[0]["passes"])==group]
        paired("Sintetinis FFN", f"{group} gr." if group else "Visos grupės", subset, "total_ms")
    for k in ("forward_ms","grad_setup_ms","grad_ane_ms","accumulate_ms"):
        paired("Sintetinis FFN", k, synth, k)
    for k in ("dw_scratch_bytes","dy_group_scratch_bytes","gate_copy_bytes"):
        add("Sintetinis FFN", k, "B", [None]+[int(r[k]) for r in synth[0]])
    paired("Porinis FFN · realus", "Visas blokas", blocks, "total_ms")
    titles = ["Pirmas įkėlimas","Pirma tiesioginė eiga","Pakartotinis įkėlimas","Pakartotinė eiga",
              "FFN atgalinė eiga","Adam","Kita","Visas žingsnis"]
    for k,label in zip(PARTS+("step_ms",), titles):
        paired("Porinis mokymas · vidurkis žingsniui", label, steps, k)
    paired("Porinis mokymas", "12 žingsnių vidurkis", [s[0][-1] for s in series], "train_ms")
    profiles = []
    for step in range(1,13):
        for j,mode in enumerate(DAYS):
            part = [s[0][step-1][j] for s in series]
            ms = [mean(float(r[k]) for r in part) for k in PARTS+("step_ms",)]
            profiles.append([step,mode,part[0]["passes"],part[0]["ane_calls"],*ms,
                             100*ms[2]/ms[-1],100*ms[3]/ms[-1],100*(ms[2]+ms[3])/ms[-1],
                             part[0]["nll"],part[0]["ppl"]])
    costs = (("reload_ms",), ("replay_ms",), ("reload_ms","replay_ms"))
    for components, k in zip(costs, ("Pakartotinis įkėlimas", "Perskaičiavimas", "Abu veiksmai")):
        add("Žingsnio dalis", k, "%", [None]+[
            100*sum(sum(float(p[j][f]) for f in components) for p in steps) / sum(float(p[j]["step_ms"]) for p in steps)
            for j in (0,1)])
    for j in (0,1):
        times = [sum(float(p[j][k]) for p in steps) for k in ("reload_ms","replay_ms","step_ms")]
        print(DAYS[j], "reload% replay% both%",*[round(100*t/times[2],4) for t in
                                                  (times[0],times[1],times[0]+times[1])])
    print("faster steps",sum(float(a["step_ms"])>float(b["step_ms"]) for a,b in steps))
    write("parameters", ["grupe","parametras","vienetas",*ALL,"pokytis_nuo_github_pct",
                         "pokytis_nuo_shared16_pct"], output)
    write("steps", ["step","mode","passes","ane_calls",*PARTS,"step_ms","reload_pct","replay_pct",
                    "reload_replay_pct","nll","ppl"],profiles)
    write("processes", ["mode","run","compile_ms","step_ms","release_ms","total_ms","with_eval_ms"],
          [[m,i,*[item[3][k] for k in ("compile_ms","step_ms","release_ms","total","with_eval")]]
           for m in ALL for i,item in enumerate(single[m],1)])
    report = dict(matrix=output, profiles=profiles, accumulated=accumulated,
                  runs=[[trial[3] for trial in single[m]] for m in ALL])
    template = (ROOT / "ffn_days_template.html").read_text()
    content = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (ROOT / f"ffn-comparison-{DATE}.html").write_text(template.replace("/*DATA*/", content))
    return output, profiles, single


if __name__ == "__main__":
    analyze()

