"""Verify the paired last-layer experiment from the saved CSVs and logs."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SIZES = {"15M": (288, 768, 6, 6), "42M": (512, 1376, 8, 8), "110M": (768, 2048, 12, 12)}
MODES = ("dyband16", "last16")
GRADS = ("dx", "dh1", "dh3", "dw1", "dw2", "dw3")
ROUNDS = range(1, 5)
QUALITY = ("tokens", "train_nll", "nll", "ppl", "correct")
WORK = ("calls", "reloads", "replays", "reload_ms", "replay_ms", "adam_ms", "eval_ms")


def check(ok, context):
    if not ok:
        raise ValueError(f"Failed comparison: {context}")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fields(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def read_log(path, size, offsets):
    lines = path.read_text().splitlines()
    result = fields(lines[-1])
    check(result.get("result") == "PASS" and result["compiles"] == "4", path)
    windows = [fields(line) for line in lines if line.startswith("window=")]
    check(len(windows) == 16 and (not offsets or offsets == windows), "different windows")
    if not offsets:
        offsets.extend(windows)
    for i, w in enumerate(windows):
        check(int(w["window"]) == i and w["split"] == ("train" if i < 12 else "eval")
              and (i == 0 or int(w["offset"]) > int(windows[i-1]["offset"]) + 256), w)
    cfg, = [fields(line) for line in lines if line.startswith("dim=")]
    d, h, layers, heads = SIZES[size]
    check(tuple(int(cfg[k]) for k in ("dim", "hidden", "layers", "heads", "seq", "vocab", "ffn_params"))
          == (d, h, layers, heads, 256, 32000, 3*d*h*layers), cfg)
    check(f"real_exact={layers}" in lines, path)
    tests = [fields(line) for line in lines if line.startswith("error layer=")]
    errors = {(int(t["layer"]), t["tensor"]): float(t["l2"]) for t in tests}
    check(len(tests) == len(errors) == 8*layers and
          all(0 <= errors[i, k] <= 0.005 for i in range(layers)
              for k in (*GRADS, "residual_dx", "next")), path)
    return lines, errors, cfg, result


def stress_test(path, lines, size):
    rows = read_csv(path)
    check("cases=192 passed=192 exact=192" in lines and len(rows) == 192, path)
    cases = {r["case"] for r in rows}
    check(len(cases) == 16 and {"zero_x", "zero_dy", "both_zero", "mixed_dy", "recovery"} <= cases, path)
    check({(int(r["seed"]), r["set"], r["case"]) for r in rows} ==
          {(s, w, c) for s in range(42, 48) for w in "AB" for c in cases}, path)
    for r in rows:
        check(r["mode"] == "last16" and r["result"] == "PASS" and
              r["nonfinite"] == r["zero_errors"] == "0" and 1 <= int(r["passes"]) <= 4, r)
    worst = max(float(v) for r in rows for k, v in r.items()
                if k.endswith(("_l2", "_bg", "_spike")) and v != "-")
    check(worst <= 0.005, worst)
    if size == "110M":
        previous = read_csv(ROOT / "ffn-dy-band-dyband16-2026-12-16.csv")
        check(previous == [dict(r, mode=MODES[0]) for r in rows], "110M archived stress")
    return worst


def check_answers(lines):
    scores = {}
    totals = {}
    groups = [(i, n) for i in ROUNDS for n in (1, 10)]
    for i, line in enumerate(lines):
        if not line.startswith("evaluation round="):
            continue
        header = fields(line)
        key = (int(header["round"]), int(header["windows"]))
        check(key == groups[len(scores)], header)
        good = 0
        for j in range(12):
            kind = "choice" if j < 8 else "generation"
            a, b = lines[i+1+2*j:i+3+2*j]
            check(a.startswith(f"{kind} id={j%8} mode={MODES[0]} ") and
                  b == a.replace(MODES[0], MODES[1]), (key, a, b))
            if j < 8:
                good += int(fields(a)["correct"])
        end = fields(lines[i+25])
        check(lines[i+25].startswith("complete ") and header.items() <= end.items(), end)
        scores[key] = good
        totals[key] = [float(end[k]) for k in ("base_ms", "reuse_ms")]
    check(len(scores) == len(groups), "incomplete answers")
    return scores, totals


def check_history(n, trajectory):
    name = "stories" if n == 1 else "accumulation"
    old = read_csv(ROOT / f"ffn-{name}-2026-12-16.csv")
    seen = set()
    for r in old:
        if r["mode"] != MODES[0]:
            continue
        step = int(r["step"]) if n == 1 else 1
        check(all(float(r[k] or 0) == float(trajectory[step][k]) for k in QUALITY), (name, step))
        seen.add(step)
    check(seen == set(range(13) if n == 1 else [1]), name)


def compare(size, n, rows, scores, totals):
    layers = SIZES[size][2]
    steps = 12 if n == 1 else 1
    count = steps*n
    paired = []
    trajectory = {}
    for rnd in ROUNDS:
        batch = [[], []]
        for step in range(steps+1):
            for mode, name in enumerate(MODES):
                r = rows[rnd, n, step, name]
                check(int(r["position"]) == (mode ^ ((rnd+step) & 1)), r)
                check(r["state_equal"] == r["logits_equal"] == "1" and int(r["tokens"]) == step*n*256
                      and 0 <= int(r["correct"]) <= 1024 and abs(math.exp(float(r["nll"]))-float(r["ppl"])) < 1e-8, r)
                ref = trajectory.setdefault(step, r)
                check(all(ref[k] == r[k] for k in (*QUALITY, "passes")), (r, ref))
                samples = n if step else 0
                expected = samples*(layers-mode)
                passes = int(r["passes"])
                check(int(r["reloads"]) == int(r["replays"]) == expected and
                      samples*layers <= passes <= 4*samples*layers and
                      int(r["calls"]) == samples*layers + expected + 3*passes, r)
                check(float(r["eval_ms"]) > 0 and
                      (float(r["step_ms"]) >= sum(float(r[k]) for k in ("adam_ms", "reload_ms", "replay_ms")) > 0
                       if step else float(r["step_ms"]) == 0), r)
                batch[mode].append(r)
                check(abs(sum(float(x["step_ms"]) for x in batch[mode])-float(r["train_ms"])) < 1e-5, r)
        a, b = totals[rnd, n]
        check([float(seq[-1]["train_ms"]) for seq in batch] == [a, b], (rnd, n))
        p = dict(model=size, windows=n, round=rnd, base_ms=a, reuse_ms=b, saved_ms=a-b,
                 saved_pct=100*(a-b)/a, speedup=a/b)
        for label, seq in zip(("base", "reuse"), batch):
            for k in WORK:
                p[label+"_"+k] = sum(float(r[k]) if k.endswith("_ms") else int(r[k]) for r in seq)
        paired.append(p)
    if size == "110M":
        check_history(n, trajectory)
    initial, final = trajectory[0], trajectory[steps]
    check(len({scores[rnd, n] for rnd in ROUNDS}) == 1, "cloze changed across rounds")
    a, b = [mean(p[k] for p in paired) for k in ("base_ms", "reuse_ms")]
    gains = [p["saved_pct"] for p in paired]
    summary = dict(model=size, windows=n, updates=steps, tokens=count*256, rounds=len(paired),
                   base_ms=a, reuse_ms=b, saved_ms=a-b, saved_pct=100*(a-b)/a, speedup=a/b,
                   min_pct=min(gains), median_pct=median(gains), max_pct=max(gains), wins=sum(t>0 for t in gains),
                   base_tokens_s=count*256000/a, reuse_tokens_s=count*256000/b,
                   initial_nll=initial["nll"], final_nll=final["nll"], initial_ppl=initial["ppl"],
                   final_ppl=final["ppl"], initial_correct=initial["correct"], final_correct=final["correct"],
                   cloze_correct=scores[1, n], continuations_equal=4, updates_equal=steps*len(paired))
    for label in ("base", "reuse"):
        for field in WORK:
            k = label+"_"+field
            summary[k] = mean(p[k] for p in paired)
    return summary, paired


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9f}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-12-16", help="Date or unique file suffix for the raw run")
    parser.add_argument("--directory", type=Path, default=ROOT)
    args = parser.parse_args()
    outputs, pairs, offsets = [], [], []
    for size in SIZES:
        def path(kind, ext):
            return args.directory / f"ffn-reuse-{size}-{kind}-{args.date}.{ext}"
        log, errors, _, test = read_log(path("check", "txt"), size, offsets)
        worst = stress_test(path("check", "csv"), log, size)
        log, rerun, cfg, result = read_log(path("compare", "txt"), size, offsets)
        check(errors == rerun, f"{size} real errors changed")
        scores, totals = check_answers(log)
        raw = read_csv(path("compare", "csv"))
        rows = {(int(r["round"]), int(r["windows"]), int(r["step"]), r["mode"]): r for r in raw}
        check(len(rows) == len(raw) == 120, size)
        for n in (1, 10):
            summary, paired = compare(size, n, rows, scores, totals)
            summary.update(cfg, stress_program_ms=test["program_ms"], compare_program_ms=result["program_ms"],
                           real_grad_l2=max(v for (_, k), v in errors.items() if k in GRADS),
                           real_grad_worst=max((k for k in errors if k[1] in GRADS), key=errors.get)[1],
                           stress_max_rel=worst, stress_exact=192)
            for name in (*GRADS, "residual_dx", "next"):
                summary[name+"_l2"] = max(v for (_, k), v in errors.items() if k == name)
            print(f"{size} x{n} {summary['base_ms']:.3f} -> {summary['reuse_ms']:.3f} ms "
                  f"{summary['saved_pct']:+.2f}% {summary['wins']}/4 "
                  f"NLL {summary['initial_nll']} -> {summary['final_nll']} "
                  f"max L2 {100*summary['real_grad_l2']:.4f}%")
            outputs.append(summary)
            pairs.extend(paired)
    for name, data in [("summary", outputs), ("pairs", pairs)]:
        save(args.directory / f"ffn-reuse-{name}-{args.date}.csv", data)


if __name__ == "__main__":
    main()
