"""Validate and summarize matched --train-stories CSV and stderr files."""
import csv
import math
from pathlib import Path
from statistics import mean, median
import sys

MODES = ("dyread16", "dyband16")
DAYS = ("shared16", "dyband16")
PARTS = ("load_ms", "first_ms", "reload_ms", "replay_ms", "ffn_backward_ms", "adam_ms", "other_ms")
TENSORS = ("dx", "dh1", "dh3", "dw1", "dw2", "dw3", "residual_dx", "next")


def check(ok, where):
    if not ok:
        raise ValueError(f"Invalid paired result at {where}")


def verify(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    log = path.with_suffix(".txt").read_text().splitlines()

    def records(prefix):
        return [dict(word.split("=", 1) for word in line.split() if "=" in word)
                for line in log if line.startswith(prefix)]

    modes = DAYS if any(r["mode"] == DAYS[0] for r in rows) else MODES
    done = records("compiles=")
    check(len(done) == 1 and done[0]["compiles"] == ("8" if modes == DAYS else "4") and done[0]["result"] == "PASS", path)
    checks = records("step=")
    check(len(checks) == 13 and all(int(r["step"]) == i and r["state_equal"] == r["logits_equal"] == "1"
                                    for i, r in enumerate(checks)), "Adam and logits")
    windows = records("window=")
    check(len(windows) == 16 and all(r["split"] == ("train" if i < 12 else "eval")
                                     for i, r in enumerate(windows)), "split")
    offsets = [int(r["offset"]) for r in windows]
    check(all(y-x > 256 for x, y in zip(offsets, offsets[1:])), "overlap")
    check(len(rows) == 26, path)
    data = {(int(r["step"]), r["mode"]): r for r in rows}
    pairs = []
    train, evaluate = [0., 0.], [0., 0.]
    hit = 0
    target = float(data[0, modes[0]]["nll"]) - .01
    for step in range(13):
        pair = [data[step, mode] for mode in modes]
        a, b = pair
        for key in ("tokens", "train_nll", "passes", "splits", "nll", "ppl",
                    "correct", "eval_tokens", "target", "hit"):
            check(a[key] == b[key], (step, key))
        nll = float(a["nll"])
        check(abs(math.exp(nll)-float(a["ppl"])) < 1e-8 and int(a["eval_tokens"]) == 1024
              and 0 <= int(a["correct"]) <= 1024 and int(a["tokens"]) == 256*step, step)
        check(abs(nll-float(checks[step]["nll"])) < 1e-8 and abs(float(a["target"])-target) < 1e-8, step)
        if not hit and nll <= target:
            hit = step
        check(hit == int(a["hit"]), "time to target")
        for i, r in enumerate(pair):
            check(int(r["order"]) == (step+i+1) % 2, "order")
            train[i] += float(r["step_ms"])
            evaluate[i] += float(r["eval_ms"])
            check(abs(train[i]-float(r["train_ms"])) < 1e-4 and
                  abs(evaluate[i]-float(r["eval_cum_ms"])) < 1e-4, "totals")
            if step:
                elapsed = float(r["step_ms"])
                check(float(r["train_nll"]) > 0 and 0 < float(r["adam_ms"]) < elapsed, step)
                if r["mode"] == "shared16":
                    check(r["dy_prep_ms"] == "", "combined h and dy input")
                else:
                    check(0 < float(r["dy_prep_ms"]) < elapsed, step)
                if "reload_ms" in r or modes == DAYS:
                    check(all(float(r[k]) > 0 for k in PARTS) and
                          abs(sum(float(r[k]) for k in PARTS)-elapsed) < 5e-6, "step budget")
                    check(int(r["ane_calls"]) == 24 + 3*int(r["passes"]) and
                          0 < float(r["first_ane_ms"]) <= float(r["first_ms"]) and
                          0 < float(r["replay_ane_ms"]) <= float(r["replay_ms"]) and
                          0 < float(r["grad_ane_ms"]) + float(r["grad_setup_ms"]) <= float(r["ffn_backward_ms"]),
                          "ANE subtotals")
                check(12 <= int(r["passes"]) <= 48 and
                      int(r["passes"])-12 <= int(r["splits"]) <= 36, "groups")
        if step:
            pairs.append(pair)

    raw = records("block ")
    blocks = {(int(r["layer"]), int(r["pair"]), r["mode"]): r for r in raw}
    check(len(raw) == len(blocks) == 144, "blocks")
    bp = [[blocks[l, k, mode] for mode in modes] for l in range(12) for k in range(6)]
    for a, b in bp:
        check(a["passes"] == b["passes"] and a["splits"] == b["splits"], "block splits")
    errors = records("error ")
    check(len(errors) == 96 and {(int(r["layer"]), r["tensor"]) for r in errors} ==
          {(l, t) for l in range(12) for t in TENSORS}, "reference")
    check(all(0 <= float(r["l2"]) <= .005 and math.isfinite(float(r["max_abs"]))
              for r in errors), "FP32")
    fd = records("attention_layer=")
    check({r["attention_layer"] for r in fd} == {"0", "11"} and
          all(float(r["directional_rel"]) < .005 for r in fd), "attention")
    quality = []
    for kind, count, keys in (("choice ", 8, ("correct", "logp_yes", "logp_no")),
                              ("generation ", 4, ("tokens",))):
        answers = records(kind)
        check(len(answers) == 2*count, kind)
        for j in range(count):
            a, b = answers[2*j:2*j+2]
            check(int(a["id"]) == int(b["id"]) == j and (a["mode"], b["mode"]) == modes and
                  all(a[key] == b[key] for key in keys), kind)
            if "correct" in a:
                check(int(a["correct"]) == (float(a["logp_yes"]) > float(a["logp_no"])), kind)
                quality.append(int(a["correct"]))
    print(path.name, "train", *[round(v, 3) for v in train],
          "train+validation", *[round(t+v, 3) for t, v in zip(train, evaluate)],
          "whole program", done[0]["program_ms"], "hit", hit or "none")
    return pairs, bp, errors, (offsets, quality, [r[0]["nll"] for r in pairs]), data[0, modes[0]]


def compare(pairs, field):
    a, b = ([float(p[i][field]) for p in pairs] for i in (0, 1))
    delta = [x-y for x, y in zip(a, b)]
    print(field, len(pairs), "mean", round(mean(a), 6), round(mean(b), 6),
          "median", round(median(a), 6), round(median(b), 6), "mean savings %",
          round(100*(1-sum(b)/sum(a)), 4), "median paired savings ms", round(median(delta), 6),
          "faster", sum(v > 0 for v in delta))


def main(paths):
    check(paths and len(set(paths)) == len(paths), "unique CSV paths required")
    series = [verify(path) for path in paths]
    check(all(item[3] == series[0][3] for item in series), "different training/evaluation results")
    steps = [p for item in series for p in item[0]]
    blocks = [p for item in series for p in item[1]]
    days = steps[0][0]["mode"] == "shared16"
    for sample in (blocks, [p for p in blocks if int(p[0]["splits"])]):
        if sample:
            for field in ("setup_grad_ms" if days else "prep_ms", "total_ms"):
                compare(sample, field)
    for field in (PARTS + ("step_ms",) if days else ("dy_prep_ms", "step_ms")):
        compare(steps, field)
    compare([item[0][-1] for item in series], "train_ms")
    print("splits per training run", sum(int(p[0]["splits"]) for p in series[0][0]))
    print("max relative L2", {k: max(float(r["l2"]) for item in series for r in item[2]
                                      if r["tensor"] == k) for k in TENSORS})
    print("choices", series[0][3][1])
    for row in (series[0][4], steps[-1][0]):
        print("step", row["step"], "NLL", row["nll"], "PPL", row["ppl"], "correct", row["correct"])


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])

