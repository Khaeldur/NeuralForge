"""Verify paired stability timings and summarize pass caps or dW layouts in ms."""
import csv
import itertools
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

MODES = {"boost": 1, "two": 2, "bands": 4}
DW_MODES = {"separate": 4, "stacked": 4, "direct": 4}
DW2_MODES = {"transpose": 4, "direct2": 4, "gate16": 4}
DH_MODES = {"gate16": 4, "copy16": 4, "shared16": 4}
H_MODES = {"shared16": 4, "hcopy16": 4, "hshared16": 4}
SUM_MODES = {"gpacked16": 4, "sum16": 4, "first16": 4}
DX_MODES = {"first16": 4, "dx16": 4, "dxfirst16": 4}
DY_MODES = {"dxfirst16": 4, "dycopy16": 4, "dydual16": 4}
SHARED_DY_MODES = {"dxfirst16": 4, "dyshared16": 4}
DY_SCALE_MODES = {"dyshared16": 4, "dyscale16": 4}
DY_PEAK_MODES = {"dyscale16": 4, "dypeak16": 4}
DY_BAND_MODES = {"dyread16": 4, "dyband16": 4}
DY_READ_MODES = {"dypeak16": 4, "dyread16": 4}
DX_ELEMENTS = 768 * 256
DY_ELEMENTS = 768 * 256
DW_ELEMENTS = 768 * 2048  # per matrix
GATE_BYTES = 2048 * 256 * 2
DH_ELEMENTS = 2 * 2048 * 256  # same size for h1 + h3 and dh1 + dh3
PARTS = ("forward_ms", "prep_ms", "grad_ane_ms", "io_other_ms", "accumulate_ms")
TRIALS = set(("dense dy16 dy64 dy256 dy4096 dy65536 dy1048576 eight_dy mixed_dy "
              "zero_dy lone_dy zero_x both_zero masked eight_x recovery").split())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def gate_modes(rows):
    alternatives = {r["mode"] for r in rows} - {"hshared16"}
    check(len(alternatives) == 1 and alternatives <= {"gshared16", "gsplit16", "gpacked16"},
          "Expected one paired gate study")
    return {"hshared16": 4, alternatives.pop(): 4}


def dy_modes(rows):
    observed = {r["mode"] for r in rows}
    modes = (DY_BAND_MODES if "dy_group_bytes" in rows[0] else
             DY_READ_MODES if "dy_initial_copy_bytes" in rows[0] else
             DY_PEAK_MODES if "dy_peak_scans" in rows[0] else
             DY_SCALE_MODES if "dy_scale_input_ms" in rows[0] else
             SHARED_DY_MODES if "dyshared16" in observed else DY_MODES)
    check(observed == set(modes), "Unexpected dy variants")
    return modes


def read_samples(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(rows, "No samples")
    dw = "dw13_calls" in rows[0]
    dw2 = "dw2_calls" in rows[0]
    dh = "dh_read_ms" in rows[0]
    h = "h_stage_ms" in rows[0]
    gate = "gate_copy_bytes" in rows[0]
    weight_sum = "dw_zero_ms" in rows[0]
    activation_sum = "act_zero_ms" in rows[0]
    dy = "dy_converted" in rows[0]
    modes = (dy_modes(rows) if dy else DX_MODES if activation_sum else SUM_MODES if weight_sum else
             gate_modes(rows) if gate else H_MODES if h else DH_MODES if dh else
             DW2_MODES if dw2 else DW_MODES if dw else MODES)
    expected = set(itertools.product(map(str, range(42, 48)), "AB", TRIALS))
    cases = defaultdict(list)
    for r in rows:
        key = (r["seed"], r["set"], r["case"])
        cases[key].append(r)
        cap = modes[r["mode"]]
        passes = int(r["passes"])
        dw_calls = (1 if dw and r["mode"] != "separate" else 2) * passes
        check(1 <= passes <= cap and int(r["calls"]) == 1 + 2*passes + dw_calls, key)
        if r["case"] == "mixed_dy":
            check(passes == cap, key)
        for field in PARTS + ("total_ms", "forward_ane_ms"):
            r[field] = float(r[field])
            check(math.isfinite(r[field]) and r[field] >= 0, (key, field))
        check(abs(sum(r[k] for k in PARTS) - r["total_ms"]) < 0.000004, key)
        check(0 < r["forward_ane_ms"] <= r["forward_ms"] and r["grad_ane_ms"] > 0, key)
        if dw:
            check(int(r["dw13_calls"]) == dw_calls, key)
            for name in ("dw13_ms", "dw13_ane_ms"):
                r[name] = float(r[name])
            check(0 < r["dw13_ane_ms"] <= r["dw13_ms"] <= r["total_ms"], key)
            check(r["dw13_ane_ms"] <= r["grad_ane_ms"], key)
            check(r["result"] == "PASS", (key, r["mode"]))
        if dw2:
            baseline = r["mode"] == "transpose"
            check(int(r["dw2_calls"]) == passes, key)
            check(int(r["dw2_transposes"]) == (2*passes if baseline else 0), key)
            for name in ("dw2_ms", "dw2_ane_ms", "gate_ms", "dw2_transpose_ms"):
                r[name] = float(r[name])
                check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
            check((r["dw2_transpose_ms"] > 0) == baseline, key)
            if gate:
                shared = r["mode"] != "hshared16"
                check(int(r["gate_copy_bytes"]) == (0 if shared else GATE_BYTES), key)
                check((r["gate_ms"] == 0) == shared, key)
            else:
                check(r["gate_ms"] > 0, key)
            check(r["gate_ms"] <= r["forward_ms"], key)
            check(0 < r["dw2_ane_ms"] <= r["dw2_ms"], key)
            check(r["dw2_ane_ms"] + r["dw2_transpose_ms"] <= r["dw2_ms"] + 0.000002, key)
            check(r["dw2_ane_ms"] + r["dw13_ane_ms"] <= r["grad_ane_ms"], key)
            check(r["dw2_ms"] + r["dw13_ms"] <= r["total_ms"] - r["forward_ms"], key)
            r["dw2_with_gate_ms"] = r["dw2_ms"] + r["gate_ms"]
        if dh:
            for name in ("dh_read_ms", "dh_write_ms", "dh_final_ms"):
                r[name] = float(r[name])
                check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
            converted = r["mode"] == "gate16"
            copied = r["mode"] == "copy16"
            check(int(r["dh_converted"]) == (2*DH_ELEMENTS*passes if converted else 0), key)
            check(int(r["dh_copy_bytes"]) == (2*DH_ELEMENTS*passes if copied else 0), key)
            check((r["dh_read_ms"] > 0) == converted, key)
            check((r["dh_write_ms"] > 0) == (converted or copied), key)
            check(0 < r["dh_final_ms"] <= r["accumulate_ms"], key)
            check(r["dh_write_ms"] + r["dw13_ane_ms"] <= r["dw13_ms"] + 0.000002, key)
            r["dh_transfer_ms"] = r["dh_read_ms"] + r["dh_write_ms"]
            check(r["dh_transfer_ms"] <= r["io_other_ms"] + 0.000002, key)
            r["dh_with_sum_ms"] = r["dh_transfer_ms"] + r["dh_final_ms"]
        if h:
            for name in ("h_stage_ms", "back_input_ms", "back_ane_ms"):
                r[name] = float(r[name])
                check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
            converted = r["mode"] == "shared16"
            copied = r["mode"] == "hcopy16"
            check(int(r["h_converted"]) == (DH_ELEMENTS*(1+passes) if converted else 0), key)
            check(int(r["h_copy_bytes"]) == (2*DH_ELEMENTS if copied else 0), key)
            check((r["h_stage_ms"] > 0) == (converted or copied), key)
            check(r["h_stage_ms"] + r["gate_ms"] + r["forward_ane_ms"] <= r["forward_ms"] + 2e-6, key)
            check(0 < r["back_input_ms"] <= r["io_other_ms"] + 2e-6, key)
            check(r["back_ane_ms"] > 0 and
                  abs(r["back_ane_ms"] + r["dw13_ane_ms"] + r["dw2_ane_ms"] - r["grad_ane_ms"]) < 3e-6, key)
            # Backward writes interleave h and dy in the baseline. Include dy in all modes.
            r["h_and_dy_ms"] = r["h_stage_ms"] + r["back_input_ms"]
            r["h_dy_eval_ms"] = r["h_and_dy_ms"] + r["back_ane_ms"]
        if weight_sum:
            for name in ("dw_zero_ms", "dw_stage_ms", "dw13_sum_ms", "dw2_sum_ms"):
                r[name] = float(r[name])
                check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
            staged = r["mode"] == "gpacked16"
            elements = 3 * DW_ELEMENTS * passes
            check(int(r["dw_scratch_bytes"]) == (2*DW_ELEMENTS*4 if staged else 0), key)
            check(int(r["dw_staged_bytes"]) == (elements*4 if staged else 0), key)
            check(int(r["dw_direct_elements"]) == (0 if staged else elements), key)
            check((r["dw_zero_ms"] == 0) == (activation_sum or r["mode"] == "first16"), key)
            check((r["dw_stage_ms"] > 0) == staged, key)
            check(r["dw_zero_ms"] <= r["prep_ms"] and r["dw_stage_ms"] <= r["io_other_ms"], key)
            check(r["dw13_sum_ms"] > 0 and r["dw2_sum_ms"] > 0, key)
            # dw_stage_ms is already included in the two read-and-sum intervals.
            r["dw_read_sum_ms"] = r["dw13_sum_ms"] + r["dw2_sum_ms"]
            r["dw_with_zero_ms"] = r["dw_read_sum_ms"] + r["dw_zero_ms"]
            check(0 < r["dw_read_sum_ms"] - r["dw_stage_ms"] <= r["accumulate_ms"] + 3e-6, key)
        if activation_sum:
            for name in ("act_zero_ms", "dx_stage_ms", "dx_sum_ms"):
                r[name] = float(r[name])
                check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
            staged_dx = r["mode"] == "first16"
            overwrite = dy or r["mode"] == "dxfirst16"
            count = DX_ELEMENTS * passes
            check(int(r["dx_staged_bytes"]) == (count*4 if staged_dx else 0), key)
            check(int(r["dx_direct_elements"]) == (0 if staged_dx else count), key)
            check(int(r["act_zero_bytes"]) == (0 if overwrite else 4*(DX_ELEMENTS+DH_ELEMENTS)), key)
            check((r["act_zero_ms"] == 0) == overwrite and r["act_zero_ms"] <= r["prep_ms"], key)
            check((r["dx_stage_ms"] > 0) == staged_dx and r["dx_stage_ms"] <= r["io_other_ms"], key)
            check(r["dx_sum_ms"] > 0, key)
            check(r["dx_sum_ms"] + r["dh_final_ms"] + r["dw_read_sum_ms"] <= r["accumulate_ms"] + 4e-6, key)
            r["dx_read_sum_ms"] = r["dx_stage_ms"] + r["dx_sum_ms"]
            r["act_with_zero_ms"] = r["act_zero_ms"] + r["dx_read_sum_ms"] + r["dh_final_ms"]
        if dy:
            separate = r["mode"] == "dxfirst16"
            copied = r["mode"] == "dycopy16"
            count = DY_ELEMENTS * passes
            check(int(r["dy_converted"]) == (count*2 if separate else count), key)
            check(int(r["dy_copy_bytes"]) == (count*2 if copied else 0), key)
            extra = r["dw2_input_ms"] = float(r["dw2_input_ms"])
            check(math.isfinite(extra) and extra >= 0 and (extra > 0) == separate, key)
            check(extra + r["dw2_ane_ms"] <= r["dw2_ms"] + 2e-6, key)
            # The paired modes fill both surfaces before backward dispatch.
            r["dy_input_ms"] = r["back_input_ms"] + extra
            check(0 < r["dy_input_ms"] <= r["io_other_ms"] + 2e-6, key)
            if "dy_scale_input_ms" in r:
                fused = "dy_peak_scans" in r or r["mode"] == "dyscale16"
                for name in ("dy_scale_ms", "dy_scale_input_ms"):
                    r[name] = float(r[name])
                    check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
                check(int(r["dy_scale_bytes"]) == (0 if fused else count*4), key)
                check(int(r["dy_fused_elements"]) == (count if fused else 0), key)
                check((r["dy_scale_ms"] == 0) == fused and r["dy_scale_ms"] <= r["prep_ms"], key)
                # The outer interval spans the separate scale (if any) and the input write.
                check(r["dy_scale_ms"] + r["dy_input_ms"] <= r["dy_scale_input_ms"] + 2e-6, key)
                check(r["dy_scale_input_ms"] <= r["prep_ms"] + r["io_other_ms"] + 2e-6, key)
            if "dy_peak_scans" in r:
                reuse_peak = "dy_initial_copy_bytes" in r or r["mode"] == "dypeak16"
                check(int(r["dy_peak_scans"]) == (passes if reuse_peak else 2*passes), key)
                for name in ("dy_select_ms", "dy_prep_input_ms"):
                    r[name] = float(r[name])
                    check(math.isfinite(r[name]) and r[name] >= 0, (key, name))
                check(r["dy_select_ms"] <= r["prep_ms"], key)
                check(r["dy_select_ms"] + r["dy_scale_input_ms"] <= r["dy_prep_input_ms"] + 2e-6, key)
                check(r["prep_ms"] + r["dy_input_ms"] <= r["dy_prep_input_ms"] + 2e-6, key)
                check(r["dy_prep_input_ms"] <= r["prep_ms"] + r["io_other_ms"] + 2e-6, key)
            if "dy_group_bytes" in r:
                fused = r["mode"] == "dyband16"
                splits = int(r["dy_splits"])
                size = 0 if fused else 4*DY_ELEMENTS
                check(int(r["dy_group_scratch_bytes"]) == size, key)
                check(int(r["dy_group_bytes"]) == size*splits, key)
                check(int(r["dy_fused_splits"]) == (splits if fused else 0), key)
                cost = r["dy_split_input_ms"] = float(r["dy_split_input_ms"])
                check(0 <= cost <= r["dy_prep_input_ms"] and (cost > 0) == (splits > 0), key)
            if "dy_initial_copy_bytes" in r:
                copied = r["mode"] == "dypeak16"
                check(passes-1 <= int(r["dy_splits"]) <= min(passes, cap-1), key)
                for source, copies in (("initial", 1), ("remainder", passes-1)):
                    prefix = f"dy_{source}_copy"
                    expected_bytes = 4*DY_ELEMENTS*copies if copied else 0
                    check(int(r[prefix+"_bytes"]) == expected_bytes, key)
                    duration = r[prefix+"_ms"] = float(r[prefix+"_ms"])
                    check(math.isfinite(duration) and duration >= 0 and
                          (duration > 0) == (expected_bytes > 0), key)
                r["dy_source_copy_ms"] = r["dy_initial_copy_ms"] + r["dy_remainder_copy_ms"]
                check(r["dy_source_copy_ms"] + r["dy_select_ms"] <= r["prep_ms"] + 2e-6, key)
        check(r["nonfinite"] == r["zero_errors"] == "0", key)
        errors = [float(v) for k, v in r.items()
                  if k.endswith(("_l2", "_bg", "_spike")) and v != "-"]
        if not errors:
            check(all(float(v) == 0 for k, v in r.items() if k.endswith("_abs")), key)
        check(all(math.isfinite(v) for v in errors), key)
        check(r["result"] == ("PASS" if max(errors, default=0) <= 0.005 else "FAIL"), key)
        r["gradient_ms"] = r["total_ms"] - r["forward_ms"]
    check(set(cases) == expected, "Missing or unexpected test cases")
    for key, group in cases.items():
        orders = []
        check(len(group) == 6*len(modes), key)
        for i in range(1, 7):
            batch = [r for r in group if int(r["round"]) == i]
            check([int(r["position"]) for r in batch] == list(range(1, len(modes)+1)), key)
            orders.append(tuple(r["mode"] for r in batch))
        permutations = list(itertools.permutations(modes))
        check(Counter(orders) == Counter(permutations * (6//len(permutations))), key)
        if dw:
            scales = ("passes", "scale1", "scale2", "scale3", "scale4")
            if "dy_splits" in group[0]:
                scales += ("dy_splits",)
            check(len({tuple(r[k] for k in scales) for r in group}) == 1, key)
    return rows


def summarize(rows, label):
    print(label)
    print("cap samples passes   passed  fwd    prep   grad_ane io     sum    gradient "
          "total   median  p95   vs1    total_sum_ms")
    for mode, cap in MODES.items():
        group = [r for r in rows if r["mode"] == mode]
        elapsed = sorted(r["total_ms"] for r in group)
        n = len(group)
        if cap == 1:
            baseline = sum(elapsed)
        counts = Counter(int(r["passes"]) for r in group)
        passed = sum(r["result"] == "PASS" for r in group)
        means = [statistics.mean(r[k] for r in group) for k in PARTS + ("gradient_ms", "total_ms")]
        print(cap, n, "/".join(str(counts[k]) for k in (1, 2, 4)), passed,
              *(f"{value:.4f}" for value in means),
              f"{statistics.median(elapsed):.4f}", f"{elapsed[math.ceil(0.95*n)-1]:.4f}",
              f"{sum(elapsed)/baseline:.4f}", f"{sum(elapsed):.3f}")


def summarize_dw(rows):
    if "dy_group_bytes" in rows[0]:
        modes = DY_BAND_MODES
        fields = ("dy_split_input_ms", "dy_prep_input_ms", "grad_ane_ms")
    elif "dy_initial_copy_bytes" in rows[0]:
        modes = DY_READ_MODES
        fields = ("dy_initial_copy_ms", "dy_remainder_copy_ms", "dy_source_copy_ms",
                  "prep_ms", "dy_prep_input_ms", "grad_ane_ms")
    elif "dy_peak_scans" in rows[0]:
        modes = DY_PEAK_MODES
        fields = ("dy_select_ms", "prep_ms", "dy_prep_input_ms", "grad_ane_ms")
    elif "dy_scale_input_ms" in rows[0]:
        modes = DY_SCALE_MODES
        fields = ("dy_scale_ms", "dy_input_ms", "dy_scale_input_ms", "grad_ane_ms")
    elif "dy_converted" in rows[0]:
        modes = dy_modes(rows)
        fields = ("back_input_ms", "dw2_input_ms", "dy_input_ms", "back_ane_ms", "dw2_ane_ms", "grad_ane_ms")
    elif "act_zero_ms" in rows[0]:
        modes = DX_MODES
        fields = ("act_zero_ms", "dx_stage_ms", "dx_sum_ms", "dx_read_sum_ms",
                  "dh_final_ms", "act_with_zero_ms", "grad_ane_ms")
    elif "dw_zero_ms" in rows[0]:
        modes = SUM_MODES
        fields = ("dw_zero_ms", "dw_stage_ms", "dw13_sum_ms", "dw2_sum_ms",
                  "dw_read_sum_ms", "dw_with_zero_ms", "grad_ane_ms")
    elif "gate_copy_bytes" in rows[0]:
        modes = gate_modes(rows)
        fields = ("gate_ms", "dw2_ane_ms", "dw2_ms", "dw2_with_gate_ms", "forward_ms")
    elif "h_stage_ms" in rows[0]:
        modes = H_MODES
        fields = ("h_stage_ms", "back_input_ms", "h_and_dy_ms", "back_ane_ms",
                  "h_dy_eval_ms", "forward_ms")
    elif "dh_read_ms" in rows[0]:
        modes = DH_MODES
        fields = ("dh_read_ms", "dh_write_ms", "dh_transfer_ms", "dh_final_ms",
                  "dh_with_sum_ms", "dw13_ane_ms", "dw13_ms")
    elif "dw2_calls" in rows[0]:
        modes = DW2_MODES
        fields = ("dw2_ane_ms", "dw2_ms", "dw2_with_gate_ms")
    else:
        modes = DW_MODES
        fields = ("dw13_ane_ms", "dw13_ms")
    fields += ("gradient_ms", "total_ms")
    print("groups mode samples calls", *fields, "median p95 saved_ms saved_% total_sum_ms")
    for passes in ("all", "1", "2", "4"):
        for mode in modes:
            group = [r for r in rows if r["mode"] == mode and
                     (passes == "all" or r["passes"] == passes)]
            elapsed = sorted(r["total_ms"] for r in group)
            means = [statistics.mean(r[k] for r in group) for k in fields]
            if mode == next(iter(modes)):
                baseline = means[-1]
            saved = baseline - means[-1]
            print(passes, mode, len(group), sum(int(r["calls"]) for r in group),
                  *(f"{value:.4f}" for value in means),
                  f"{statistics.median(elapsed):.4f}", f"{elapsed[math.ceil(0.95*len(group))-1]:.4f}",
                  f"{saved:.4f}", f"{100*saved/baseline:.2f}", f"{sum(elapsed):.3f}")


def paired_timings(rows):
    if "dy_group_bytes" in rows[0]:
        modes = DY_BAND_MODES
        fields = ("dy_prep_input_ms", "grad_ane_ms")
    elif "dy_initial_copy_bytes" in rows[0]:
        modes = DY_READ_MODES
        fields = ("dy_source_copy_ms", "prep_ms", "dy_prep_input_ms", "grad_ane_ms")
    elif "dy_peak_scans" in rows[0]:
        modes = DY_PEAK_MODES
        fields = ("dy_select_ms", "prep_ms", "dy_prep_input_ms", "grad_ane_ms")
    elif "dy_scale_input_ms" in rows[0]:
        modes = DY_SCALE_MODES
        fields = ("dy_scale_input_ms", "grad_ane_ms")
    elif "dy_converted" in rows[0]:
        modes = dy_modes(rows)
        fields = ("dy_input_ms", "back_ane_ms", "dw2_ane_ms", "grad_ane_ms")
    elif "act_zero_ms" in rows[0]:
        modes = DX_MODES
        fields = ("dx_read_sum_ms", "dh_final_ms", "act_with_zero_ms")
    elif "dw_zero_ms" in rows[0]:
        modes = SUM_MODES
        fields = ("dw13_sum_ms", "dw2_sum_ms", "dw_read_sum_ms", "dw_with_zero_ms")
    elif "gate_copy_bytes" in rows[0]:
        modes = gate_modes(rows)
        fields = ("gate_ms", "dw2_ane_ms", "dw2_ms", "dw2_with_gate_ms", "forward_ms", "back_ane_ms")
    elif "h_stage_ms" in rows[0]:
        modes = H_MODES
        fields = ("h_and_dy_ms", "back_ane_ms", "h_dy_eval_ms")
    elif "dh_read_ms" in rows[0]:
        modes = DH_MODES
        fields = ("dh_transfer_ms", "dh_with_sum_ms", "dw13_ms")
    else:
        modes = DW2_MODES
        fields = ("dw2_with_gate_ms",)
    pairs = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ("run", "seed", "set", "case", "round"))
        pairs[key][r["mode"]] = r
    print("baseline mode field pairs faster median_saved_ms median_saved_% mean_saved_ms saved_%")
    for left, right in itertools.combinations(modes, 2):
        for field in fields + ("gradient_ms", "total_ms"):
            baseline = [p[left][field] for p in pairs.values()]
            diffs = [p[left][field] - p[right][field] for p in pairs.values()]
            ratios = [100*d/b for d, b in zip(diffs, baseline)]
            print(left, right, field, len(pairs), sum(d > 0 for d in diffs),
                  f"{statistics.median(diffs):.4f}", f"{statistics.median(ratios):.2f}",
                  f"{statistics.mean(diffs):.4f}", f"{100*sum(diffs)/sum(baseline):.2f}")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("Usage: ffn_stability_summary.py timings.csv [repeat.csv ...]")
    samples = []
    for run, filename in enumerate(sys.argv[1:]):
        batch = read_samples(Path(filename))
        check(not samples or (samples[0].keys() - {"run"} == batch[0].keys() and
              {r["mode"] for r in samples} == {r["mode"] for r in batch}), "Different studies")
        for row in batch:
            row["run"] = run
        samples.extend(batch)
    if "dw13_calls" in samples[0]:
        summarize_dw(samples)
        if "dw2_calls" in samples[0]:
            paired_timings(samples)
    else:
        summarize(samples, "All cases")
        summarize([r for r in samples if r["case"] == "mixed_dy"], "Same input with 1/2/4 passes")
        summarize([r for r in samples if r["case"] in {"dense", "recovery"}], "Dense input")
