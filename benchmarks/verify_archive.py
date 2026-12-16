"""Check both archived 256-step experiments without MLX, a model or the corpus."""
import csv
import math
from itertools import zip_longest

from ffn_stream_summary import ROOT, STEPS, check, paired_runs, rate_comparison


def compare_csv(path, rows):
    with path.open(newline="") as stream:
        archived = csv.DictReader(stream)
        check(archived.fieldnames == list(rows[0]), f"{path.name} columns")
        for line, (got, expected) in enumerate(zip_longest(archived, rows), 2):
            check(got is not None and expected is not None, f"{path.name} length")
            check(None not in got, f"{path.name} extra fields at line {line}")
            for key, value in expected.items():
                if got[key] == ("" if value is None else str(value)):
                    continue
                # Allow small platform differences in floating-point reductions.
                check(isinstance(value, float) and math.isclose(
                    float(got[key]), value, rel_tol=1e-10, abs_tol=1e-14
                ), f"{path.name} line {line}, {key}")


def main():
    old = ROOT / "ffn-stream-2026-12-16"
    new = ROOT / "ffn-stream-lr3-2026-12-16"
    with (ROOT / f"{new.name}-windows.csv").open(newline="") as stream:
        manifest = [(int(x["offset"]), x["sha256"]) for x in csv.DictReader(stream)]
    check(len(manifest) == STEPS + 36, "window count")
    check(len({digest for _, digest in manifest}) == len(manifest), "duplicate windows")
    windows = [dict(split="train" if i < STEPS else "eval",
                    index=i + 1 if i < STEPS else i - STEPS + 1,
                    offset=offset, sha256=digest)
               for i, (offset, digest) in enumerate(manifest)]

    def rebuild(base, rate):
        return paired_runs(base, ROOT / f"{base.name}-repeat", manifest, rate)

    reference = rebuild(old, 1e-5)
    current = rebuild(new, 3e-6)
    current[1].update(rate_comparison(reference, current, 3e-6))
    for base, (_, results) in ((old, reference), (new, current)):
        for name, rows in {**results, "windows": windows}.items():
            compare_csv(ROOT / f"{base.name}-{name}.csv", rows)
        print(f"{base.name} verified. {len(results['gradients'])} gradient comparisons.")
    for row in current[1]["summary"]:
        if row["scope"] == "both":
            print(f"{row['mode']}  {row['seconds_256']:.4f} s  {row['joules_256']:.2f} J")


if __name__ == "__main__":
    main()
