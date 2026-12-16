"""One Adam update after ten windows. Isolate processes and rotate run order."""
import csv
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODES = ["github", "shared16", "dyband16"]


def run(output):
    writer = None
    with output.open("x", newline="") as out, output.with_suffix(".txt").open("x") as log:
        for i in range(3):
            for j in range(3):
                mode = MODES[(i+j) % 3]
                print(f"run={i+1} position={j+1} mode={mode}", file=log, flush=True)
                result = subprocess.run([HERE / "build/ffn_github", "--accumulate", mode,
                                         HERE.parent / "models/stories110M.bin",
                                         HERE.parent / "vendor/ANE/training/tinystories_data00.bin"],
                                        text=True, stdout=subprocess.PIPE, stderr=log, check=True)
                row, = csv.DictReader(result.stdout.splitlines())
                if row["mode"] != mode or row["windows"] != "10":
                    raise ValueError(mode)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=["run", "position", *row])
                    writer.writeheader()
                writer.writerow(dict(run=i+1, position=j+1, **row))
                out.flush()
                print(i+1, mode, row["total_ms"], row["nll"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
