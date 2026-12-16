"""Run 3 steps per compiler process, checking state continuity across all 12."""
from pathlib import Path
import csv
import hashlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
MODEL = ROOT.parent / "models"
CORPUS = ROOT.parent / "vendor/ANE/training/tinystories_data00.bin"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def run(base):
    start = time.perf_counter()
    last = None
    with tempfile.TemporaryDirectory(prefix="ffn-state-", dir=BUILD) as folder, \
            base.with_suffix(".csv").open("x") as out, base.with_suffix(".txt").open("x") as log:
        state = Path(folder) / "start"
        for first in (1, 4, 7, 10):
            new = Path(folder) / str(first+2)
            result = subprocess.run([BUILD / "ffn_github", MODEL / "stories110M.bin", CORPUS,
                                     MODEL / "tokenizer.bin", str(first), state, new],
                                    capture_output=True, text=True)
            log.write(result.stderr)
            log.flush()
            if result.returncode:
                raise RuntimeError(result.stderr[-600:])
            resume = re.search(r"resume step=(\d+) nll=([\d.]+) correct=(\d+)", result.stderr)
            if not resume or int(resume[1]) != first-1 or (last and (resume[2], resume[3]) != last):
                raise ValueError("Changed validation after state restore")
            out.write(result.stdout)
            out.flush()
            row = list(csv.reader(result.stdout.splitlines()))[-1]
            if int(row[0]) != first+2:
                raise ValueError("Incomplete batch")
            last = row[9], row[11]
            if new.exists():
                print(f"state step={first+2} sha256={digest(new)}", file=log, flush=True)
            state = new
            print(f"Finished {first+2}/12, NLL {last[0]}", flush=True)
    with base.with_suffix(".txt").open("a") as log:
        print(f"program_ms={1000*(time.perf_counter()-start):.6f} completed=12", file=log)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
