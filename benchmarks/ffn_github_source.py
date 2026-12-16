"""Extract only FFN statements from the verified GitHub CLI, without editing it."""
from pathlib import Path
import hashlib

BASE = Path(__file__).resolve().parent.parent
# Khaeldur/NeuralForge 859c77f19d7070ae26d29e65ccc68331e558fd7d
BLOBS = {
    "cli/main.m": "0fffe42fab6f7702477b5d33e0d6645581ebf522",
    "vendor/ANE/training/stories_config.h": "621d5db6c3b81eb9ccb1c9fcafb17869e51e6696",
    "vendor/ANE/training/stories_io.h": "017d8a84cbc7341987f3f7619faf3c4dbf440da5",
    "vendor/ANE/training/stories_mil.h": "62b0d6e0175639c29cf10bcff5e99c20d8539b44",
    "vendor/ANE/training/stories_cpu_ops.h": "30fff283b12a745a77bb1e6b4ec86bb5473c77c0",
}


def extract():
    for path, digest in BLOBS.items():
        data = (BASE / path).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != digest:
            raise ValueError(f"{path} differs from GitHub 859c77f")
    lines = (BASE / "cli/main.m").read_text().splitlines(keepends=True)
    for name, lo, hi in (("COMPILE", 96, 106), ("FORWARD", 751, 759), ("BACKWARD", 817, 860)):
        print(f'#ifdef SOURCE_{name}\n#line {lo} "cli/main.m"')
        print("".join(lines[lo-1:hi]), end="")
        print("#endif")


if __name__ == "__main__":
    extract()
