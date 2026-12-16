"""Build the standalone FFN reuse benchmark for verified TinyLlamas checkpoints."""
import argparse
import hashlib
from pathlib import Path
import re
import struct
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT.parent / "vendor/ANE/training"
MODELS = {
    "15M": ("cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a", 60816028),
    "42M": ("9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b", 167020572),
    "110M": ("515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24", 438381596),
}


def build(size, download):
    file = f"stories{size}.bin"
    folder = ROOT / "build" / size / "training_dynamic"
    folder.mkdir(parents=True, exist_ok=True)
    model = (ROOT.parent / "models" if size == "110M" else ROOT / "build") / file
    digest, length = MODELS[size]
    if not model.exists() and download and size != "110M":
        url = f"https://huggingface.co/karpathy/tinyllamas/resolve/main/{file}"
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read(length+1)
        if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download failed validation for {file}")
        with model.open("xb") as f:
            f.write(data)
    with model.open("rb") as f:
        d,h,l,heads,kv,vocab,context = struct.unpack("<7i", f.read(28))
        f.seek(0)
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(4*1024*1024), b""):
            sha.update(block)
    if sha.hexdigest() != digest or model.stat().st_size != length:
        raise ValueError(f"Unexpected weights for {file}")
    if heads != kv or d % heads or context < 256 or vocab != 32000:
        raise ValueError("Incompatible attention or tokenizer")
    dims = {"DIM":d, "HIDDEN":h, "HEADS":heads, "NLAYERS":l}
    for header in ("config.h", "io.h", "mil_dynamic.h", "cpu_ops.h"):
        text = (VENDOR / "training_dynamic" / header).read_text()
        if header == "config.h":
            for k, v in dims.items():
                text, n = re.subn(rf"^#define {k} [0-9]+$", f"#define {k} {v}", text, flags=re.M)
                if n != 1:
                    raise ValueError(f"Missing dimension {k}")
        (folder / header).write_text(text)
    binary = ROOT / "build" / ("ffn_reuse_" + size)
    subprocess.run(["xcrun","clang","-O2","-Wall","-Wextra","-Werror","-fobjc-arc",
                    "-DACCELERATE_NEW_LAPACK","-framework","Foundation","-framework","Accelerate",
                    "-framework","IOSurface","-isystem",str(folder.parent),"-isystem",str(VENDOR),
                    "ffn_reuse.m","ffn_static.m","-o",str(binary)], cwd=ROOT, check=True)
    print(size, d, h, l, heads, context, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing 15M and 42M data files")
    args = parser.parse_args()
    for size in MODELS:
        build(size, args.download)
