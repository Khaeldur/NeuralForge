"""Rebuild the continuous FFN train and validation split from local TinyStories IDs."""
from hashlib import sha256
from pathlib import Path
from struct import unpack

CORPUS=Path(__file__).resolve().parents[1]/"vendor/ANE/training/tinystories_data00.bin"
STEPS=256
SEQ=256
SLOTS=12
CHECKPOINTS=(0,64,128,192,256)


def windows():
    size=CORPUS.stat().st_size//2
    records=[]
    seen=set()
    with CORPUS.open("rb") as f:
        def block(start):
            f.seek(2*start)
            data=f.read(4096)
            offset=unpack("<2048H",data).index(1)
            if offset+SEQ>=2048:
                raise ValueError(f"Incomplete story window at {start+offset}")
            row=data[2*offset:2*(offset+SEQ+1)]
            ids=unpack("<257H",row)
            digest=sha256(row).hexdigest()
            if max(ids)>=32000 or digest in seen:
                raise ValueError(f"Bad or repeated token window at {start+offset}")
            seen.add(digest)
            records.append((start+offset,digest))
            return ids

        # Reserve the original twelve training windows. Spread fresh examples
        # through a different part of the first half, before all held-out data.
        for i in range(SLOTS):
            block(2048*i)
        train=[block(size//4+16384*i) for i in range(STEPS)]
        valid=[block(size//2+2048*i) for i in range(4)]
        valid.extend(block(3*size//4+2048*i) for i in range(32))
    if not all(a[0]+SEQ<b[0] for a,b in zip(records,records[1:])):
        raise ValueError("Overlapping train or validation windows")
    return train,valid,records[SLOTS:]
