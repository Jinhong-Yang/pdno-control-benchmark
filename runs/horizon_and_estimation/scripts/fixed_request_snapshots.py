"""Read the fixed causal observations for the complete-request timing benchmark."""
import hashlib
import json
from pathlib import Path

import numpy as np


def build(system,n=64,ticks=(0,50,100,150)):
    folder=Path(__file__).resolve().parents[1]/"data/fixed_requests"
    index=json.loads((folder/"index.json").read_text(encoding="utf-8"))["systems"]
    if system not in index or n<1 or n>64 or not set(ticks)<=set(index[system]["ticks"]) or len(set(ticks))!=len(ticks):
        raise ValueError("Unrecorded population, parent count or sampling schedule")
    file=folder/(system+".npz");rec=index[system]
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=rec["sha256"]:
            raise ValueError("Fixed timing inputs changed")
    with np.load(file,allow_pickle=False) as src:
        parents=src["parent_id"].astype(str);when=src["tick"]
        distinct=list(dict.fromkeys(parents))
        if len(distinct)!=64 or len(parents)!=256 or distinct!=sorted(distinct):
            raise ValueError("Unexpected fixed request ordering")
        use=np.isin(parents,distinct[:n])&np.isin(when,ticks)
        out={k:src[k][use] for k in src.files}
    if len(out["tick"])!=n*len(ticks) or any(
        sorted(out["tick"][out["parent_id"].astype(str)==p].tolist())!=sorted(ticks) for p in distinct[:n]):
        raise ValueError("Incomplete fixed request schedule")
    return out,dict(**rec["source_digests"],fixed_observations_sha256=rec["sha256"])


if __name__=="__main__":
    for system in ("burgers","heat"):
        all_rows,proof=build(system)
        small,_=build(system,2)
        if any(not np.array_equal(v[:8],small[k]) for k,v in all_rows.items()):
            raise ValueError("Small request schedule differs from the first two recorded parents")
        print(f"{system}: {len(all_rows['tick'])} verified request observations, SHA-256 {proof['fixed_observations_sha256']}")
