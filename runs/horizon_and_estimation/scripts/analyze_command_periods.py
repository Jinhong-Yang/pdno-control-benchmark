"""Measure paired costs and realized late commands under externally assumed command periods."""
import argparse
import json
from pathlib import Path

import numpy as np

from heldout_observer import save_json, sha
from paired_costs import paired


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    ap.add_argument("system",choices=("heat","burgers"));a=ap.parse_args()
    base=a.run/"results/command_periods"/a.system
    files=sorted(base.glob("*.json"));groups={}
    driver=sha(Path(__file__).with_name("short_command_periods.py"))
    archived=a.archive/"results/factorial_records"/a.system/"B0_archived.npz"
    with np.load(archived,allow_pickle=False) as b:
        ix=np.argsort(b["parent_id"].astype(str),kind="stable");ids=b["parent_id"][ix].astype(str);original=b["episode_control_cost"][ix]
    draws=np.random.default_rng(2026120361+int(a.system=="heat")).integers(0,len(ids),(10000,len(ids)))
    for meta in files:
        rec=json.loads(meta.read_text());ident=rec["identity"];raw=meta.with_suffix(".npz")
        if ident["driver_sha256"]!=driver or sha(raw)!=rec["result_sha256"]:
            raise ValueError(f"Driver or data hash mismatch in {meta}")
        c=ident["cell"];p=ident["period_ms"]
        with np.load(raw,allow_pickle=False) as z:
            sort=np.argsort(z["parent_id"].astype(str),kind="stable")
            if not np.array_equal(ids,z["parent_id"][sort].astype(str)):raise ValueError(meta)
            d=z["delay_inner_steps"][sort];late=z["deadline_miss"][sort]
            if d.shape!=(len(ids),200) or not np.array_equal(late,d==80):raise ValueError(meta)
            groups.setdefault(c["id"],{})[p]=(z["episode_cost"][sort],float(late.mean()),float(d.mean()/80),rec["result_sha256"])
    if len(groups)!=12 or any(set(v)!={0,5,10} for v in groups.values()):
        raise ValueError("The twelve matched policies and their three periods must all be complete")
    rows=[]
    for label,periods in groups.items():
        for per in (0,5,10):
            cost,miss,delay,raw=periods[per]
            rows.append(dict(policy=label,period_ms=per,deadline_miss_fraction=miss,
                mean_tick_fraction_on_previous_command=delay,mean_cost=float(cost.mean()),
                cost_change_from_instantaneous=paired(cost,periods[0][0],original,draws),
                excess_vs_fixed_original_feedback=paired(cost,original,original,draws),raw_sha256=raw))
    save_json(a.run/"analysis"/(a.system+"_short_periods.json"),dict(policy_count=len(groups),parents=len(ids),
        driver_sha256=driver,trace_origin="Three recorded request sessions, 5000 measurements per policy per session.",
        original_B0_sha256=sha(archived),rows=rows))
    for rr in rows:
        if rr["period_ms"] in (5,10):
            print(rr["policy"],rr["period_ms"],round(100*rr["deadline_miss_fraction"],2),round(rr["cost_change_from_instantaneous"]["pp"],3))


if __name__=="__main__":
    main()
