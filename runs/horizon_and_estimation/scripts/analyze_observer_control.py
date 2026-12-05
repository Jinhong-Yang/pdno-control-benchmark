"""Compute scenario-paired held-out contrasts with and without an estimated state."""
import argparse
import json
from pathlib import Path
from functools import lru_cache

import numpy as np

from heldout_observer import jobs,sha


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("archive",type=Path);ap.add_argument("run",type=Path)
    a=ap.parse_args();archive=a.archive.resolve();folder=a.run/"results/heldout_observer"
    root=archive.parents[1];roster=jobs(archive,root);assert len(roster)==31
    digest=lru_cache(maxsize=None)(sha)
    result={"draws":10000,"roster":31,"seed_within_scenario":True,"by_system":{}}
    for system in ("burgers","heat"):
        entries={};ids=None;hashes={}
        for cell in roster:
            if cell["pde"]!=system or cell["cohort"]!="heldout":
                continue
            f=folder/(cell["id"]+".npz");rec=json.loads(f.with_suffix(".json").read_text())
            if "saved" in cell:
                cell=dict(cell,saved=Path(cell["saved"]).as_posix())
                assert rec["saved_cost_sha256"]==digest(root/cell["saved"])
            assert rec["result_sha256"]==sha(f) and rec["cell"]==cell
            assert rec["input_sha256"]==cell["population_sha256"]==digest(root/cell["population"])
            assert rec["checkpoint_sha256"]==(digest(root/cell["checkpoint"]) if cell["checkpoint"] else None)
            with np.load(f,allow_pickle=False) as z:
                row_ids=z["parent_id"].astype(str);cost=z["episode_control_cost"]
                if ids is None:
                    ids=row_ids
                assert len(ids)==len(set(ids))==256 and np.array_equal(ids,row_ids)
                name=cell.get("family",cell["predictor"]);entries.setdefault(name,[]).append(cost.copy())
                hashes[cell["id"]]=rec["result_sha256"]
        for name,rows in entries.items():
            assert len(rows)==(3 if name in ("original_P","selected_new_P","original_B4") else 1)
        cost={k:np.stack(v).mean(0) for k,v in entries.items()}
        denom=cost["B0_original"]
        rng=np.random.default_rng(2026120347)
        draw=rng.integers(0,256,(10000,256))
        def diff(l,r):
            delta=100*(cost[l]-cost[r]); means=delta[draw].mean(1)
            return {"point_pp":float(delta.mean()/denom.mean()),"ci95":np.quantile(means/denom.mean(),[.025,.975]).tolist(),
                    "ci95_joint_B0":np.quantile(means/denom[draw].mean(1),[.025,.975]).tolist()}
        compared=[("RS-learned","RS-true"),("RS-true","B0_tuned"),("B0-learned","B0_original"),("B0-learned-tuned","B0_tuned")]
        compared.extend((x,y) for x in ("original_P","selected_new_P","original_B4") for y in ("RS-learned","B0_tuned","RS-true"))
        deltas={left+" minus "+right:diff(left,right) for left,right in compared}
        state=deltas["RS-learned minus RS-true"];true_base=deltas["RS-true minus B0_tuned"]
        condition_4=max(map(abs,true_base["ci95"]))<1
        judgments={}
        for model in ("original_P","original_B4"):
            fm=deltas[model+" minus RS-learned"];fb=deltas[model+" minus B0_tuned"]
            conditions=[state["ci95"][0]>0,max(map(abs,fm["ci95"]))<state["point_pp"],
                        state["point_pp"]>=.5*fb["point_pp"],condition_4]
            judgments[model]={"four_conditions":list(map(bool,conditions)),"all":bool(all(conditions))}
        result["by_system"][system]={"parents":256,"denominator":float(denom.mean()),"deltas":deltas,"conditions":judgments,
                                      "role":"primary" if system=="burgers" else "auxiliary","input_sha256":hashes,
                                      "excess_over_B0":{k:diff(k,"B0_original") for k in cost}}
    result["code_sha256"]=sha(Path(__file__))
    target=a.run/"analysis/heldout_observer_readout.json"
    target.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v["conditions"] for k,v in result["by_system"].items()}))


if __name__=="__main__":
    main()
