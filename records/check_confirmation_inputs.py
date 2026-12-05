"""Verify the public representation and the immutable synthetic confirmation populations."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def disk_path(file):
    if os.name != "nt":
        return file
    name = os.path.abspath(file)
    if name.startswith("\\\\?\\"):
        return Path(name)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def digest(file):
    with disk_path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file):
    return json.loads(disk_path(file).read_text(encoding="utf-8"))


def check(root):
    root=disk_path(root)
    study=root/"runs/horizon_and_estimation"
    lineage=read(root/"records/independent_design/lineage.json")
    freeze=study/"analysis/confirmation_policy_freeze.json"
    populations=study/"data/confirmation"
    manifest=populations/"MANIFEST.json"
    if (digest(freeze)!=lineage["portable_policy_sha256"] or digest(manifest)!=lineage["portable_population_manifest_sha256"]):
        raise ValueError("Portable design mismatch")
    spec,m=read(freeze),read(manifest)
    if (spec['executed_policy_sha256']!=lineage['executed_policy_sha256'] or m['policy_sha256']!=digest(freeze)
            or m['executed_input_manifest_sha256']!=lineage['executed_population_manifest_sha256']
            or lineage['fixed_utc']>=lineage['generated_utc'] or len(spec["tests"])!=14):
        raise ValueError("Execution lineage mismatch")
    records={s['distributed_name']:s for s in lineage['sources'].values() if 'distributed_name' in s}
    for name in spec['runtime_sources']:
        proof=records[name]
        if not proof['runtime'] or digest(root/name)!=proof['distributed_sha256'] or spec['source_sha256'][name]!=proof['distributed_sha256']:
            raise ValueError(name)
        if name.endswith('.pt') and not proof.get('tensor_state_sha256'):
            raise ValueError("Missing tensor equivalence for "+name)
    # Also exercise the policy verifier used by the distributed evaluation itself.
    sys.path.insert(0,str(study/'scripts'))
    from confirmation_design import verify_freeze
    verify_freeze(root,study,'runtime')
    ids=set(); populations_seen=set()
    for row in m['rows']:
        path=populations/row['file']
        if digest(path)!=row['sha256']:
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as f:
            names=f['parent_id'].astype(str).tolist()
            identity=hashlib.sha256(('\n'.join(names)+'\n').encode()).hexdigest()
            if (identity!=row['parent_list_sha256'] or len(names)!=row['n'] or len(names)!=len(set(names)) or ids.intersection(names)):
                raise ValueError('Changed or overlapping parent population')
            ids.update(names); populations_seen.add((row['system'],row['stratum']))
            if row['system']=='heat':
                count=int(np.sum(f['goal_step_tick']==100))
                if count*2!=len(names) or count!=row['switched_heat_goals']:
                    raise ValueError('Changed target schedule')
    if len(ids)!=1024 or len(populations_seen)!=6:
        raise ValueError('Wrong evaluation size')
    print(f"Verified {len(spec['runtime_sources'])} frozen runtime files, {len(spec['tests'])} nominal tests and {len(ids)} distinct parents in six populations.")


if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
