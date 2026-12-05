"""Verify files, reanalyze scenario outcomes, replay a learned controller, or run the fitting code."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/"runs/controlled_evaluation"
STUDY=ROOT/"runs/horizon_and_estimation"


def verify():
    declared=json.loads((ROOT/"MANIFEST.json").read_text(encoding="utf-8"))["files"]
    for name,expected in declared.items():
        path=ROOT/name
        if os.name=='nt' and not str(path).startswith('\\\\?\\'):
            path=Path('\\\\?\\'+str(path))
        if not path.is_file():
            raise FileNotFoundError(name)
        with path.open("rb") as stream:
            actual=hashlib.file_digest(stream,"sha256").hexdigest()
        if actual!=expected:raise ValueError(f"Digest mismatch in {name}")
    print(f"Verified {len(declared)} scientific files.",flush=True)


def prepare_confirmation(directory):
    output=directory.resolve()
    if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
        raise ValueError('Choose a separate evaluation output directory.')
    sources=[STUDY/'analysis/confirmation_policy_freeze.json',STUDY/'results/estimators/heat_frozen.json',
             *(STUDY/'data/confirmation').glob('*')]
    for source in sources:
        target=output/source.relative_to(STUDY)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.read_bytes()!=source.read_bytes():
                raise ValueError('Different fixed input in '+str(target.parent))
        else:
            shutil.copyfile(source,target)
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="mode",required=True)
    for mode in ("verify","numerics","checkpoint","burgers-checkpoints","request-inputs","low-viscosity","reanalysis","mechanisms","confirmation-design","gradients","saved-confirmation","saved-timing"):
        c=sub.add_parser(mode)
        if mode in ("reanalysis","mechanisms","gradients","saved-confirmation"):c.add_argument("--output",type=Path)
    check=sub.add_parser('confirmation');check.add_argument('system',choices=('heat','burgers'));check.add_argument('output',type=Path)
    check.add_argument('--stratum',choices=('locked_nominal','locked_coefficient_ood','locked_delay_dropout'))
    finite=sub.add_parser('confirmation-finite');finite.add_argument('output',type=Path)
    finite.add_argument('--stratum',choices=('locked_nominal','locked_coefficient_ood','locked_delay_dropout'))
    finite.add_argument('--workers',type=int,default=3)
    refinement=sub.add_parser("low-viscosity-repeat")
    refinement.add_argument("output",type=Path)
    refinement.add_argument("--workers",type=int,default=3)
    summary=sub.add_parser('confirmation-summary');summary.add_argument('output',type=Path)
    timing=sub.add_parser("timing")
    timing.add_argument("seed",type=int,choices=(11,23,37))
    timing.add_argument("session",type=int,choices=(1,2,3))
    timing.add_argument("output",type=Path)
    timing.add_argument("--smoke",action="store_true")
    for mode in ("training-smoke","train"):
        c=sub.add_parser(mode);c.add_argument("output",type=Path)
        if mode=="train":c.add_argument("--group",choices=("normalized","balanced","both"),default="both")
    args=cli.parse_args();verify()
    if args.mode=="verify":return
    commands=None
    if args.mode=="numerics":
        cmd=["-m","pytest","-p","no:cacheprovider","-q",str(STUDY/"tests")]
    elif args.mode=="checkpoint":
        cmd=[STUDY/"scripts/checkpoint_replay_probe.py",ARCHIVE,STUDY,"--verify",ROOT/"records/checkpoint_replay/heat_reference.npz"]
    elif args.mode=="burgers-checkpoints":
        cmd=[ROOT/"records/replay_burgers_fit_checkpoints.py",ROOT]
    elif args.mode=="request-inputs":
        cmd=[STUDY/"scripts/fixed_request_snapshots.py"]
    elif args.mode=="low-viscosity":
        tool=ROOT/"records/replay_low_viscosity_records.py"
        commands=[[tool,STUDY/"results/low_viscosity_reference_cpu"]]
        h200=STUDY/"results/low_viscosity"
        if (h200/"summary.json").is_file():
            commands.append([tool,h200])
    elif args.mode=="low-viscosity-repeat":
        output=args.output.resolve()
        if args.workers<1 or output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
            raise ValueError("Choose a separate output directory and a positive number of CPU workers")
        commands=[[STUDY/"scripts/check_low_viscosity_feedback.py",ARCHIVE,output],
                  [STUDY/"scripts/run_low_viscosity_controls_cpu.py",ARCHIVE,output,"--workers",args.workers],
                  [ROOT/"records/replay_low_viscosity_records.py",output/"results/low_viscosity_reference_cpu"]]
    elif args.mode=="saved-timing":
        cmd=[ROOT/"records/replay_saved_request_times.py",ROOT]
    elif args.mode=="timing":
        output=args.output.resolve()
        if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
            raise ValueError("Choose a separate timing output directory")
        cmd=[STUDY/"scripts/request_timing.py",ARCHIVE,output,"--seed",args.seed,"--session",args.session]
        if args.smoke:cmd+=["--smoke"]
    elif args.mode=="reanalysis":
        saved=ROOT/"records/paired_comparisons";cmd=[saved/"replay_saved_comparisons.py",saved]
        if args.output:cmd+=["--output",args.output.resolve()]
    elif args.mode=='mechanisms':
        cmd=[ROOT/'records/replay_scientific_checks.py',ROOT]
        if args.output:cmd+=['--output',args.output.resolve()]
    elif args.mode=='confirmation-design':
        cmd=[ROOT/'records/check_confirmation_inputs.py',ROOT]
    elif args.mode=='saved-confirmation':
        if not (ROOT/'records/estimates/confirmation_readout.json').is_file():
            cli.error('This archive does not yet contain the complete independent evaluation.')
        cmd=[ROOT/'records/replay_saved_confirmation.py',ROOT]
        if args.output:cmd+=['--output',args.output.resolve()]
    elif args.mode=='gradients':
        cmd=[STUDY/'scripts/audit_gradient_traces.py',STUDY/'results/fits','--inputs',ROOT/'INPUT_DIGESTS.json']
        if args.output:cmd+=['--output',args.output.resolve()]
    elif args.mode=='confirmation':
        output=prepare_confirmation(args.output)
        cmd=[STUDY/'scripts/evaluate_confirmation.py',ARCHIVE,output,args.system]
        if args.stratum:cmd+=['--stratum',args.stratum]
    elif args.mode=='confirmation-summary':
        cmd=[STUDY/'scripts/analyze_confirmation.py',ARCHIVE,prepare_confirmation(args.output)]
    elif args.mode=='confirmation-finite':
        if args.workers<1:raise ValueError("The worker count must be positive.")
        output=prepare_confirmation(args.output)
        inputs=output/'data/confirmation'
        manifest=json.loads((inputs/'MANIFEST.json').read_text(encoding='utf-8'))
        commands=[[STUDY/'scripts/run_finite_heat_mpc.py',ARCHIVE,output,inputs/row['file'],'--n',row['n'],
                   '--workers',args.workers,'--cohort','confirmation_'+row['stratum']]
                  for row in manifest['rows'] if row['system']=='heat' and (args.stratum is None or row['stratum']==args.stratum)]
        if len(commands)!=(1 if args.stratum else 3):raise ValueError("Missing finite-control population")
    else:
        output=args.output.resolve()
        cmd=[STUDY/"scripts/train_control_models.py",ARCHIVE,output]
        cmd+=(["--smoke"] if args.mode=="training-smoke" else ["--group",args.group])
    env=os.environ.copy();env.pop("PYTHONPATH",None);env["PYTHONDONTWRITEBYTECODE"]="1"
    with tempfile.TemporaryDirectory(prefix="pde_jit_") as cache:
        env["NUMBA_CACHE_DIR"]=cache
        for command in commands if commands is not None else [cmd]:
            subprocess.run([sys.executable,*map(str,command)],check=True,cwd=ROOT,env=env)


if __name__=="__main__":main()
