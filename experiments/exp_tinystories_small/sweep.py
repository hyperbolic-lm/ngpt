#!/usr/bin/env python
"""exp_tinystories_small — GPT vs nGPT on TinyStories (model=small, 30K steps). [Unicorn]

Trains two runs on TinyStories with the GPT-2-small architecture
(configs/model/small.yaml: 12 layers / 12 heads / 768 dim, ctx 1024):

  gpt  : baseline GPT   (optimizer=gpt_opt,  use_nGPT=0 -> wd=0.1, warmup=2000)
  ngpt : normalized GPT (optimizer=ngpt_opt, use_nGPT=1 -> wd=0,   warmup=0)

Both: 30_000 steps, global batch 512 seqs (BATCH_SIZE=8 x GRAD_ACCUM=64), lr 3e-3
cosine->0, bf16. Tests the nGPT paper's per-step speedup / lower final val loss vs GPT.

ORCHESTRATION ONLY — each run calls scripts/train/tinystories/{gpt,ngpt}.sh; train.py
writes out_dir/{checkpoints/ckpt.pt, eval/ppl.json, stat, finished}. Idempotent +
resumable (skips a `finished`/queued run; resubmit auto-resumes from checkpoints/ckpt.pt).

Runs on the Cornell UNICORN cluster (sc3379), partitions thickstun,desa. desa-compute-01
(2080 Ti, Turing = no bf16) is excluded. Submit from the Unicorn login node:
    cd experiments/exp_tinystories_small && python sweep.py
"""
import argparse
import getpass
import os
import subprocess
import textwrap

from simple_slurm import Slurm

REPO = '/home/sc3379/workspace/research/ngpt'
ENVBIN = '/home/sc3379/anaconda3/envs/hlm/bin'
PROJECT = 'exp_tinystories_small'
EXP = f'{REPO}/experiments/{PROJECT}'
LOGS = f'{EXP}/logs'
MAX_ITERS = 30_000

METHODS = [
    ('gpt',  'scripts/train/tinystories/gpt.sh'),
    ('ngpt', 'scripts/train/tinystories/ngpt.sh'),
]


def active_jobnames():
    try:
        out = subprocess.run(['squeue', '-h', '-u', getpass.getuser(), '-o', '%j'],
                             capture_output=True, text=True).stdout
        return set(out.split())
    except Exception:
        return set()


def job_body(run_name, script, out_dir, devices, wandb_log):
    return textwrap.dedent(f'''\
        export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
        export NCCL_P2P_DISABLE=1
        export NCCL_IB_DISABLE=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export PATH={ENVBIN}:$PATH
        cd {REPO}
        if [ -f {out_dir}/finished ]; then
            echo "[$(date)] {run_name} already finished -> no-op"; exit 0
        fi
        echo "[$(date)] TRAIN {run_name} on $(hostname) ({devices} GPU)"
        RUN_NAME={run_name} OUTPUT_DIR={out_dir} DEVICES={devices} MAX_ITERS={MAX_ITERS} \\
            WANDB_LOG={wandb_log} WANDB_PROJECT=exp_tinystories_small \\
            bash {script}
        echo "[$(date)] DONE (exit $?)"
        ''')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--partition', default='thickstun,desa')
    ap.add_argument('--exclude', default='desa-compute-01',
                    help='2080 Ti node (Turing, no bf16, OOMs at seq 1024) — excluded')
    ap.add_argument('--devices', type=int, default=1)
    ap.add_argument('--time', default='24:00:00')
    ap.add_argument('--mem', default='48G')
    ap.add_argument('--cpus', type=int, default=8)
    ap.add_argument('--only', nargs='+', choices=[m for m, _ in METHODS])
    ap.add_argument('--wandb', action='store_true',
                    help='enable wandb logging (wandb_log=true; project exp_tinystories_small)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    wandb_log = 'true' if args.wandb else 'false'

    if not args.dry_run:
        os.makedirs(LOGS, exist_ok=True)
    active = active_jobnames()
    todo = [(m, s) for m, s in METHODS if not args.only or m in args.only]

    n_sub = n_skip = 0
    for run_name, script in todo:
        out_dir = f'{EXP}/{run_name}'
        jobname = f'ets_{run_name}'
        body = job_body(run_name, script, out_dir, args.devices, wandb_log)
        if args.dry_run:
            print(f'===== {jobname}  (out_dir={out_dir}) =====\n{body}')
            continue
        if os.path.exists(f'{out_dir}/finished'):
            print(f'  skip {run_name}: finished'); n_skip += 1; continue
        if jobname in active:
            print(f'  skip {run_name}: already queued'); n_skip += 1; continue
        slurm = Slurm(
            job_name=jobname, output=f'{LOGS}/{run_name}_%j.log',
            partition=args.partition, exclude=args.exclude,
            gres=f'gpu:{args.devices}', nodes=1, ntasks=1,
            cpus_per_task=args.cpus, mem=args.mem, time=args.time,
        )
        jid = slurm.sbatch(body, sbatch_cmd='sbatch --requeue', verbose=False)
        print(f'  submitted {run_name}: job {jid}  ({args.partition}, {args.devices} GPU)')
        n_sub += 1
    if not args.dry_run:
        print(f'submitted {n_sub}, skipped {n_skip}')


if __name__ == '__main__':
    main()
