# exp_tinystories_small — GPT vs nGPT on TinyStories

## Design
Train two models to **30,000 steps** on TinyStories (GPT-2 BPE, ctx 1024), identical
except the normalization scheme, and compare convergence + final validation loss. The
architecture is defined once in `configs/model/small.yaml`.

| Run  | model (small) | recipe     | use_nGPT | weight_decay | warmup | base_scale   |
|------|---------------|------------|----------|--------------|--------|--------------|
| gpt  | 12L/12H/768d  | `gpt_opt`  | 0        | 0.1          | 2000   | 0.02         |
| ngpt | 12L/12H/768d  | `ngpt_opt` | 1        | 0.0          | 0      | 1/sqrt(768)  |

Shared: lr 3e-3 cosine→0, global batch **512 seqs** (`BATCH_SIZE=8 × GRAD_ACCUM=64`),
bf16 weights + autocast, AdamW betas (0.9, 0.95), grad-clip 1.0, eval every 1000 steps
(`eval_iters=200`).

## Hypothesis
Per the nGPT paper (Loshchilov et al., ICLR 2025), hypersphere normalization should let
**nGPT reach a given val loss in fewer steps than GPT** (per-step speedup) and/or reach a
**lower final val loss at 30k steps**. On TinyStories we expect `nGPT val loss ≤ GPT`,
gap largest in early-to-mid training.

## GPU allocation (Cornell Unicorn)
account `sc3379`, partitions **`thickstun,desa`**, 1 GPU per run, `--exclude desa-compute-01`
(RTX 2080 Ti = Turing, no bf16, OOMs at seq 1024). Eligible bf16 GPUs: RTX 6000 Ada
(thickstun-compute-01), A6000 (kuleshov-compute-02), A5000 (kuleshov-compute-03).
`cpus=8, mem=48G, time=24h`, `--requeue` + checkpoint-resume. Submitted from the Unicorn
login node: `cd experiments/exp_tinystories_small && python sweep.py`.

## Expected wall-clock
~1–2 days per run on A5000/A6000 (faster on 6000 Ada). Resumable: `train.py` checkpoints
every 1000 steps to `checkpoints/ckpt.pt` and `utils.Initialization` auto-resumes, so a
timeout / preemption just needs `python sweep.py` again.

## Data
`data/tinystories/{train.bin,val.bin}` (GPT-2-BPE tokenized TinyStories) — rsync'd from the
ARC checkout; regenerate with `python data/tinystories/prepare.py` if missing.

## Outputs (per run under `experiments/exp_tinystories_small/{gpt,ngpt}/`)
`checkpoints/ckpt.pt` · `eval/ppl.json` (`iter, train/nll, val/nll, val/ppl, val/bpd`) ·
`stat` (per-eval history) · `.hydra/config.yaml` · `finished`. Logs in `logs/{run}_%j.log`.
Summarized in `RESULTS.md` once both runs finish.

## Run
```bash
cd experiments/exp_tinystories_small
python sweep.py                 # submit both runs to thickstun,desa
python sweep.py --dry-run       # inspect the SLURM job scripts
python sweep.py --only ngpt     # (re)submit a single run
```
Idempotent: skips a run whose `finished` marker exists or whose job is already in `squeue`.
