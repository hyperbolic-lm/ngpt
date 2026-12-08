# exp_tinystories_small — Results: GPT vs nGPT

Both runs completed **30,000 steps** on TinyStories (GPT-2 BPE, ctx 1024), `model=small`
(12L / 12H / 768d), global batch 512, lr 3e-3 cosine→0, bf16, AdamW β=(0.9,0.95),
grad-clip 1.0, eval every 1000 steps. Trained on Cornell Unicorn (`desa`,
kuleshov-compute-03, 4× A5000 per run).

## Final metrics @ 30k steps

| Metric | GPT | nGPT | Δ (nGPT − GPT) |
|---|---|---|---|
| train NLL | 0.761 | **0.734** | −0.027 |
| **val NLL** | 1.151 | **1.031** | **−0.120** |
| **val perplexity** | 3.162 | **2.805** | **−11.3 %** |
| val bits/dim | 1.661 | **1.488** | −0.173 |
| best val NLL (any step) | 1.122 @ 10k | **1.031 @ 30k** | — |
| train–val gap | 0.390 | **0.297** | nGPT tighter |

## Key findings
1. **nGPT wins on validation, decisively** — final val NLL 1.031 vs 1.151 (perplexity
   **2.805 vs 3.162, ≈ 11 % lower**). nGPT ≤ GPT on val from step **~14k** onward, and the
   margin widens monotonically to the end (+0.02 → +0.12 NLL).
2. **nGPT also wins final train loss** (0.734 vs 0.761): it fits slower early but overtakes
   GPT on *both* train and val by 30k.
3. **GPT overfits; nGPT does not.** GPT's val bottoms at 1.122 (step 10k) then **degrades to
   1.151** by 30k while its train loss keeps falling — classic overfitting (gap 0.39).
   nGPT's val decreases **monotonically** (best = final), gap only 0.30.
4. Even GPT's **best-ever** val (1.122 @10k) is worse than nGPT's **final** (1.031).
5. Early (steps 3k–13k) GPT had the lower val loss; nGPT starts slower, crosses over at
   ~step 14k, and pulls away.

## Conclusion
On TinyStories at GPT-2-small scale, **nGPT (hypersphere-normalized transformer) generalizes
substantially better than the GPT baseline** — ~11 % lower validation perplexity at 30k and
no overfitting — consistent with the nGPT paper (Loshchilov et al., ICLR 2025). GPT's lower
*early* training loss reflects overfitting, not better learning. Caveat: single seed, small
model, one dataset; the trend is clean but not seed-averaged.

## Loss curves
![GPT vs nGPT loss](loss_final.png) — train (log-y) and validation loss vs step.

## Run details
- **GPT**: jobs `765839` (0→24k) + `778597` (24k→30k) — split by a 24h wall-clock timeout,
  resumed from checkpoint (`--time` default was too short; refixed to 60h for ngpt).
- **nGPT**: jobs `765840` (0→14k) + `778600` (14k→30k).
- Throughput: ~3.5 s/iter (GPT) / ~6 s/iter (nGPT) on 4× A5000 — nGPT slower per step due to
  per-step weight-matrix normalization onto the hypersphere.
- **wandb** (`syctw/exp_tinystories_small`), split by the resume:
  GPT `sg1xv7wy` (0→24k) + `ygrnd9n8` (24k→30k); nGPT `cmx8v3pr` (0→14k) + `494zwhff` (14k→30k).
- Outputs per run: `experiments/exp_tinystories_small/{gpt,ngpt}/{checkpoints/ckpt.pt, eval/ppl.json, stat, finished}`.
