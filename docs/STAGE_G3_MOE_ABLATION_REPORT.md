# Stage G3 Sparse-MoE state-prior routing ablation report (`aurora-state-171-effective/v4`)

Date: 2026-12-17  
Status: completed 3-seed GPU Sparse-MoE (`MOE_PILOT`, `32,199,944` parameters, `8` SwiGLU experts, Top-2 routing) replication comparing token-only routing (`--state-prior-scale 0.0`) against state-prior-biased routing (`--state-prior-scale 0.15`), gated on the passing Stage G2 dense ablation receipts ([STAGE_G2_ABLATION_REPORT.md](STAGE_G2_ABLATION_REPORT.md)).  
Machine-readable summary: [docs/benchmarks/stage_g3_moe_ablation_results.json](benchmarks/stage_g3_moe_ablation_results.json).

## 1. Executive summary

Stage G3 tested whether allowing Aurora's `171`-dimensional effective emotional state (+`11` cognitive regulators) to apply a bounded additive prior (`tanh(state_prior) * 0.15`) to each transformer block's `8`-expert Top-2 router improves held-out next-token prediction or routing health relative to an identical `MOE_PILOT` control with `--state-prior-scale 0.0` (where state still drives block-level AdaLN conditioning, but expert selection is strictly token-only).

All six runs (`3` seeds x `2` arms x `6,000` steps = `36,000` optimiser steps at `16,384` tok/step) were trained from identical per-seed random initialisations on Google Colab Pro (`NVIDIA Tesla T4`, `16 GB` VRAM, Turing `sm_75`, CUDA `13.0`, native `float16` + `GradScaler`, `--state-mix-ratio 0.30`, `--state-conditioning-dropout 0.30`, `--full-eval-on-checkpoint` across all `1,327` validation stateful turns and `2,017` general validation blocks).

**Outcome: stable 8-expert specialisation (`0` router collapse across all 6 runs), `correct_state < shuffled_state` replicated on `6/6` Sparse-MoE models, and a directionally consistent (`3/3` seeds) but practically negligible head-to-head routing advantage (`mean -0.000296` nats) under from-scratch training.**

| Seed | Arm (`state_prior_scale`) | `correct_state` (`ppl`) | `shuffled_state` (`ppl`) | `no_state` (`ppl`) | `correct - shuffled` (nats) | Head-to-Head `0.15 - 0.0` (`correct_state`) | Mean Router Entropy (`max 2.079`) | Expert Load Share (`min`–`max`, uniform `12.5%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `20260728` | `0.0` (token-only) | `2.221194` (`9.218`) | `2.231946` (`9.318`) | `2.222387` (`9.229`) | **`-0.010752`** | — | `1.9675` | `8.0% – 18.6%` (`CV 0.103`) |
| `20260728` | `0.15` (state-routed) | **`2.220932` (`9.216`)** | `2.227738` (`9.279`) | `2.225194` (`9.255`) | **`-0.006806`** | **`-0.000262`** | `1.9704` | `8.9% – 18.3%` (`CV 0.104`) |
| `20260729` | `0.0` (token-only) | `2.223647` (`9.241`) | `2.233883` (`9.336`) | `2.222276` (`9.228`) | **`-0.010237`** | — | `1.9779` | `9.1% – 16.9%` (`CV 0.123`) |
| `20260729` | `0.15` (state-routed) | **`2.223349` (`9.238`)** | `2.235137` (`9.348`) | `2.222792` (`9.233`) | **`-0.011788`** | **`-0.000298`** | `1.9788` | `8.0% – 18.7%` (`CV 0.126`) |
| `20260730` | `0.0` (token-only) | `2.226494` (`9.267`) | `2.230538` (`9.305`) | `2.225759` (`9.261`) | **`-0.004044`** | — | `1.9632` | `9.9% – 19.1%` (`CV 0.099`) |
| `20260730` | `0.15` (state-routed) | **`2.226166` (`9.264`)** | `2.229852` (`9.298`) | `2.222783` (`9.233`) | **`-0.003686`** | **`-0.000328`** | `1.9674` | `8.8% – 16.7%` (`CV 0.099`) |
| **3-Seed Mean** | **`0.0` vs `0.15`** | `2.223778` → **`2.223483`** | `2.232123` → `2.230909` | `2.223474` → `2.223590` | `-0.008344` / **`-0.007427`** | **`-0.000296` (`3/3`)** | `1.9695` → **`1.9722`** | **`0` collapsed layers** |

## 2. Three scientific findings

1. **Causal Top-2 routing and auxiliary regularisation (`aux_loss_weight=0.01`, `router_z_loss_weight=0.001`) prevented router collapse across all 36 MoE layers (`6` runs x `6` blocks):**
   - Across all six `step_00006000.pt` checkpoints, `mean_router_entropy` converged to `1.963`–`1.979` nats (versus `ln(8) = 2.0794` uniform maximum), `min_layer_router_entropy` remained `>= 1.791` in every layer, and expert dispatch shares stayed tightly bounded between `8.0%` and `19.1%` (`expert_load_cv` `0.099`–`0.126`).
   - Enabling `--state-prior-scale 0.15` slightly *increased* both `mean_router_entropy` (`1.9695` → `1.9722`) and `min_layer_router_entropy` (`1.8159` → `1.8229`) on `3/3` seeds without introducing load imbalance.

2. **Turn-specific emotional state alignment (`correct_state < shuffled_state`) generalises to Sparse-MoE (`6/6` runs):**
   - Even when training `32.2M` parameters from scratch, `correct_state` beat `shuffled_state` on every single run (`-0.0037` to `-0.0118` nats across `1,327` validation turns), confirming that `StateEncoder` + block AdaLN conditioning continues to extract turn-specific emotion information inside a sparse expert backbone.

3. **Why from-scratch `MOE_PILOT` (`val_log_ppl ~2.223`, general `val_ppl ~159.8`) trails pretrained dense `PILOT` (`val_log_ppl ~2.124`, general `val_ppl ~76.9`) — and why `state_prior_scale=0.15` yielded only `-0.0003` nats:**
   - Stage G2 initialised dense `PILOT` (`10.0M` params) from the converged Stage G1 base checkpoint (`step_00005000.pt`, `val_ppl 77.67`).
   - By contrast, Stage G3 trained `MOE_PILOT` (`32.2M` params — `3.2x` larger across `8` experts per block) **from random initialisation** for `6,000` steps at `max_lr = 1.5e-4` (`98.3M` total token steps). Because each token activates only `2/8` experts, each expert received ~`24.6M` token steps from scratch — spending its capacity learning foundational syntax (`general val_ppl ~159.8`) rather than semantic domain specialisation that a state routing prior can exploit. Furthermore, between steps `5,000` and `6,000` on seeds `20260729` and `20260730`, `no_state` caught up to `correct_state` (`+0.0006` to `+0.0034` nats) as the unpretrained `32.2M` backbone began overfitting the `9.8M`-token general text slice.

## 3. Verified checkpoint & receipt provenance

| Seed | Arm | Step-6000 Checkpoint SHA-256 | Authorising Stage G2 `dense_ablation_receipt` SHA-256 |
| --- | --- | --- | --- |
| `20260728` | `gpu_moe_v4_prior0_s20260728` | `04d2def2e3eba7f389a6b80014d55d09e0df621aa8586ff289bf154959635e24` | n/a (`state_prior_scale=0.0`) |
| `20260728` | `gpu_moe_v4_prior015_s20260728` | `03bcf7fb1f69e38a33c3a3c73dd88fbea214e327e364785527a3eb52e248cc69` | `b111ee68d22cfa25bd35d68e8c6909139b68db465982a968cea5a87d935eb810` |
| `20260729` | `gpu_moe_v4_prior0_s20260729` | `d00bff7902b53c52f392b583a39e7955f13b9375245eb41da450e4b0154f35ca` | n/a (`state_prior_scale=0.0`) |
| `20260729` | `gpu_moe_v4_prior015_s20260729` | `0999872a90ef8a556f768c99d4f99badca25d32bdc801629d49f10dfdc129a72` | `bac4c1b199cbab776962c14c86d566a3787b8ac3aec00111c1974fd885f669f6` |
| `20260730` | `gpu_moe_v4_prior0_s20260730` | `b60f2950c639c4c0dd2d1ba0b3921b7001e6dd785609a430c73c7da7a36d70a5` | n/a (`state_prior_scale=0.0`) |
| `20260730` | `gpu_moe_v4_prior015_s20260730` | `eabca9e4b0f47de91b4742be7ad52c5cd1be99b091d5df41ab894607d8e391a8` | `b98fc29a06ca4e9487bc55fc14c223d02e417556f34205674b50806224fa3b18` |

## 4. Stage G4 scale-up gate decision & recommended next steps

Per [GPU_TRAINING_SCHEDULE.md](GPU_TRAINING_SCHEDULE.md) Section 8, scaling up to Stage G4 (`SMALL`, `~124M` parameters, `ctx=2048`) requires **both** a Gate 1 `PASS` (`>= 2.5` semantic scorecard without `--allow-not-ready-gate1`) and a clear, non-trivial Sparse-MoE state-prior routing gain. While `--state-prior-scale 0.15` improved `correct_state` on `3/3` seeds (`-0.000296` nats mean), that from-scratch margin is too small to justify `124M`-parameter compute yet.

Two high-leverage steps precede Stage G4:

1. **Sparse Upcycling (`ExpertPool.copy_dense_weights_`):** Wire dense-to-MoE checkpoint upcycling into `auroralm.train --init-from` so `MOE_PILOT` clones the converged Stage G1 dense `SwiGLU` weights into all `8` experts at step `0` (starting at `val_ppl ~77.7` instead of random `~9,700`) before learning expert specialisation and state-prior routing.
2. **Full `250M`-Token General + Python-Edu Corpus Build (Stage G0 expansion):** Replace the `9.8M`-token general text slice with the `250M`-token FineWeb-Edu + Cosmopedia-v2 + Python-Edu mixture (keeping the exact `407`-log / `19,649`-turn v4 stateful split pinned) to eliminate post-step-5000 general overfitting and clear Gate 1 (`>= 2.5`) without override.
