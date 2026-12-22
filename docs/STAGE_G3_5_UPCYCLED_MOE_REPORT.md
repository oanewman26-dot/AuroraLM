# Stage G3.5 Dense-to-MoE Sparse Upcycling routing ablation report (`aurora-state-171-effective/v4`)

Date: 2026-12-22  
Status: completed 3-seed GPU upcycled Sparse-MoE (`MOE_PILOT`, `32,199,944` parameters, `8` SwiGLU experts, Top-2 causal dispatch) replication initialised from the converged Stage G1 dense checkpoint (`gpu_base_v4_pilot/step_00005000.pt`, `val_ppl = 77.67`) via `--upcycle-dense-to-moe`, comparing token-only routing (`--state-prior-scale 0.0`) against receipt-gated state-prior routing (`--state-prior-scale 0.15`).  
Machine-readable summary: [docs/benchmarks/stage_g3_5_upcycled_moe_results.json](benchmarks/stage_g3_5_upcycled_moe_results.json).  
Preceding ablations: [STAGE_G2_ABLATION_REPORT.md](STAGE_G2_ABLATION_REPORT.md) (pretrained dense `PILOT`) and [STAGE_G3_MOE_ABLATION_REPORT.md](STAGE_G3_MOE_ABLATION_REPORT.md) (from-scratch `MOE_PILOT`).

## 1. Executive summary

In Stage G3 ([STAGE_G3_MOE_ABLATION_REPORT.md](STAGE_G3_MOE_ABLATION_REPORT.md)), training `MOE_PILOT` (`32.2M` parameters) from random initialisation for `6,000` steps forced each expert (`2/8` active per token) to spend its `~24.6M` token budget learning basic syntax (`general val_ppl ~159.8`, `correct_state = 2.2235`), trailing pretrained dense `PILOT` (`general val_ppl = 76.94`, `correct_state = 2.1241`).

Stage G3.5 wired function-preserving sparse upcycling (`AuroraLM.upcycle_from_dense_state_dict_` and `auroralm.train --init-from ... --upcycle-dense-to-moe`) so all `8` SwiGLU experts in every block start as exact clones of the converged Stage G1 dense checkpoint (`step_00005000.pt`, SHA-256 `e519c9235a2abae026aa20895c6e18bbd015e80d719bc448ca2682f93c8a5fed`), preserving identical step-0 logits while freshly seeded `MoERouter.token_router` (`std=0.02`) and `StateEncoder.routing_head` (`std=0.01`) break expert symmetry automatically on step `1`.

All six runs (`3` seeds x `2` arms x `4,000` steps = `24,000` optimiser steps at `16,384` tok/step) executed on Google Colab Pro (`NVIDIA Tesla T4`, `16 GB` VRAM, Turing `sm_75`, CUDA `13.0`, native `float16` + `GradScaler`) pinned to the exact `407`-log / `19,649`-turn v4 stateful split (`3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a`), `--state-mix-ratio 0.30`, `--state-conditioning-dropout 0.30`, and `--full-eval-on-checkpoint` across all `1,327` validation turns (`22,783` supervised tokens) and `2,017` general validation blocks.

**Outcome: sparse upcycling lowered stateful `correct_state` loss by `-0.201` nats (`-18.2%` ppl) versus from-scratch MoE and by `-0.102` nats (`-9.7%` ppl) versus pretrained dense `PILOT` while preserving general fluency (`val_ppl 77.38`) and widening turn-specific `correct_state < shuffled_state` separation by `+73%` (`-0.0147` vs `-0.0085` nats across `6/6` runs); however, additive sequence-uniform `state_prior_scale=0.15` showed no advantage over `0.0` (`+0.000422` nats mean on `correct_state`, `1/3` seeds).**

| Seed | Arm (`state_prior_scale`) | **`correct_state` (`ppl`)** | `shuffled_state` (`ppl`) | `no_state` (`ppl`) | **`correct - shuffled` (nats)** | `correct - no_state` (nats) | Head-to-Head `0.15 - 0.0` (`correct`) | General `val_ppl` | Mean Router Entropy (`max 2.079`) | Expert Load Share (`min`–`max`, `CV`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `20260728` | `0.0` (U0) | `2.024771` (`7.574`) | `2.039142` (`7.684`) | `2.024954` (`7.576`) | **`-0.014371`** | `-0.000183` | — | `77.39` | `2.0657` | `9.0% – 15.3%` (`CV 0.115`) |
| `20260728` | `0.15` (U1) | **`2.022441` (`7.557`)** | `2.037573` (`7.672`) | `2.023339` (`7.564`) | **`-0.015133`** | `-0.000899` | **`-0.002331`** | **`77.36`** | `2.0658` | `7.8% – 15.7%` (`CV 0.123`) |
| `20260729` | `0.0` (U0) | **`2.018140` (`7.524`)** | `2.033604` (`7.642`) | `2.017614` (`7.520`) | **`-0.015464`** | `+0.000526` | — | `77.49` | `2.0655` | `8.6% – 15.8%` (`CV 0.104`) |
| `20260729` | `0.15` (U1) | `2.019515` (`7.535`) | `2.033964` (`7.644`) | `2.019274` (`7.533`) | **`-0.014450`** | `+0.000241` | `+0.001375` | **`77.41`** | `2.0655` | `10.0% – 15.0%` (`CV 0.093`) |
| `20260730` | `0.0` (U0) | **`2.023139` (`7.562`)** | `2.037419` (`7.671`) | `2.021445` (`7.549`) | **`-0.014280`** | `+0.001694` | — | `77.41` | `2.0658` | `7.2% – 15.2%` (`CV 0.105`) |
| `20260730` | `0.15` (U1) | `2.025362` (`7.579`) | `2.037611` (`7.672`) | `2.023926` (`7.568`) | **`-0.012249`** | `+0.001436` | `+0.002223` | **`77.37`** | `2.0658` | `7.1% – 15.4%` (`CV 0.117`) |
| **3-Seed Mean** | **`0.0` (U0)** | **`2.022017` (`7.554`)** | `2.036722` (`7.665`) | `2.021338` (`7.548`) | **`-0.014705`** | `+0.000679` | — | `77.43` | `2.0657` | **`0` collapsed layers** |
| **3-Seed Mean** | **`0.15` (U1)** | `2.022439` (`7.557`) | `2.036383` (`7.663`) | `2.022179` (`7.555`) | **`-0.013944`** | `+0.000259` | `+0.000422` (`1/3`) | **`77.38`** | `2.0657` | **`0` collapsed layers** |

### Cross-stage comparison on the pinned `1,327`-turn v4 validation split

| Stage & Model | Parameters | Initialisation | Steps | 3-Seed Mean `correct_state` (`ppl`) | 3-Seed Mean `correct - shuffled` | General `val_ppl` |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Stage G2 — Dense `CONTROL_PILOT`** | `8,350,976` | `step_00005000.pt` | `4,000` | `2.133400` (`8.444`) | `0.000000` | `83.03` |
| **Stage G2 — Dense `PILOT`** | `9,994,960` | `step_00005000.pt` | `4,000` | `2.124080` (`8.365`) | `-0.008478` | **`76.94`** |
| **Stage G3 — Scratch `MOE_PILOT` (`prior=0.0`)** | `32,199,944` | Random seed | `6,000` | `2.223778` (`9.242`) | `-0.008344` | `159.90` |
| **Stage G3 — Scratch `MOE_PILOT` (`prior=0.15`)** | `32,199,944` | Random seed | `6,000` | `2.223483` (`9.239`) | `-0.007427` | `159.77` |
| **Stage G3.5 — Upcycled `MOE_PILOT` (`prior=0.0`)** | `32,199,944` | Upcycled `step_00005000.pt` | `4,000` | **`2.022017` (`7.554`)** | **`-0.014705`** | `77.43` |
| **Stage G3.5 — Upcycled `MOE_PILOT` (`prior=0.15`)** | `32,199,944` | Upcycled `step_00005000.pt` | `4,000` | `2.022439` (`7.557`) | `-0.013944` | `77.38` |

## 2. Four scientific findings

1. **Function-preserving sparse upcycling unlocks Sparse-MoE capacity without sacrificing general language fluency:**
   - Starting from `step_00005000.pt` (`val_ppl 77.67`) instead of random weights reduced `MOE_PILOT` `correct_state` validation log-perplexity by **`-0.2018` nats** (`prior=0.0`) and **`-0.2010` nats** (`prior=0.15`) relative to Stage G3's `6,000`-step from-scratch MoE runs (`9.239` → **`7.554` ppl**, an **18.2% relative perplexity reduction** in `33%` fewer steps), while cutting general validation perplexity more than in half (`159.8` → **`77.38`–`77.43`**).
   - Under identical `4,000`-step schedules, seeds, and hyperparameters from the exact same `step_00005000.pt` checkpoint, upcycled `MOE_PILOT` outperformed dense `PILOT` on `correct_state` by **`-0.1021` nats** (`8.365` → **`7.554` ppl**, **-9.7%**) across all `3/3` seeds.

2. **Turn-specific emotional alignment (`correct_state < shuffled_state`) widened by `+73%` over dense `PILOT`, with automatic step-1 symmetry breaking and zero router collapse:**
   - Across all `6/6` upcycled runs, aligned `correct_state` beat deranged `shuffled_state` by `-0.0122` to `-0.0155` nats (3-seed mean **`-0.014705` nats** on `prior=0.0` and **`-0.013944` nats** on `prior=0.15`), roughly `1.73x` dense Stage G2's `-0.008478`-nat separation.
   - Freshly seeded `MoERouter.token_router` weights broke expert symmetry cleanly on step `1` without adding Gaussian noise to cloned SwiGLU weights: `expert_load_cv` settled organically from `1.37–1.55` at step `1` to **`0.093–0.123`** at step `4,000`, with `0` collapsed layers across all `36` MoE blocks (`mean_router_entropy` `2.0655–2.0658` vs `ln(8) = 2.0794`, expert dispatch shares `7.1%–15.8%`).

3. **Additive sequence-uniform `state_prior_scale=0.15` is null relative to `0.0` (`+0.000422` nats on `correct_state`), explained directly by pre-router AdaLN conditioning:**
   - Head-to-head on `correct_state`, `prior=0.15` beat `prior=0.0` on seed `20260728` (`-0.002331` nats) while `prior=0.0` beat `prior=0.15` on seeds `20260729` (`+0.001375` nats) and `20260730` (`+0.002223` nats), yielding a null 3-seed mean of **`+0.000422` nats** (while general validation loss slightly favoured `prior=0.15` on `3/3` seeds by `-0.000600` nats).
   - Mechanistically, in `TransformerBlock.forward` (`src/auroralm/transformer_block.py`), `self.ffn_cond(normed, aurora_state)` modulates hidden states with `state_latent` **before** `SparseMoE.router(normed, routing_prior)` executes. Consequently, even when `state_prior_scale == 0.0`, `MoERouter.token_router(normed)` already routes on token-by-state-modulated representations, rendering an additional sequence-constant logit shift `tanh(routing_prior) * 0.15` redundant when all `8` experts begin as identical dense clones under `aux_loss_weight = 0.01`.

4. **Multi-epoch `no_state` catch-up past step `3,000` on the `13,826`-turn stateful train split:**
   - Through step `3,000`, `correct_state < no_state < shuffled_state` held across all **`6/6` runs** (at step `2,500`, `correct - no_state` averaged `-0.0098` nats and `correct - shuffled_state` averaged `-0.0151` nats).
   - Between steps `3,000` and `4,000` (~10 passes over the `13,826` training turns with `30%` whole-example conditioning dropout), the `32.2M`-parameter MoE model memorised unconditioned (`aurora_state=None`) turn continuations closely enough for `no_state` to tie `correct_state` (`+0.00026` to `+0.00068` nats 3-seed mean; `correct < no_state` held at step `4,000` on seed `20260728`, while `no_state` edged ahead by `+0.00024` to `+0.00169` nats on seeds `20260729` and `20260730`), whereas `shuffled_state` incurred a sharp `+0.014`-nat penalty on all `6/6` runs because mismatched emotional states actively steer the AdaLN-modulated expert pathways in the wrong direction.

## 3. Training dynamics (`step 1` → `4,000`, 3-seed trajectories)

Representative trajectory for Seed `20260728` (`prior=0.0` vs `prior=0.15`; full per-seed milestones for all 6 runs are recorded in [stage_g3_5_upcycled_moe_results.json](benchmarks/stage_g3_5_upcycled_moe_results.json)):

| Step | `prior=0.0` (`correct` / `shuffled` / `no`) | `prior=0.15` (`correct` / `shuffled` / `no`) | General `val_ppl` (`0.0` / `0.15`) | Expert Load `CV` (`0.0` / `0.15`) |
| ---: | --- | --- | --- | --- |
| `1` *(20-batch slice)* | `4.6547` / `4.6547` / `4.6547` | `4.6547` / `4.6547` / `4.6547` | `73.05` / `73.05` | `1.548` / `1.550` |
| `250` *(full split)* | `2.6298` / `2.6298` / `2.6383` | `2.6316` / `2.6318` / `2.6399` | `78.65` / `78.68` | `0.292` / `0.281` |
| `1000` | `2.2442` / `2.2468` / `2.2520` | `2.2462` / `2.2469` / `2.2541` | `77.91` / `77.94` | `0.266` / `0.264` |
| `1500` | `2.1418` / `2.1546` / `2.1552` | `2.1401` / `2.1534` / `2.1533` | `77.21` / `77.24` | `0.235` / `0.228` |
| `2500` | `2.0564` / `2.0708` / `2.0657` | `2.0567` / `2.0714` / `2.0656` | `76.64` / `76.64` | `0.178` / `0.152` |
| `3000` | `2.0363` / `2.0502` / `2.0442` | `2.0364` / `2.0501` / `2.0447` | `77.11` / `77.14` | `0.170` / `0.145` |
| `4000` | **`2.0248`** / `2.0391` / `2.0250` | **`2.0224`** / `2.0376` / `2.0233` | `77.39` / **`77.36`** | `0.115` / `0.123` |

## 4. Verified checkpoint & receipt provenance

All six runs verified `"initialization": {"kind": "dense_to_moe_upcycle", "source_file": "step_00005000.pt", "source_sha256": "e519c9235a2abae026aa20895c6e18bbd015e80d719bc448ca2682f93c8a5fed", "source_completed_steps": 5000, "target_num_experts": 8}` and readiness report `d72cf3279f637981c308219bbabcb1df741373d9e1e4aeb54250c00aa8f89b6a`:

| Seed | Run / Arm | Step-4000 Checkpoint SHA-256 | Authorising Stage G2 `dense_ablation_receipt` SHA-256 |
| --- | --- | --- | --- |
| `20260728` | `gpu_moe_upcycled_v4_prior0_s20260728` | `87658bd66a81f11bdebb344d9a024ab5177bdf55349227631ec90590c0eaea9d` | n/a (`state_prior_scale=0.0`) |
| `20260728` | `gpu_moe_upcycled_v4_prior015_s20260728` | `9031e78597b3dac771f5a87a2249a4ce757bf7d4a8ec39c8f0cf271753966207` | `b111ee68d22cfa25bd35d68e8c6909139b68db465982a968cea5a87d935eb810` |
| `20260729` | `gpu_moe_upcycled_v4_prior0_s20260729` | `76a498c88c16af53f366f4faa2dac6745bb8d3c07a403f37d167805ce165e4fa` | n/a (`state_prior_scale=0.0`) |
| `20260729` | `gpu_moe_upcycled_v4_prior015_s20260729` | `502a5eb52dac8fed870625f9762a821a706f5b32d9cc08b841e024bb76e3a211` | `bac4c1b199cbab776962c14c86d566a3787b8ac3aec00111c1974fd885f669f6` |
| `20260730` | `gpu_moe_upcycled_v4_prior0_s20260730` | `32675480acd87a2e1f87ea003c5d654688f2edc73b40bf5a5a5d5e0d9084476f` | n/a (`state_prior_scale=0.0`) |
| `20260730` | `gpu_moe_upcycled_v4_prior015_s20260730` | `70db2f954ccbf13ec4f1924c8804c12e1288ef3dfa6f2043cd3540bf0c14de08` | `b98fc29a06ca4e9487bc55fc14c223d02e417556f34205674b50806224fa3b18` |

## 5. Stage G4 gate status & Phase 2 priority

- **Sparse upcycling validated as the default MoE path:** Upcycled `MOE_PILOT` (`state_prior_scale=0.0`) delivers a replicated `-0.102`-nat improvement over dense `PILOT` and a `-0.0147`-nat `correct_state < shuffled_state` margin without requiring a separate additive `state_prior_scale > 0` bias on top of pre-router AdaLN conditioning.
- **Immediate blocker before Stage G4 (`SMALL`, `~124M` parameters, `ctx=2048`):** Stages G1–G3.5 all trained against the `9.8M`-token general text slice (`0` Python-Edu code tokens) under `--allow-not-ready-gate1`. Expanding the general corpus to `250M` tokens (`175M` FineWeb-Edu + `50M` Cosmopedia-v2 + `25M` indentation-preserving Python-Edu) while keeping `stateful_turns.jsonl` (`3e596e5a...`) pinned is required to eliminate post-step-5000 general overfitting and clear Readiness Gate 1 (`>= 2.5`) strictly without override.
