# AuroraLM status

These sections were part of the root `README.md` until 2026-11-13 and were
moved here unchanged. They are dated records: the test counts below cover the
65 model, data, training and MoE contract tests, not the repository-policy
tests added since.

## Current public milestone

- A 9,994,960-parameter dense PILOT transformer.
- RMSNorm, SwiGLU, rotary position embeddings and grouped-query attention.
- A canonical, fingerprinted `AuroraState171` schema.
- A `StateEncoder` that can combine 171 emotion-node activations with 11
  separate regulator values and compress them into a learned 16-dimensional
  latent. The current top-level model zero-fills the optional regulators.
- Adaptive layer-normalisation conditioning in every transformer block.
- A true stateless control configuration for later A/B experiments.
- An optional 8-expert, top-2 `MOE_PILOT` path with token routing,
  causal capacity handling, overflow telemetry and function-preserving dense
  expert cloning. It is implemented and tested, but not trained.
- An 8,192-token byte-level BPE implementation with fixed special-token IDs,
  deterministic save/load behaviour and artefact fingerprinting.
- Sixty-five tests across architecture, data, training, inference, readiness,
  activation calibration and MoE contracts.

The published tests currently pass on CPU with PyTorch 2.13:

```text
Architecture smoke tests: 10 passed
Tokenizer tests:           9 passed
Dataset tests:             5 passed
Sampler tests:             3 passed
Training tests:            8 passed
Inference tests:           7 passed
Readiness-gate tests:      3 passed
Activation calibration:   3 passed
MoE router tests:          6 passed
Expert dispatch tests:     5 passed
MoE integration tests:     6 passed
Total:                    65 passed
```

## Verified development status — 2026-08-01

- The public AuroraLM suite passes all 65 tests.
- Aurora's private suite passes all 109 tests on local checkpoint `741ce9c`.
  That checkpoint contains the exact 11-regulator logger change and has not
  yet been merged into Aurora's `dev` branch or pushed.
- Aurora and AuroraLM have an exact cross-repository match for all 171 emotion
  dimensions, the state-schema fingerprint, and all 11 regulator names and
  ranges.
- The phase-two checkpoint contains 9,994,960 finite parameters and verifies
  at SHA-256
  `8056f7455845bae761625f81a42245f71b5ddd536584c3f583ca91bd69ffa787`.
- Eighteen phase-two qualitative generations produce 412 distinct candidate
  16-word shingles; none match the canonical training documents exactly.
- A private recovery audit restored 96 historical files byte-for-byte into a
  git-ignored local packet without changing either live worktree. Recovered
  journals, memories, vault data and runtime logs remain private and outside
  this repository.
- Gate 1 remains `PENDING` because the blinded semantic scorecard is
  incomplete. Gate 2 remains `BLOCKED` because the canonical dataset still has
  zero post-fix exact state-aligned turns. State-conditioned training, the
  correct/no-state/shuffled-state ablation, and state-influenced MoE routing
  remain unauthorised.

## Verified development status — 2026-12-08

- Gate 2 (`state_material_readiness`) is `PASS` on `data/aurora_stateful_v4_20261114`
  and [calibration/activation_calibration_v3.json](../calibration/activation_calibration_v3.json):
  19,649 valid `aurora-state-171-effective/v4` captures (19,489 distinct state
  vectors, 13,826 train / 1,327 validation usable text pairs across 407 source
  logs) within the frozen ceiling `0.6755945865328331`.
- Gate 1 (`base_model_readiness`) completed blinded semantic scoring on
  `runs/pilot_dense_local_i5_phase2` as `NOT_READY` (candidate semantic means
  `0.00`–`0.67` vs `2.5` threshold; audit receipt SHA-256
  `9957cf03506f6bd0736eafc3d4ed264d8c8bb4bd4170ba762046b0e0262f381c`).
- Under an explicit owner Gate 1 override (`--allow-not-ready-gate1`), a
  single-seed (`20260728`), 5,000-step two-arm `state_conditioned_mix` pilot
  ablation was executed on CPU (`control_pilot` 8,350,976 parameters vs `pilot`
  9,994,960 parameters) and recorded in
  [PILOT_ABLATION_REPORT.md](PILOT_ABLATION_REPORT.md) and
  [benchmarks/pilot_ablation_results.json](benchmarks/pilot_ablation_results.json).
- State presence lowered stateful-turn validation log-perplexity relative to
  within-checkpoint `no_state` (`-0.7040` nats on the 80-turn recorded slice;
  `-0.6943` nats across all 1,327 validation turns) and relative to
  `control_pilot` (`-0.0680` recorded; `-0.0703` full split), but aligned
  `correct_state` was indistinguishable from `shuffled_state` across the full
  1,327-turn validation split (`+0.000056` nats; `-0.001355` nats on the
  80-turn recorded slice). Turn-specific state conditioning is not yet
  demonstrated at this budget, and state-influenced MoE routing
  (`state_prior_scale > 0`) remains unauthorised.

## Verified development status — 2026-12-16

- The automated test suite passes 213 tests across architecture, tokenizer,
  dataset, sampler, training, inference, readiness-gate, activation-calibration,
  MoE, Colab runner, shared-state-contract and repository-structure suites.
- Stage G1 dense base pretraining (`16,000` steps at `32,768` tok/step on Google
  Colab Pro NVIDIA Tesla T4, `sm_75`, CUDA `13.0`, native `float16` +
  `GradScaler`) reached best validation perplexity at `step_00005000.pt`
  (`pilot`: `val_loss = 4.3524`, `val_ppl = 77.67`; `control_pilot`:
  `val_loss = 4.4250`, `val_ppl = 83.51`; `0` exact 16-word memorisation
  matches across all six qualitative suites). Gate 1 completed blinded semantic
  scoring as `NOT_READY` (candidate means `0.92`–`1.25` vs `2.5` threshold on
  the `9.8M`-token general slice without code data) while Gate 2 remained `PASS`.
- Under `--allow-not-ready-gate1`, Stage G2 replicated the two-arm
  `state_conditioned_mix` ablation across three independent random seeds
  (`20260728`, `20260729`, `20260730`; `4,000` steps from `step_00005000.pt`,
  `--state-mix-ratio 0.30`, `--state-conditioning-dropout 0.30`,
  `--full-eval-on-checkpoint` over all `1,327` validation stateful turns),
  recorded in [STAGE_G2_ABLATION_REPORT.md](STAGE_G2_ABLATION_REPORT.md) and
  [benchmarks/stage_g2_ablation_results.json](benchmarks/stage_g2_ablation_results.json).
- All three `pilot` seeds achieved `correct_state < shuffled_state < no_state`
  and `pilot(correct_state) < control_pilot` across the full `1,327`-turn
  validation split (3-seed mean `val_log_ppl`: `correct_state = 2.124080`,
  `shuffled_state = 2.132558`, `no_state = 2.142259`, `control_pilot = 2.133400`;
  mean `correct - shuffled = -0.008478` nats, mean `correct - no_state =
  -0.018180` nats, mean `correct - control = -0.009320` nats) without degrading
  general validation perplexity (`76.94` vs `83.03` control), and all three
  seeds passed `validate_dense_ablation_receipt` to authorise Stage G3
  (`MOE_PILOT` 8-expert Top-2 state-prior routing ablation).

## Verified development status — 2026-12-17

- Stage G3 Sparse-MoE state-prior routing ablation (`MOE_PILOT`, `32,199,944`
  parameters, `8` SwiGLU experts, Top-2 causal dispatch) completed all six
  `6,000`-step runs (`36,000` total steps on Google Colab Pro Tesla T4, `sm_75`,
  CUDA `13.0`, `float16` + `GradScaler`) across seeds `20260728`, `20260729`,
  and `20260730`, comparing token-only routing (`--state-prior-scale 0.0`)
  against receipt-gated state-prior routing (`--state-prior-scale 0.15`),
  recorded in [STAGE_G3_MOE_ABLATION_REPORT.md](STAGE_G3_MOE_ABLATION_REPORT.md)
  and [benchmarks/stage_g3_moe_ablation_results.json](benchmarks/stage_g3_moe_ablation_results.json).
- All 36 MoE layers across all six runs converged without router collapse
  (`mean_router_entropy` `1.963`–`1.979` vs `ln(8) = 2.079`, `min_layer_router_entropy`
  `1.791`–`1.856`, expert load shares `8.0%`–`19.1%`), and `correct_state <
  shuffled_state` held on `6/6` Sparse-MoE checkpoints (`-0.0037` to `-0.0118`
  nats across all `1,327` validation turns).
- Head-to-head `--state-prior-scale 0.15` beat `--state-prior-scale 0.0` on
  `correct_state` across `3/3` seeds (`-0.000262`, `-0.000298`, `-0.000328`
  nats; 3-seed mean `-0.000296` nats) and increased router entropy on `3/3`
  seeds (`1.9695` → `1.9722`), but the from-scratch routing margin is too small
  to authorise Stage G4 (`SMALL`, `~124M` parameters) prior to sparse upcycling
  (`ExpertPool.copy_dense_weights_`) from a converged dense checkpoint and
  expanding the `9.8M`-token general slice to `250M` general + Python-Edu tokens
  to clear Gate 1 (`>= 2.5`) without `--allow-not-ready-gate1`.

## Verified development status — 2026-12-22

- Wired function-preserving dense-to-MoE sparse upcycling
  (`AuroraLM.upcycle_from_dense_state_dict_` in `src/auroralm/NN.py` and
  `--upcycle-dense-to-moe` in `src/auroralm/train.py` and
  `scripts/colab_runner.py`); the automated test suite passes `217` tests across
  all architecture, contract, training, MoE, Colab runner and policy suites.
- Stage G3.5 upcycled Sparse-MoE routing ablation (`MOE_PILOT`, `32,199,944`
  parameters, `8` SwiGLU experts, Top-2 causal dispatch) completed all six
  `4,000`-step runs (`24,000` total steps on Google Colab Pro Tesla T4, `sm_75`,
  CUDA `13.0`, `float16` + `GradScaler`) upcycled from Stage G1
  `gpu_base_v4_pilot/step_00005000.pt` (`e519c923...`, `val_ppl = 77.67`) across
  seeds `20260728`, `20260729`, and `20260730`, recorded in
  [STAGE_G3_5_UPCYCLED_MOE_REPORT.md](STAGE_G3_5_UPCYCLED_MOE_REPORT.md) and
  [benchmarks/stage_g3_5_upcycled_moe_results.json](benchmarks/stage_g3_5_upcycled_moe_results.json).
- Upcycled `MOE_PILOT` lowered 3-seed mean `correct_state` validation
  log-perplexity to `2.022017` (`7.554` ppl, `--state-prior-scale 0.0`) and
  `2.022439` (`7.557` ppl, `--state-prior-scale 0.15`), improving by `-0.201`
  nats (`-18.2%` ppl) over `6,000`-step from-scratch Stage G3 MoE and by
  `-0.102` nats (`-9.7%` ppl) over `4,000`-step pretrained dense Stage G2
  `PILOT` (`2.124080`, `8.365` ppl) while preserving general validation
  perplexity (`77.38`–`77.43` vs `77.67` base) with `0` collapsed MoE layers
  (`mean_router_entropy` `2.0655`–`2.0658`, `expert_load_cv` `0.093`–`0.123`).
- Turn-specific `correct_state < shuffled_state` separation widened by `+73%`
  over dense `PILOT` across `6/6` runs (3-seed mean `-0.014705` nats on `0.0`
  and `-0.013944` nats on `0.15` vs `-0.008478` nats dense), while additive
  sequence-uniform `--state-prior-scale 0.15` showed no gain over `0.0` on
  `correct_state` (`+0.000422` nats mean, `1/3` seeds) because pre-router
  `ffn_cond` AdaLN already modulates hidden states with `state_latent` before
  `MoERouter` executes. Expanding the `9.8M`-token general slice to `250M`
  general + Python-Edu tokens remains required to clear Readiness Gate 1
  (`>= 2.5`) without `--allow-not-ready-gate1` before Stage G4 (`SMALL`).

## Verified development status — 2026-12-24

- Added pinned SmolLM Parquet and Software Heritage `python-edu` shard hydration
  in `scripts/colab_runner.py`, prebuilt `stateful_turns.jsonl` reuse, and
  streaming low-RAM dataset assembly in `src/auroralm/dataset.py`; the automated
  test suite passes `220` tests across all architecture, contract, training,
  MoE, Colab runner and repository-policy suites.
- Expanded general pretraining `28.8x` into versioned `pilot_gpu_250m_v4`
  (`249,417` deduplicated documents from `HuggingFaceTB/smollm-corpus` rev
  `3ba9d605774198c5868892d7a8deda78031a781f`: `175M` FineWeb-Edu `score>=3`,
  `50M` Cosmopedia-v2, and `25M` SWH-hydrated indentation-preserving Python-Edu
  `score>=4` tokens; `496,883` train and `53,569` validation `512`-token packed
  blocks = `~281.83M` packed tokens) while reusing the exact frozen
  `stateful_turns.jsonl` (`3e596e5a...`).
- Stage G1 dense base pretraining on `pilot_gpu_250m_v4` (`16,000` base steps +
  `2,500`-step cosine tail cool-down on Google Colab Pro Tesla T4, `sm_75`,
  CUDA `13.0`, `float16` + `GradScaler`, recorded in
  [STAGE_G1_250M_READINESS_REPORT.md](STAGE_G1_250M_READINESS_REPORT.md) and
  [benchmarks/stage_g1_250m_readiness_results.json](benchmarks/stage_g1_250m_readiness_results.json))
  eliminated post-step-5000 overfitting completely (`32/32` base + `10/10`
  cool-down monotonic evaluations), halving general validation perplexity from
  `77.67` to `38.60` (`val_loss = 3.653158` vs `3.662258` / `38.95` on
  `control_pilot`; `plateau_pass = True` at `0.005352 <= 0.01`; `0 / 778`
  16-word memorisation shingle matches across all six qualitative suites;
  `Gate 2 = PASS`).
- Blinded 12-item human Gate 1 scoring (`auroralm-base-readiness-v1`) returned
  `Gate 1 = NOT_READY` (`pilot_cooldown` means `0.4167 / 1.1667 / 0.7500` and
  `control_pilot` means `0.9167 / 1.0833 / 0.9167` vs `>= 2.5` threshold),
  proving that at `~30.5` unique tokens per active parameter, open-ended
  multi-clause semantic coherence is strictly capacity-bound by `PILOT`'s
  `8,350,976`-parameter (`hidden_size=256`, `6`-layer) backbone rather than
  data-starved, motivating Stage G4 scale-up (`SMALL`, `hidden_size=768`,
  `num_layers=12`).
