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
