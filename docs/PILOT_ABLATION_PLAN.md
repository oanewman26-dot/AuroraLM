# PILOT state-conditioning ablation — corrected execution plan

Status: proposed. This supersedes the earlier draft that described three training
runs and treated `session_logs/` as the state source.

The experiment is a two-arm pilot with a within-checkpoint shuffled-state
control, not a three-model training sweep. It is blocked until the two-gate
readiness audit passes.

## 1. Objective

Measure whether aligned `aurora-state-171-effective/v4` state improves
next-token prediction on held-out text relative to:

1. a matched no-state control model; and
2. a shuffled-state control on the same trained checkpoint.

The output is a privacy-safe internal pilot report. It is evidence at PILOT
scale, not a publication claim and not a demonstration that state conditioning
improves generation.

## 2. Corrections to the original draft

| Original draft | Corrected plan |
| --- | --- |
| Three trained conditions | Two trained arms: `CONTROL_PILOT` and `PILOT`. Shuffled state is an evaluation-time permutation of the same `PILOT` checkpoint. |
| `CONTROL_PILOT` is "~10M" | `CONTROL_PILOT` is 8,350,976 parameters. `PILOT` is 9,994,960 (+1,643,984 for state encoding and conditioning). |
| Use `session_logs/` for stateful turns | `session_logs/` holds ODS analysis exports. The dataset builder reads `aurora_training_*.jsonl` captures. A verified v4 dataset already exists locally; use it or rebuild from the exact source set. |
| Add CLI flags and a shuffled-state training mode | No new flags are required. `train.py` already supports `state_conditioned_mix` and `val_log_ppl` ablations. |
| Generate PNG charts with matplotlib | matplotlib is not installed and is not a dependency. Use tables; do not add a package. |
| Start with training | Start with readiness. `train.py` fails closed without a PASS two-gate receipt. |

## 3. Hard constraints

- Read `AGENTS.md`, `CONTRIBUTING.md`, `docs/EXPERIMENTAL_PLAN.md`,
  `docs/PILOT_CONFIGURATION.md`, and `docs/STATUS.md` first.
- Never bypass or edit `src/auroralm/readiness_gate.py`, its tests, the
  calibration receipts, the tokenizer artefact, or `pyproject.toml`.
- The frozen activation ceiling is `0.6755945865328331` from
  `calibration/activation_calibration_v3.json`. Do not clip, rescale, or
  replace it.
- Keep raw captures, checkpoints, and run outputs out of Git. `data/` and
  `runs/` are ignored; only aggregate metrics and privacy-safe documentation
  belong in tracked files.
- Do not put machine-specific paths, raw session text, or private source
  filenames in tracked files. Resolve external paths locally through
  environment variables at run time.
- One seed is a mechanism check. Report it as one seed and do not describe the
  result as replicated.

## 4. Phase 0 — readiness gate (blocking)

Both gates must PASS before any state-conditioned training. A blocked gate is a
valid result; stop and report it.

### Gate 1 — dense base readiness

The existing candidate run `runs/pilot_dense_local_i5_phase2` is complete at
5,000/5,000 steps, passes the plateau check, and beats its baseline. Its only
outstanding item is the blinded semantic scorecard:

`runs/pilot_dense_local_i5_phase2/base_readiness_scorecard.json`

That file has 12 items (sampled, greedy, and conservative prompts) with A/B
continuations and three criteria each. The owner must score every field from
0–4 and set `review_status` to `complete`. This is a human review step; do not
automate it or infer the labels.

### Gate 2 — state material

Run Gate 2 against the frozen v4 dataset and calibration v3, not the old
`data/aurora_smollm_v1` dataset or calibration v1.

- Dataset: `data/aurora_stateful_v4_20261114`
  - 19,649 exact-turn rows
  - 18,008 train / 1,641 validation
  - schema `aurora-state-171-effective/v4`
- Calibration: `calibration/activation_calibration_v3.json`
  - ceiling `0.6755945865328331`
  - 19,649 records
  - 407 source logs

### Audit command

From the repository root, with the project virtual environment:

```powershell
.venv\Scripts\python.exe -m auroralm.readiness_gate `
  --candidate-run runs/pilot_dense_local_i5_phase2 `
  --baseline-run runs/pilot_dense_local_i5_v1 `
  --dataset-dir data/aurora_stateful_v4_20261114 `
  --scorecard runs/pilot_dense_local_i5_phase2/base_readiness_scorecard.json `
  --output runs/pilot_dense_local_i5_phase2/readiness_audit_v4.json
```

The command exits `2` while the ablation is unauthorised. Continue only when
`decision.state_ablation_authorised == true` and both `gate_1.status` and
`gate_2.status` are `PASS`.

If Gate 2 fails because a row exceeds the frozen ceiling, stop. Do not edit the
calibration, drop the row, or clip the value. Record the failure and report it.

## 5. Phase 1 — repository baseline

1. Inspect the modules named in the original plan under `src/auroralm/`.
2. Run the existing test suite and the repository checks.
3. Confirm `artifacts/aurora_bpe_8192_v1` loads and matches its manifest.
4. Confirm the runtime. The previous 5,000-step dense run used CPU PyTorch and
   took roughly five hours at about 590 tokens per second. Budget about five
   hours per arm; there is no GPU requirement for this pilot.

Do not download a dataset or model during this phase.

## 6. Phase 2 — matched dataset

The existing datasets are disjoint:

| Dataset | General documents | Stateful turns |
| --- | ---: | ---: |
| `data/aurora_smollm_v1` | 10,787 | 0 |
| `data/aurora_stateful_v4_20261114` | 0 | 19,649 |

Training in `state_conditioned_mix` mode needs both in one dataset directory.
Build a new, ignored combined dataset; do not hand-concatenate the existing
outputs.

### Source selection

The frozen v4 dataset was built from 407 capture files. The live capture
directory now contains more files (445 at the time of this plan). Do not point
`--sessions-dir` at the live directory: newer captures can change the split,
the row count, and the calibration comparison.

Instead, create a local staging directory outside Git containing only the 407
`aurora_training_*.jsonl` files named in the v4 manifest, and point
`--sessions-dir` there. This is a source-selection step, not a new dataset
version.

General text is already sampled under `data/sources/smollm/`. Reuse it. If it is
absent, stop; do not re-download without explicit owner approval.

### Build command

```powershell
.venv\Scripts\python.exe -m auroralm.dataset build `
  --general-text data/sources/smollm/cosmopedia_v2.txt `
  --general-text data/sources/smollm/fineweb_edu_dedup.txt `
  --sessions-dir "$env:AURORA_CAPTURE_DIR" `
  --seed aurora-dataset-v1 `
  --validation-fraction 0.1 `
  --output data/pilot_ablation_v4
```

`AURORA_CAPTURE_DIR` is resolved locally and must never be committed or written
into a receipt. The journal and memory sources used by `aurora_smollm_v1` are
optional; omit them to reduce private-data exposure, or include them only if
the owner explicitly wants the same document corpus as the old baseline. Both
trained arms must use the same final dataset either way.

### Integrity check

The stateful split is assigned from the session identity, so it must be
byte-identical to the frozen v4 dataset. Compare hashes before training:

```powershell
Get-FileHash data\pilot_ablation_v4\stateful_turns.jsonl -Algorithm SHA256
Get-FileHash data\aurora_stateful_v4_20261114\stateful_turns.jsonl -Algorithm SHA256
```

If the hashes differ, stop. Either the source set changed or the split changed;
create a new versioned dataset and re-run readiness Gate 2 rather than silently
using it.

## 7. Phase 3 — train two arms

Both arms use the same dataset, tokenizer, seed, step budget, and optimizer
settings. The control uses the same mixed batches but receives no state input;
its state encoder is absent (`state_size=0`).

| Arm | Preset | Parameters | State input | Data |
| --- | --- | ---: | --- | --- |
| Control | `control_pilot` | 8,350,976 | None | 80% general / 20% stateful |
| State | `pilot` | 9,994,960 | Aligned v4 | 80% general / 20% stateful |

Use the settings from the existing dense baseline so the comparison is
appreciable: 5,000 steps, batch size 4, learning rate `1e-4`, minimum learning
rate `1e-5`, 100 warm-up steps, gradient clipping 1.0, seed `20260728`, CPU.
Do not change one arm without changing the other.

Do not reuse `runs/pilot_dense_local_i5_phase2` or `runs/pilot_dense_local_i5_v1`
as the control arm. Those are `aurora-state-171/v1`, dense-neutral-state runs
retained for Gate 1 authorization. The ablation arms must both be trained on
the same v4 dataset.

### Control

```powershell
.venv\Scripts\python.exe -m auroralm.train `
  --dataset-dir data/pilot_ablation_v4 `
  --tokenizer-dir artifacts/aurora_bpe_8192_v1 `
  --run-dir runs/pilot_ablation_v4_control `
  --model-config control_pilot `
  --training-mode state_conditioned_mix `
  --state-mix-ratio 0.20 `
  --readiness-report runs/pilot_dense_local_i5_phase2/readiness_audit_v4.json `
  --max-steps 5000 `
  --batch-size 4 `
  --max-lr 1e-4 `
  --min-lr 1e-5 `
  --warmup-steps 100 `
  --seed 20260728 `
  --device cpu
```

### State-conditioned

```powershell
.venv\Scripts\python.exe -m auroralm.train `
  --dataset-dir data/pilot_ablation_v4 `
  --tokenizer-dir artifacts/aurora_bpe_8192_v1 `
  --run-dir runs/pilot_ablation_v4_state `
  --model-config pilot `
  --training-mode state_conditioned_mix `
  --state-mix-ratio 0.20 `
  --readiness-report runs/pilot_dense_local_i5_phase2/readiness_audit_v4.json `
  --max-steps 5000 `
  --batch-size 4 `
  --max-lr 1e-4 `
  --min-lr 1e-5 `
  --warmup-steps 100 `
  --seed 20260728 `
  --device cpu
```

`--readiness-report` is mandatory in `state_conditioned_mix` mode even for the
control. Do not bypass it by falling back to `dense_neutral_state`, because that
changes the training data and breaks the comparison.

### Logging

`metrics.jsonl` already records step, train loss, validation loss, validation
perplexity, gradient norm, learning rate, sampler epoch, and throughput. Keep
those fields. Do not add new metric keys during this pilot; conditioner
gate/scale telemetry would be a training-contract change and is not required for
the go/no-go decision.

If evidence that the conditioners moved is wanted, inspect the final checkpoint
offline and compare the state-conditioner weights with their zero
initialisation. Keep that analysis in `runs/` or the report, not in the trainer.

## 8. Phase 4 — evaluation

### Quantitative

The state-conditioned run evaluates three conditions deterministically on the
validation split:

- `no_state`
- `correct_state`
- `shuffled_state` (states permuted across the validation batch)

Collect from `metrics.jsonl` and `latest.json`:

- final train loss;
- best validation loss;
- validation perplexity;
- `val_log_ppl` for each of the three conditions;
- gradient-norm summary;
- parameter counts and dataset/tokenizer/readiness hashes.

The primary comparison is `correct_state` versus `shuffled_state` on the same
checkpoint. The control-versus-state comparison answers whether the extra
parameters and state input buy anything over the matched no-state arm.

The control arm has no state encoder, so its three `val_log_ppl` values are
identical by construction. Use the state arm for the no/correct/shuffled
comparison and the control arm for the cross-model validation-loss comparison.

### Qualitative

Use the existing inference path with fixed, public prompts. Do not copy prompts
or continuations from private sessions. Compare the state checkpoint under a
small set of supplied state vectors against the control. Keep only aggregate
observations and short generated examples that contain no private text.

### Results artefact

Write `docs/benchmarks/pilot_ablation_results.json` with aggregate metrics only:

- run identifiers and relative paths;
- parameter counts;
- dataset, tokenizer, and readiness report hashes;
- the three `val_log_ppl` values;
- final/best validation loss and perplexity;
- seed, step count, batch size, learning rate;
- a short `verdict` field with the measured direction, not a causal claim.

Do not include raw captures, prompts from private sessions, absolute paths, or
checkpoint contents.

## 9. Phase 5 — report and indexes

Create `docs/PILOT_ABLATION_REPORT.md` with:

1. **Executive summary** — whether aligned state beat both controls, and the
   exact deltas. A negative result is reported as negative.
2. **Setup** — repo commit, hardware, parameter counts, tokenizer, dataset
   counts and hashes, seed, hyperparameters.
3. **Quantitative comparison** — train loss, best validation loss, validation
   perplexity, `val_log_ppl` no/correct/shuffled, and deltas.
4. **Training dynamics** — loss and gradient-norm summary. Note that the
   state model has 1.64M more parameters than the control and that the
   within-checkpoint no-state evaluation is the capacity-matched comparison.
5. **Behavioural observations** — privacy-safe, fixed-prompt examples.
6. **Limitations** — one seed, 10M parameters, about one epoch of tokens,
   undertrained validation loss, and no sparse-MoE routing claim.

Update indexes only after the report exists and both gates passed:

- `docs/README.md` — add the report to the table.
- `docs/STATUS.md` — record the measured result and the gate receipt.
- root `README.md` — add a short linked summary only if the result warrants it.

Do not add benchmark badges or social-preview badges. The repository currently
states that it does not ship a trained model; keep that claim aligned with what
is actually published.

## 10. Verification

Run the full repository checks before reporting the change:

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m mypy
.venv\Scripts\python.exe -m compileall -q .
.venv\Scripts\python.exe -m pytest -q
```

Commit subjects are checked by the pre-commit hook and by
`scripts/check_commit.py range <base>..HEAD` in CI. Report the real output of
every check. If a check fails, stop and report it; do not widen the scope to
get green.

## 11. Stop conditions

Stop and report, without training, if any of the following is true:

- either readiness gate is not `PASS`;
- the v4 stateful hash cannot be reproduced;
- the combined dataset cannot be built from the frozen source set;
- a state row exceeds the calibration ceiling;
- either run produces non-finite loss or gradients;
- the two arms do not share the same dataset and settings;
- the result is negative. A negative result is a valid pilot outcome and must
  not be reframed as a positive one.
