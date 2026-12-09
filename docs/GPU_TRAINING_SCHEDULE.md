# AuroraLM GPU training schedule (`aurora-state-171-effective/v4`)

Status: ready to execute on any CUDA `sm_75+` GPU (pre-flight trainer, dataset,
and sampler upgrades implemented on `staging`).

This schedule supersedes single-pass from-scratch CPU runs with a four-stage,
gate-locked GPU pipeline while keeping the **exact `407`-log / `19,649`-turn v4
stateful split** (`3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a`),
[calibration/activation_calibration_v3.json](../calibration/activation_calibration_v3.json)
(`0.6755945865328331`), and
`artifacts/aurora_bpe_8192_v1` (`45cc10034fb48082d8c997c25a18a6d15f00f4b7335a231a1acdcf282030f14e`)
pinned for direct apples-to-apples comparison against
[PILOT_ABLATION_REPORT.md](PILOT_ABLATION_REPORT.md).

## 1. Bottlenecks addressed from the CPU pilot

1. **Base-model undertraining (`9.8M` unique general tokens, `0` code tokens,
   `val ppl ~380`):** a 10M-parameter model trained for one pass without code
   data cannot form coherent clauses or Python continuations, leaving no
   semantic features for a 171-dimensional state latent to steer. Stage G1
   expands general pretraining to `250M` unique tokens (`175M` FineWeb-Edu,
   `50M` Cosmopedia-v2, `25M` indentation-preserving Python-Edu) over `524M`
   token steps (`~2.1` epochs) until Gate 1 clears `>= 2.5` with zero override
   flags.
2. **Binary state-presence shortcut (`aurora_state=None` on 100% of general
   blocks vs non-zero on 100% of stateful turns):** Stage G2 activates
   whole-example `--state-conditioning-dropout 0.30` so `30%` of stateful
   training micro-batches have `(aurora_state, regulators)` masked to `None`.
   `state != None` can no longer act as a 1-bit chat-register indicator, forcing
   `StateEncoder` and the 12 block conditioners to extract turn-specific
   information from the 171 values and 11 regulators to beat `shuffled_state`.
3. **Checkpoint slice noise (`80` vs `1,327` validation turns):** all GPU runs
   pass `--full-eval-on-checkpoint` so `latest.json` and
   `validate_dense_ablation_receipt` evaluate all `2,017` general validation
   blocks and all `1,327` validation stateful turns on every saved checkpoint.

```mermaid
flowchart TD
    G0["Stage G0: Build 250M-token general + 407-log v4 dataset"] --> G1["Stage G1: Converged Dense Base (524M token steps, dense_neutral_state)"]
    G1 --> GATE1{"Two-Gate Readiness Audit (Gate 1 >= 2.5 + Gate 2 PASS)"}
    GATE1 -- "NOT_READY" --> G1
    GATE1 -- "PASS (no override)" --> G2["Stage G2: 2-Arm State Ablation (3 seeds x 4,000 steps, dropout=0.30)"]
    G2 --> GATE2{"correct_state < no_state AND correct_state < shuffled_state (1,327 turns, 3/3 seeds)"}
    GATE2 -- "Null / Negative" --> STOP["Stop Scale-Up: Diagnose AdaLN / Target Variance"]
    GATE2 -- "Replicated PASS" --> G3["Stage G3: MOE_PILOT 8x Top-2 State-Prior Routing Ablation (3 seeds)"]
    G3 --> G4["Stage G4: Scale-Up to SMALL (~124M params, ctx 2048)"]
```

## 2. Local hardware audit and minimum GPU requirements

### Why the existing local `GeForce GT 730` cannot run this schedule

Auditing the current local workstation (`Intel Core i5-3470` @ `3.20 GHz`,
`16 GB` DDR3 RAM, `NVIDIA GeForce GT 730` `4096 MiB`, Driver `475.14`, max CUDA
`11.4`) identifies a hard hardware block on `GPU 0`:

- **End-of-life Kepler architecture (`GK208`, Compute Capability `3.5`):**
  NVIDIA ended driver support for Kepler at branch `475.xx` (CUDA `11.4`).
  PyTorch `2.14+` pinned in `requirements.txt` (`torch>=2.14.1,<3`) requires
  CUDA `12.x` (`driver >= 525.xx`) and dropped `sm_35` kernels entirely.
- **No mixed-precision Tensor Cores (`FP16` / `BF16`):** `GT 730` has 384
  Kepler cores (`~0.69 TFLOPS` FP32) with no Tensor Core acceleration; even on
  legacy software it does not outperform AVX CPU execution, and `524M` token
  steps on the `i5-3470` CPU (`~700 tok/s`) would require **~8.7 days** for
  Stage G1 alone.

### Supported local PCIe upgrade or cloud single-GPU profiles

`auroralm.train` (`--device cuda --amp auto`) automatically selects `bfloat16`
on Ampere/Ada/Hopper (`sm_80+`) and `float16` with `GradScaler` on Turing
(`sm_75`). Using `--gradient-accumulation` keeps the exact `32,768`-token
effective batch (`64 x 512`) identical across VRAM tiers:

| Hardware Option | Compute Cap / AMP | VRAM | Stage G1 Batch Flags (`32,768` tok/step) | Full Pipeline Wall-Clock (G1 + G2 + G3) |
| --- | --- | ---: | --- | ---: |
| **Local PCIe upgrade: GTX 1660 Super / RTX 2060** | `sm_75` (`float16`) | 6–8 GB | `--batch-size 16 --gradient-accumulation 4` | ~11–15 hrs |
| **Local PCIe upgrade: RTX 3060 12 GB / RTX 4060** | `sm_86` / `sm_89` (`bfloat16`) | 8–12 GB | `--batch-size 32 --gradient-accumulation 2` | ~7–10 hrs |
| **Local / Cloud: RTX 3090 / RTX 4090 / L4** | `sm_86` / `sm_89` (`bfloat16`) | 24 GB | `--batch-size 64 --gradient-accumulation 1` | **~4.5–8 hrs** |
| **Cloud: NVIDIA T4** | `sm_75` (`float16`) | 16 GB | `--batch-size 32 --gradient-accumulation 2` | ~12–15 hrs |
| **Cloud: NVIDIA A100** | `sm_80` (`bfloat16`) | 40 / 80 GB | `--batch-size 64 --gradient-accumulation 1` | **~2.5–3.5 hrs** |

*(To switch a CUDA-capable machine's `.venv` from `+cpu` to CUDA 12 wheels
without altering `requirements.txt`, reinstall `torch` from PyTorch's `cu124`
index URL and run `python -m pip check`.)*

## 3. Stage G0 — direct-comparison dataset preparation

Keep the exact `407` `aurora_training_*.jsonl` files named in the frozen v4
manifest staged in a local directory outside Git (`$AURORA_V4_STAGE_407`), and
expand only the public general/code slices from pinned
`HuggingFaceTB/smollm-corpus` revision
`3ba9d605774198c5868892d7a8deda78031a781f`:

1. **Sample `250M` public general + code tokens** (from pre-downloaded local
   JSONL shards for disk-speed sampling):

   ```bash
   python -m auroralm.smollm_sampler \
     --output-dir data/sources/smollm_250m_v2 \
     --seed aurora-smollm-v2 \
     --fineweb-tokens 175000000 \
     --fineweb-min-score 3 \
     --cosmopedia-tokens 50000000 \
     --python-edu-tokens 25000000 \
     --python-edu-min-score 4 \
     --local-jsonl fineweb-edu-dedup="$SMOLLM_SHARDS/fineweb_edu_dedup.jsonl" \
     --local-jsonl cosmopedia-v2="$SMOLLM_SHARDS/cosmopedia_v2.jsonl" \
     --local-jsonl python-edu="$SMOLLM_SHARDS/python_edu_hydrated.jsonl" \
     --offline-revision-sha 3ba9d605774198c5868892d7a8deda78031a781f \
     --expected-revision 3ba9d605774198c5868892d7a8deda78031a781f
   ```

2. **Build `data/pilot_gpu_ablation_v4`** (preserving Python newlines and
   indentation via `--code-jsonl`):

   ```bash
   python -m auroralm.dataset build \
     --general-text data/sources/smollm_250m_v2/fineweb_edu_dedup.txt \
     --general-text data/sources/smollm_250m_v2/cosmopedia_v2.txt \
     --code-jsonl data/sources/smollm_250m_v2/python_edu.jsonl \
     --sessions-dir "$AURORA_V4_STAGE_407" \
     --seed aurora-dataset-v1 \
     --validation-fraction 0.1 \
     --output data/pilot_gpu_ablation_v4
   ```

3. **Mandatory SHA-256 parity check on `stateful_turns.jsonl`:**
   `data/pilot_gpu_ablation_v4/stateful_turns.jsonl` must match
   `3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a`
   byte-for-byte before Stage G1 starts.

## 4. Stage G1 — converged dense base pretraining (`dense_neutral_state`)

Because `--init-from` requires exact `model_config` parity, pretrain matched
`control_pilot` (`8,350,976` params) and `pilot` (`9,994,960` params;
zero-initialised conditioners remain exact no-ops under `dense_neutral_state`)
bases for `16,000` steps (`524.3M` token steps, `~2.1` epochs):

```bash
for PRESET in control_pilot pilot; do
  python -m auroralm.train \
    --dataset-dir data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir "runs/gpu_base_v4_${PRESET}" \
    --model-config "${PRESET}" \
    --training-mode dense_neutral_state \
    --max-steps 16000 \
    --batch-size 64 \
    --gradient-accumulation 1 \
    --max-lr 6e-4 \
    --min-lr 6e-5 \
    --warmup-steps 400 \
    --seed 20260728 \
    --eval-every 500 \
    --checkpoint-every 2000 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
done
```

### Gate 1 & Gate 2 readiness audit (strict, no override)

1. Generate qualitative reports (`sampled`, `greedy`, `conservative`) on
   `runs/gpu_base_v4_pilot` via `python -m auroralm.inference suite`.
2. Generate and human-score the blinded semantic scorecard (`0`–`4` across all
   12 items; candidate mean `>= 2.5` required on all three criteria).
3. Run `auroralm.readiness_gate` against `data/pilot_gpu_ablation_v4`:

   ```bash
   python -m auroralm.readiness_gate \
     --candidate-run runs/gpu_base_v4_pilot \
     --baseline-run runs/pilot_dense_local_i5_phase2 \
     --dataset-dir data/pilot_gpu_ablation_v4 \
     --scorecard runs/gpu_base_v4_pilot/base_readiness_scorecard.json \
     --output runs/gpu_base_v4_pilot/readiness_audit_v4.json
   ```

4. Proceed to Stage G2 **only** when `decision.state_ablation_authorised` is
   `true` (`Gate 1: PASS` and `Gate 2: PASS`, **without**
   `--allow-not-ready-gate1`).

## 5. Stage G2 — replicated two-arm state-conditioning ablation (3 seeds)

Initialize from the converged Stage G1 checkpoints and run `4,000` steps per arm
(`30%` stateful mix = `1,200` stateful steps x `32` = `38,400` turn exposures,
`~2.78` epochs of the `13,826` train turns) with `30%` whole-example state
conditioning dropout across three seeds (`20260728`, `20260729`, `20260730`):

```bash
for SEED in 20260728 20260729 20260730; do
  for PRESET in control_pilot pilot; do
    python -m auroralm.train \
      --dataset-dir data/pilot_gpu_ablation_v4 \
      --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
      --run-dir "runs/gpu_ablation_v4_${PRESET}_s${SEED}" \
      --init-from "runs/gpu_base_v4_${PRESET}" \
      --model-config "${PRESET}" \
      --training-mode state_conditioned_mix \
      --state-mix-ratio 0.30 \
      --state-conditioning-dropout 0.30 \
      --readiness-report runs/gpu_base_v4_pilot/readiness_audit_v4.json \
      --max-steps 4000 \
      --batch-size 32 \
      --gradient-accumulation 1 \
      --max-lr 1.5e-4 \
      --min-lr 1.5e-5 \
      --warmup-steps 150 \
      --seed "${SEED}" \
      --eval-every 200 \
      --checkpoint-every 1000 \
      --full-eval-on-checkpoint \
      --device cuda \
      --amp auto
  done
done
```

### Stage G2 go/no-go decision criteria

- **Replicated PASS (unlocks Stage G3):** on all `3/3` seeds across the full
  `1,327`-turn validation split (`latest.json`), `pilot` satisfies
  `correct_state < shuffled_state`, `correct_state < no_state`, and
  `pilot(correct_state) < control_pilot`.
- **Stop / architecture diagnosis:** if `correct_state` remains within noise of
  `shuffled_state` on a converged (`val ppl < 28`) base with `30%` conditioning
  dropout, halt MoE/scale-up compute and test token-level cross-attention state
  injection vs block-level AdaLN before spending further GPU budget.

## 6. Stage G3 — sparse-MoE state-prior routing ablation (`MOE_PILOT`)

Executed only after Stage G2 produces a verified `--dense-ablation-receipt`:

1. Upcycle the converged Stage G1 dense FFN weights into `MOE_PILOT` (`8`
   experts, `top_k=2`).
2. Train two `MOE_PILOT` arms across the same 3 seeds (`6,000` steps,
   `batch_size=32`, `--state-mix-ratio 0.30`, `--state-conditioning-dropout 0.30`,
   `--full-eval-on-checkpoint`):
   - **Token-only routing control:** `--state-prior-scale 0.0`
   - **State-prior routing arm:** `--state-prior-scale 0.15 --dense-ablation-receipt runs/gpu_ablation_v4_pilot_s20260728`
3. Evaluate `val_log_ppl`, `mean_router_entropy`, `expert_load_cv`, overflow
   telemetry, and state-clustered expert activation predictability for cache
   warming.

## 7. Stage G4 — scale-up gate (`SMALL`, `~124M` parameters, `ctx=2048`)

Triggered only if Stages G2 and G3 demonstrate replicated gains over
`shuffled_state` and token-only routing. Trains a versioned `32,000`-vocab BPE
artefact (`artifacts/aurora_bpe_32000_v1`) and runs the `SMALL` configuration
(`50,000` steps, `batch_size=64`, `context_length=2048`).
