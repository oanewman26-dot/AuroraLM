# AuroraLM GPU training schedule (`aurora-state-171-effective/v4`)

Status: ready to execute on **Google Colab Pro** — verified primary runtime
**NVIDIA Tesla T4 (`16 GB` VRAM, Turing `sm_75`, Driver `580.82.07`, CUDA `13.0`,
Google Drive mounted at `/content/drive`)** via `scripts/colab_runner.py`, with
seamless accelerator switching to Colab Pro **NVIDIA L4 (`sm_89`, `24 GB`)** or
**NVIDIA A100 (`sm_80`, `40/80 GB`)**.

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
    G0["Stage G0: Build 250M-token general + 407-log v4 dataset on Drive"] --> NVME["Stage to Colab NVMe (/content/data) + Gate 2 & Smoke G0"]
    NVME --> G1["Stage G1: Converged Dense Base (524M token steps, T4 FP16 + GradScaler)"]
    G1 --> GATE1{"Two-Gate Readiness Audit (Gate 1 >= 2.5 + Gate 2 PASS)"}
    GATE1 -- "NOT_READY" --> G1
    GATE1 -- "PASS (no override)" --> G2["Stage G2: 2-Arm State Ablation (3 seeds x 4,000 steps, dropout=0.30)"]
    G2 --> GATE2{"correct_state < no_state AND correct_state < shuffled_state (1,327 turns, 3/3 seeds)"}
    GATE2 -- "Null / Negative" --> STOP["Stop Scale-Up: Diagnose AdaLN / Target Variance"]
    GATE2 -- "Replicated PASS" --> G3["Stage G3: MOE_PILOT 8x Top-2 State-Prior Routing Ablation (3 seeds)"]
    G3 --> G4["Stage G4: Scale-Up to SMALL (~124M params, ctx 2048)"]
```

## 2. Google Colab Pro hardware matrix, `sm_75` precision, and CUDA 13 compatibility

### Verified Colab Pro baseline and mixed-precision guarantees

- **Verified primary runtime — Google Colab Pro Tesla T4 (`16 GB` VRAM, Turing
  `sm_75`, Driver `580.82.07`, CUDA `13.0`):**
  - Turing `sm_75` provides native **FP16 Tensor Cores** (`65 TFLOPS` FP16) but
    has **no native `bfloat16` Tensor Core acceleration**.
  - In PyTorch 2.x, `torch.cuda.is_bf16_supported()` defaults
    `including_emulation=True` and returns `True` on `sm_75` via software
    emulation. `_cuda_supports_native_bf16` in `src/auroralm/train.py` requires
    Compute Capability `major >= 8` and `including_emulation=False`, so
    `--amp auto` automatically selects **`float16` + dynamic `GradScaler`** on
    Tesla T4 (`sm_75`), and native **`bfloat16`** (`GradScaler` disabled) when
    switching Colab Pro to an **L4 (`sm_89`)** or **A100 (`sm_80`)**.
  - **CUDA 13.0 deterministic CuBLAS & RNG resume:** `set_reproducible_seed`
    and `scripts/colab_runner.py` configure `CUBLAS_WORKSPACE_CONFIG=:4096:8`
    before CuBLAS initialisation so `torch.use_deterministic_algorithms(True)`
    executes deterministically under CUDA `13.0`, and `_restore_rng_state`
    normalises checkpointed CUDA RNG states back to CPU `ByteTensor`s across
    `map_location=cuda` resumes.
  - **Cross-accelerator portability:** master weights in checkpoints are stored
    in `float32`, so starting a new stage with `--init-from` across T4 (`sm_75`)
    and L4/A100 (`sm_80+`) switches precision automatically; resuming an
    *in-progress* stage via `scripts/colab_runner.py train` preserves the run's
    locked `run_config.json` `settings.amp` contract automatically.

| Colab Pro Runtime | Compute Cap & Resolved `--amp auto` | VRAM | Stage G1 Batch Flags (`32,768` tok/step) | `--save-every` Interval | Est. Wall Time (G1 + G2 + G3) |
| --- | --- | ---: | --- | ---: | ---: |
| **Verified Baseline: Tesla T4** | `sm_75` (`float16` + `GradScaler`) | 16 GB | `--batch-size 32 --gradient-accumulation 2` *(or `16` / `4`)* | `500` (G1) / `250` (G2–G3) | **~12–15 hrs** |
| Colab Pro **NVIDIA L4** | `sm_89` (`bfloat16`, no scaler) | 24 GB | `--batch-size 64 --gradient-accumulation 1` *(or `32` / `2`)* | `500` (G1) / `250` (G2–G3) | ~5.5–7.5 hrs |
| Colab Pro **NVIDIA A100** | `sm_80` (`bfloat16`, no scaler) | 40 / 80 GB | `--batch-size 64 --gradient-accumulation 1` | `1000` (G1) / `500` (G2–G3) | ~2.5–3.5 hrs |

### Persistent Google Drive and fast local NVMe storage layout

All private captures, datasets, and checkpoints live outside the Git repository
on persistent Google Drive (`/content/drive/MyDrive/...`), while training I/O
reads from local Colab NVMe (`/content/data/...`):

| Path | Medium | Role & Privacy Policy |
| --- | --- | --- |
| `/content/drive/MyDrive/AuroraLM_data/private/v4_captures_407/` | Google Drive (persistent, private) | Exact `407` `aurora_training_*.jsonl` session logs used only during Stage G0 build; never tracked in Git. |
| `/content/drive/MyDrive/AuroraLM_data/shards/` | Google Drive (persistent, private) | Pre-fetched SmolLM JSONL shards (`fineweb_edu_dedup.jsonl`, `cosmopedia_v2.jsonl`, `python_edu_hydrated.jsonl`). |
| `/content/drive/MyDrive/AuroraLM_data/pilot_gpu_ablation_v4/` | Google Drive (persistent, private) | Built v4 dataset (`manifest.json`, `documents.jsonl`, `stateful_turns.jsonl`). Built once in Stage G0 and reused across sessions. |
| `/content/drive/MyDrive/AuroraLM_runs/` | Google Drive (persistent, private) | All checkpoints (`step_XXXXXXXX.pt`), `latest.json`, `run_config.json`, `metrics.jsonl`, and readiness audit receipts. |
| `/content/AuroraLM/` | Colab local NVMe (ephemeral) | Clone of `https://github.com/oanewman26-dot/AuroraLM.git` (`staging`) installed editable (`pip install -e . --no-deps`). |
| `/content/data/pilot_gpu_ablation_v4/` | Colab local NVMe (ephemeral) | Fast NVMe scratch copy of the dataset synced and SHA-256 + Gate 2 verified by `scripts/colab_runner.py stage-data`. |

## 3. Colab Pro setup and pre-flight workflow (run at session start)

Execute these four cells at the top of the Colab Pro notebook (`Runtime ->
Change runtime type -> T4 GPU`, or `L4` / `A100`):

```python
# Cell 1 — Mount Google Drive and inspect NVIDIA driver / CUDA 13 runtime
from google.colab import drive

drive.mount("/content/drive")
!nvidia-smi
```

```bash
# Cell 2 — Clone/fast-forward origin/staging & install editable (--no-deps keeps Colab CUDA torch)
!git clone --branch staging https://github.com/oanewman26-dot/AuroraLM.git /content/AuroraLM 2>/dev/null || true
!python3 /content/AuroraLM/scripts/colab_runner.py bootstrap \
  --repo-dir /content/AuroraLM \
  --repo-url https://github.com/oanewman26-dot/AuroraLM.git \
  --branch staging
```

```bash
# Cell 3 — Pre-flight verification (nvidia-smi, torch.cuda, AMP, Drive writability, pins, pytest -m "not slow" -q)
%cd /content/AuroraLM
!python3 scripts/colab_runner.py preflight \
  --repo-dir /content/AuroraLM \
  --drive-root /content/drive/MyDrive \
  --require-t4
```

*(Omit `--require-t4` in Cell 3 when running on a Colab Pro L4 or A100
instance.)*

```bash
# Cell 4 — Stage verified v4 dataset from Drive to local NVMe & run Stage G0 2-step train/resume smoke check
%cd /content/AuroraLM
!python3 scripts/colab_runner.py stage-data \
  --drive-dataset-dir /content/drive/MyDrive/AuroraLM_data/pilot_gpu_ablation_v4 \
  --local-dataset-dir /content/data/pilot_gpu_ablation_v4
!python3 scripts/colab_runner.py smoke-g0 \
  --dataset-dir /content/data/pilot_gpu_ablation_v4 \
  --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
  --device cuda \
  --amp auto
```

*(Run Cell 4 on every session after Stage G0 has built
`pilot_gpu_ablation_v4` on Google Drive once.)*

## 4. Stage G0 — dataset build, NVMe staging, and pre-G1 validation

### Start (one-time build onto Google Drive)

```bash
%cd /content/AuroraLM

# 1. Deterministically sample 250M public tokens (175M FineWeb-Edu, 50M Cosmopedia-v2, 25M Python-Edu)
python3 -m auroralm.smollm_sampler \
  --output-dir /content/smollm_250m_v2 \
  --seed aurora-smollm-v2 \
  --fineweb-tokens 175000000 \
  --fineweb-min-score 3 \
  --cosmopedia-tokens 50000000 \
  --python-edu-tokens 25000000 \
  --python-edu-min-score 4 \
  --local-jsonl fineweb-edu-dedup=/content/drive/MyDrive/AuroraLM_data/shards/fineweb_edu_dedup.jsonl \
  --local-jsonl cosmopedia-v2=/content/drive/MyDrive/AuroraLM_data/shards/cosmopedia_v2.jsonl \
  --local-jsonl python-edu=/content/drive/MyDrive/AuroraLM_data/shards/python_edu_hydrated.jsonl \
  --offline-revision-sha 3ba9d605774198c5868892d7a8deda78031a781f \
  --expected-revision 3ba9d605774198c5868892d7a8deda78031a781f

# 2. Build combined dataset onto Google Drive (preserving Python indentation via --code-jsonl)
python3 -m auroralm.dataset build \
  --general-text /content/smollm_250m_v2/fineweb_edu_dedup.txt \
  --general-text /content/smollm_250m_v2/cosmopedia_v2.txt \
  --code-jsonl /content/smollm_250m_v2/python_edu.jsonl \
  --sessions-dir /content/drive/MyDrive/AuroraLM_data/private/v4_captures_407 \
  --seed aurora-dataset-v1 \
  --validation-fraction 0.1 \
  --output /content/drive/MyDrive/AuroraLM_data/pilot_gpu_ablation_v4
```

### Resume / re-stage across sessions + Stage G0 validation

`stage-data` is idempotent across reconnects: it verifies `manifest.json`,
confirms `stateful_turns.jsonl` matches
`3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a` (`407` logs
/ `19,649` turns) and `Gate 2: PASS` against
`calibration/activation_calibration_v3.json`, reuses already-staged NVMe files
whose byte count and SHA-256 match, and `smoke-g0` validates a 2-step CUDA
train + checkpoint + `--resume latest` cycle before starting Stage G1:

```bash
python3 scripts/colab_runner.py stage-data \
  --drive-dataset-dir /content/drive/MyDrive/AuroraLM_data/pilot_gpu_ablation_v4 \
  --local-dataset-dir /content/data/pilot_gpu_ablation_v4

python3 scripts/colab_runner.py smoke-g0 \
  --dataset-dir /content/data/pilot_gpu_ablation_v4 \
  --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
  --device cuda \
  --amp auto
```

## 5. Stage G1 — converged dense base pretraining (`dense_neutral_state`, T4 16 GB)

Pretrain matched `control_pilot` (`8,350,976` params) and `pilot` (`9,994,960`
params) bases for `16,000` steps (`batch_size=32 x gradient_accumulation=2 x 512
= 32,768` tok/step = `524.3M` token steps; `--save-every 500` writes atomic
checkpoints to `/content/drive/MyDrive/AuroraLM_runs/...` every ~12–15 minutes
on T4 with `--full-eval-on-checkpoint`).

*(If tighter VRAM headroom is desired on T4, substitute
`--batch-size 16 --gradient-accumulation 4`, which preserves the exact `32,768`
effective tokens/step.)*

### Option A — Automated start-or-resume wrapper (`scripts/colab_runner.py train`)

Re-running this exact block after any session reset skips finished arms, cleans
uncheckpointed pre-step-500 stubs, and appends `--resume latest` automatically:

```bash
DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
for PRESET in control_pilot pilot; do
  python3 scripts/colab_runner.py train \
    --run-dir "${DRIVE_RUNS}/gpu_base_v4_${PRESET}" \
    --max-steps 16000 \
    -- \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --model-config "${PRESET}" \
    --training-mode dense_neutral_state \
    --batch-size 32 \
    --gradient-accumulation 2 \
    --max-lr 6e-4 \
    --min-lr 6e-5 \
    --warmup-steps 400 \
    --seed 20260728 \
    --eval-every 500 \
    --save-every 500 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
done
```

### Option B — Explicit `auroralm.train` start vs resume CLI commands

- **Start (`pilot`; repeat with `--model-config control_pilot` into `gpu_base_v4_control_pilot`):**

  ```bash
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir /content/drive/MyDrive/AuroraLM_runs/gpu_base_v4_pilot \
    --model-config pilot \
    --training-mode dense_neutral_state \
    --max-steps 16000 \
    --batch-size 32 \
    --gradient-accumulation 2 \
    --max-lr 6e-4 \
    --min-lr 6e-5 \
    --warmup-steps 400 \
    --seed 20260728 \
    --eval-every 500 \
    --save-every 500 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
  ```

- **Resume after disconnect:**

  ```bash
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir /content/drive/MyDrive/AuroraLM_runs/gpu_base_v4_pilot \
    --model-config pilot \
    --training-mode dense_neutral_state \
    --max-steps 16000 \
    --batch-size 32 \
    --gradient-accumulation 2 \
    --max-lr 6e-4 \
    --min-lr 6e-5 \
    --warmup-steps 400 \
    --seed 20260728 \
    --eval-every 500 \
    --save-every 500 \
    --full-eval-on-checkpoint \
    --resume latest \
    --device cuda \
    --amp auto
  ```

### Gate 1 & Gate 2 readiness audit (strict, no override)

1. Run `python3 -m auroralm.inference suite` (`sampled`, `greedy`,
   `conservative`) on `/content/drive/MyDrive/AuroraLM_runs/gpu_base_v4_pilot`.
2. Human-score
   `/content/drive/MyDrive/AuroraLM_runs/gpu_base_v4_pilot/base_readiness_scorecard.json`
   (`0`–`4` across all 12 items; candidate mean `>= 2.5` required).
3. Run `auroralm.readiness_gate` and verify both `Gate 1: PASS` and
   `Gate 2: PASS` (`decision.state_ablation_authorised == true`, **no**
   `--allow-not-ready-gate1`):

   ```bash
   DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
   python3 -m auroralm.readiness_gate \
     --candidate-run "${DRIVE_RUNS}/gpu_base_v4_pilot" \
     --baseline-run "${DRIVE_RUNS}/gpu_base_v4_control_pilot" \
     --dataset-dir /content/data/pilot_gpu_ablation_v4 \
     --scorecard "${DRIVE_RUNS}/gpu_base_v4_pilot/base_readiness_scorecard.json" \
     --output "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json"
   ```

## 6. Stage G2 — replicated two-arm state-conditioning ablation (3 seeds, T4 16 GB)

Fine-tune from the converged Stage G1 checkpoints for `4,000` steps per arm
(`--state-mix-ratio 0.30`, `--state-conditioning-dropout 0.30`,
`--batch-size 32 --gradient-accumulation 1` or `--batch-size 16 --gradient-accumulation 2`,
`--save-every 250` = ~4–5 minutes per checkpoint on T4,
`--full-eval-on-checkpoint` evaluating all `1,327` validation turns on every
checkpoint):

### Option A — Automated start-or-resume loop (`scripts/colab_runner.py train`)

```bash
DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
for SEED in 20260728 20260729 20260730; do
  for PRESET in control_pilot pilot; do
    python3 scripts/colab_runner.py train \
      --run-dir "${DRIVE_RUNS}/gpu_ablation_v4_${PRESET}_s${SEED}" \
      --max-steps 4000 \
      -- \
      --dataset-dir /content/data/pilot_gpu_ablation_v4 \
      --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
      --init-from "${DRIVE_RUNS}/gpu_base_v4_${PRESET}" \
      --model-config "${PRESET}" \
      --training-mode state_conditioned_mix \
      --state-mix-ratio 0.30 \
      --state-conditioning-dropout 0.30 \
      --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
      --batch-size 32 \
      --gradient-accumulation 1 \
      --max-lr 1.5e-4 \
      --min-lr 1.5e-5 \
      --warmup-steps 150 \
      --seed "${SEED}" \
      --eval-every 250 \
      --save-every 250 \
      --full-eval-on-checkpoint \
      --device cuda \
      --amp auto
  done
done
```

### Option B — Explicit `auroralm.train` start vs resume CLI commands

- **Start (example: `pilot`, seed `20260728`):**

  ```bash
  DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir "${DRIVE_RUNS}/gpu_ablation_v4_pilot_s20260728" \
    --init-from "${DRIVE_RUNS}/gpu_base_v4_pilot" \
    --model-config pilot \
    --training-mode state_conditioned_mix \
    --state-mix-ratio 0.30 \
    --state-conditioning-dropout 0.30 \
    --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
    --max-steps 4000 \
    --batch-size 32 \
    --gradient-accumulation 1 \
    --max-lr 1.5e-4 \
    --min-lr 1.5e-5 \
    --warmup-steps 150 \
    --seed 20260728 \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
  ```

- **Resume after disconnect (`--init-from` is omitted because `--init-from` and
  `--resume` are mutually exclusive; `colab_runner.py train` strips
  `--init-from` automatically on resume):**

  ```bash
  DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir "${DRIVE_RUNS}/gpu_ablation_v4_pilot_s20260728" \
    --model-config pilot \
    --training-mode state_conditioned_mix \
    --state-mix-ratio 0.30 \
    --state-conditioning-dropout 0.30 \
    --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
    --max-steps 4000 \
    --batch-size 32 \
    --gradient-accumulation 1 \
    --max-lr 1.5e-4 \
    --min-lr 1.5e-5 \
    --warmup-steps 150 \
    --seed 20260728 \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --resume latest \
    --device cuda \
    --amp auto
  ```

### Stage G2 go/no-go decision criteria

- **Replicated PASS (unlocks Stage G3):** on all `3/3` seeds across the full
  `1,327`-turn validation split (`latest.json`), `pilot` satisfies
  `correct_state < shuffled_state`, `correct_state < no_state`, and
  `pilot(correct_state) < control_pilot`.
- **Stop / architecture diagnosis:** if `correct_state` remains within noise of
  `shuffled_state` on a converged (`val ppl < 28`) base with `30%` conditioning
  dropout, halt MoE/scale-up compute and test token-level cross-attention state
  injection vs block-level AdaLN.

## 7. Stage G3 / G3.5 — sparse-MoE routing ablation (`MOE_PILOT`, dense-to-MoE sparse upcycling, T4 16 GB)

Executed only after Stage G2 produces a verified `--dense-ablation-receipt`.
Prefer **Stage G3.5 function-preserving sparse upcycling** (`--init-from
<converged_dense_checkpoint> --upcycle-dense-to-moe`, `4,000` steps) over
from-scratch `MOE_PILOT` initialisation (`6,000` steps): cloning the converged
Stage G1 dense SwiGLU weights into all `8` experts preserves step-0 fluency
while `MoERouter.token_router` breaks symmetry automatically on step `1` (see
[STAGE_G3_5_UPCYCLED_MOE_REPORT.md](STAGE_G3_5_UPCYCLED_MOE_REPORT.md)). Uses
`--batch-size 16 --gradient-accumulation 2` (`32` effective sequences) so all
`8` experts (`top_k=2`) fit comfortably within T4's `16 GB` FP16 VRAM with
`--save-every 250` (`scripts/colab_runner.py train` strips both `--init-from`
and `--upcycle-dense-to-moe` automatically when transitioning an interrupted run
to `--resume latest`):

### Option A — Automated start-or-resume loop (`scripts/colab_runner.py train`, upcycled)

```bash
DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
for SEED in 20260728 20260729 20260730; do
  # Arm U0: upcycled token-only routing (pre-router AdaLN active)
  python3 scripts/colab_runner.py train \
    --run-dir "${DRIVE_RUNS}/gpu_moe_upcycled_v4_prior0_s${SEED}" \
    --max-steps 4000 \
    -- \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --init-from "${DRIVE_RUNS}/gpu_base_v4_pilot" \
    --upcycle-dense-to-moe \
    --model-config moe_pilot \
    --state-prior-scale 0.0 \
    --training-mode state_conditioned_mix \
    --state-mix-ratio 0.30 \
    --state-conditioning-dropout 0.30 \
    --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
    --batch-size 16 \
    --gradient-accumulation 2 \
    --max-lr 1.5e-4 \
    --min-lr 1.5e-5 \
    --warmup-steps 150 \
    --seed "${SEED}" \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto

  # Arm U1: upcycled state-prior routing (gated on passing Stage G2 receipt)
  python3 scripts/colab_runner.py train \
    --run-dir "${DRIVE_RUNS}/gpu_moe_upcycled_v4_prior015_s${SEED}" \
    --max-steps 4000 \
    -- \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --init-from "${DRIVE_RUNS}/gpu_base_v4_pilot" \
    --upcycle-dense-to-moe \
    --model-config moe_pilot \
    --state-prior-scale 0.15 \
    --dense-ablation-receipt "${DRIVE_RUNS}/gpu_ablation_v4_pilot_s${SEED}" \
    --training-mode state_conditioned_mix \
    --state-mix-ratio 0.30 \
    --state-conditioning-dropout 0.30 \
    --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
    --batch-size 16 \
    --gradient-accumulation 2 \
    --max-lr 1.5e-4 \
    --min-lr 1.5e-5 \
    --warmup-steps 150 \
    --seed "${SEED}" \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
done
```

### Option B — Explicit `auroralm.train` start vs resume CLI commands

- **Start (Arm U1, seed `20260728`):**

  ```bash
  DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_8192_v1 \
    --run-dir "${DRIVE_RUNS}/gpu_moe_upcycled_v4_prior015_s20260728" \
    --init-from "${DRIVE_RUNS}/gpu_base_v4_pilot" \
    --upcycle-dense-to-moe \
    --model-config moe_pilot \
    --state-prior-scale 0.15 \
    --dense-ablation-receipt "${DRIVE_RUNS}/gpu_ablation_v4_pilot_s20260728" \
    --training-mode state_conditioned_mix \
    --state-mix-ratio 0.30 \
    --state-conditioning-dropout 0.30 \
    --readiness-report "${DRIVE_RUNS}/gpu_base_v4_pilot/readiness_audit_v4.json" \
    --max-steps 4000 \
    --batch-size 16 \
    --gradient-accumulation 2 \
    --max-lr 1.5e-4 \
    --min-lr 1.5e-5 \
    --warmup-steps 150 \
    --seed 20260728 \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
  ```

- **Resume after disconnect:** run the same `python3 -m auroralm.train ...`
  command omitting `--init-from` and `--upcycle-dense-to-moe` and appending
  `--resume latest`.

## 8. Stage G4 — scale-up gate (`SMALL`, `~124M` parameters, `ctx=2048`)

Triggered **only** after Stages G2 and G3 demonstrate replicated gains over
`shuffled_state` and token-only routing. Stage G4 trains a versioned
`32,000`-vocab BPE artefact (`artifacts/aurora_bpe_32000_v1`, leaving
`artifacts/aurora_bpe_8192_v1` untouched) and exposes the existing `SMALL`
dataclass (`src/auroralm/config.py`) in `MODEL_CONFIG_PRESETS` (`"small"`).

On Tesla T4 (`16 GB`, `sm_75` FP16), `--batch-size 4 --gradient-accumulation 16`
preserves `SMALL`'s exact `64 x 2048 = 131,072` effective tokens/step (or
`--batch-size 16 --gradient-accumulation 4` if switched to Colab Pro A100
`sm_80` `bfloat16`), checkpointing to Google Drive every `250` steps:

- **Start (automated wrapper or explicit `auroralm.train`):**

  ```bash
  DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_32000_v1 \
    --run-dir "${DRIVE_RUNS}/gpu_small_v4_base" \
    --model-config small \
    --training-mode dense_neutral_state \
    --max-steps 50000 \
    --batch-size 4 \
    --gradient-accumulation 16 \
    --max-lr 3e-4 \
    --min-lr 3e-5 \
    --warmup-steps 1000 \
    --seed 20260728 \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --device cuda \
    --amp auto
  ```

- **Resume after disconnect:**

  ```bash
  DRIVE_RUNS=/content/drive/MyDrive/AuroraLM_runs
  python3 -m auroralm.train \
    --dataset-dir /content/data/pilot_gpu_ablation_v4 \
    --tokenizer-dir artifacts/aurora_bpe_32000_v1 \
    --run-dir "${DRIVE_RUNS}/gpu_small_v4_base" \
    --model-config small \
    --training-mode dense_neutral_state \
    --max-steps 50000 \
    --batch-size 4 \
    --gradient-accumulation 16 \
    --max-lr 3e-4 \
    --min-lr 3e-5 \
    --warmup-steps 1000 \
    --seed 20260728 \
    --eval-every 250 \
    --save-every 250 \
    --full-eval-on-checkpoint \
    --resume latest \
    --device cuda \
    --amp auto
  ```
