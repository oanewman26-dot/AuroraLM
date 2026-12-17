# Stage G2 GPU state-conditioning ablation report (`aurora-state-171-effective/v4`)

Date: 2026-12-16  
Status: completed 3-seed GPU replication (`3/3` seeds passing `correct_state < shuffled_state < no_state` and `validate_dense_ablation_receipt`; executed under explicit owner Gate 1 `NOT_READY` override on the `9.8M`-token general base).  
Machine-readable summary: [docs/benchmarks/stage_g2_ablation_results.json](benchmarks/stage_g2_ablation_results.json).  
Preceding single-seed CPU baseline: [PILOT_ABLATION_REPORT.md](PILOT_ABLATION_REPORT.md).

## 1. Executive summary

Following the null single-seed from-scratch CPU pilot ([PILOT_ABLATION_REPORT.md](PILOT_ABLATION_REPORT.md)), Stage G1 and Stage G2 of [GPU_TRAINING_SCHEDULE.md](GPU_TRAINING_SCHEDULE.md) were executed on Google Colab Pro (`1x NVIDIA Tesla T4`, `16 GB` VRAM, Turing `sm_75`, Driver `580.82.07`, CUDA `13.0`, native `float16` + `GradScaler`) pinned to the **exact same `407`-log / `19,649`-turn v4 stateful split** (`3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a`) and [calibration/activation_calibration_v3.json](../calibration/activation_calibration_v3.json) (`0.6755945865328331`).

Three bottlenecks from the CPU pilot were eliminated simultaneously:

1. **Pretrained base initialisation:** Stage G1 pretrained matched `control_pilot` (`8.35M` params) and `pilot` (`9.99M` params) bases (`16,000` steps at `32,768` tok/step, reaching best general validation perplexity at `step_00005000.pt`: `pilot` **`77.67`** vs `control_pilot` **`83.51`**, ~5x lower than the CPU pilot's `381.00`).
2. **Whole-example state-conditioning dropout (`--state-conditioning-dropout 0.30`):** masking `(aurora_state, regulators)` to `None` on `30%` of stateful micro-batches removed the 1-bit chat-register presence shortcut.
3. **Full-split checkpoint evaluation (`--full-eval-on-checkpoint`) across 3 independent random seeds (`20260728`, `20260729`, `20260730`):** every 250-step checkpoint evaluated all `2,017` general validation blocks and all `1,327` validation stateful turns (`22,783` supervised tokens).

**Outcome: replicated positive turn-specific state-conditioning signal across `3/3` seeds (`100%` directional consistency), passing `validate_dense_ablation_receipt` on all 3 seeds.**

| Seed | `control_pilot` `val_log_ppl` (`ppl`) | `pilot` `no_state` (`ppl`) | `pilot` `shuffled_state` (`ppl`) | **`pilot` `correct_state` (`ppl`)** | `correct - shuffled` (nats) | `correct - no_state` (nats) | `correct - control` (nats) | `dense_ablation_receipt` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `20260728` | `2.132209` (`8.433`) | `2.142438` (`8.520`) | `2.134025` (`8.449`) | **`2.123544` (`8.361`)** | **`-0.010481`** | `-0.018894` | `-0.008664` | **PASS** |
| `20260729` | `2.135876` (`8.464`) | `2.142939` (`8.524`) | `2.134196` (`8.450`) | **`2.123976` (`8.364`)** | **`-0.010220`** | `-0.018963` | `-0.011900` | **PASS** |
| `20260730` | `2.132114` (`8.433`) | `2.141401` (`8.511`) | `2.129454` (`8.410`) | **`2.124719` (`8.371`)** | **`-0.004734`** | `-0.016681` | `-0.007395` | **PASS** |
| **3-Seed Mean** | `2.133400` (`8.444`) | `2.142259` (`8.519`) | `2.132558` (`8.436`) | **`2.124080` (`8.365`)** | **`-0.008478`** | **`-0.018180`** | **`-0.009320`** | **`3/3` PASS** |

## 2. Stage G1 base pretraining & readiness gate provenance

- **Stage G1 convergence (`dense_neutral_state`, `batch_size=32`, `gradient_accumulation=2`, `16,000` steps):**
  - On the `9.8M`-token general `documents.jsonl` slice (`ed049f3c3c2635985b6a5f62bba23971a94aef707f8c899d371852d858e15470`), both arms hit minimum validation loss at **step `5,000`** (~17 passes: `pilot` `val_loss = 4.3524`, `val_ppl = 77.67`; `control_pilot` `val_loss = 4.4250`, `val_ppl = 83.51`) before mild multi-epoch overfitting raised step-`16,000` validation perplexity to `104.70` (`pilot`) and `113.98` (`control_pilot`).
  - Exact 16-word memorisation shingle audits across all six qualitative generation suites (`sampled`, `greedy`, `conservative` for baseline and candidate) recorded **`0` exact matches**.
- **Two-gate readiness audit (`readiness_audit_v4.json`):**
  - **Gate 1 (`base_model_readiness`):** `NOT_READY` — mechanical criteria passed (`candidate_complete = true`, `plateau_pass = true`, `improves_on_baseline = true`), and blinded semantic scorecard means improved substantially over the CPU pilot (`prompt_intent_retention = 0.9167` vs `0.6667` baseline; `clause_to_clause_coherence = 1.2500` vs `1.2500`; `semantic_stability = 1.1667` vs `0.8333`), while remaining below the strict `2.5` threshold due to the small `9.8M`-token general slice and `0` Python-Edu code tokens.
  - **Gate 2 (`state_material_readiness`):** `PASS` (`19,649` valid v4 rows, `19,489` distinct state vectors, `0` invalid rows, frozen ceiling `0.6755945865328331`).
  - Stage G2 was initialised from the peak `step_00005000.pt` checkpoints of both arms under `--allow-not-ready-gate1`.

## 3. Training dynamics & the Step 1,250 separation inflection

Across all three seeds, `correct_state` and `shuffled_state` remain virtually tied for the first `1,000` steps while the network adapts to the conversational turn mixture — explaining why the earlier single-pass CPU pilot saw zero separation. Between **steps `1,250` and `1,500`**, `StateEncoder` and the 12 block conditioners begin extracting turn-specific information from the 171 effective emotion activations and 11 cognitive regulators, widening the `correct_state < shuffled_state` margin monotonically through step `4,000`:

| Step | Seed `20260728` (`correct` / `shuffled` / `no`) | Seed `20260729` (`correct` / `shuffled` / `no`) | Seed `20260730` (`correct` / `shuffled` / `no`) | Mean `correct - shuffled` |
| ---: | --- | --- | --- | ---: |
| `250` | `2.7031` / `2.7031` / `2.7219` | `2.6813` / `2.6812` / `2.6974` | `2.6921` / `2.6921` / `2.7080` | `+0.0000` |
| `1000` | `2.3298` / `2.3298` / `2.3416` | `2.3188` / `2.3188` / `2.3344` | `2.3238` / `2.3239` / `2.3390` | `-0.0000` |
| `1500` | `2.2427` / `2.2437` / `2.2602` | `2.2407` / `2.2411` / `2.2580` | `2.2387` / `2.2388` / `2.2575` | `-0.0005` |
| `2000` | `2.1913` / `2.1956` / `2.2146` | `2.1940` / `2.1968` / `2.2116` | `2.1965` / `2.1973` / `2.2147` | `-0.0027` |
| `3000` | `2.1442` / `2.1539` / `2.1655` | `2.1432` / `2.1517` / `2.1614` | `2.1415` / `2.1451` / `2.1602` | `-0.0072` |
| `4000` | **`2.1235`** / `2.1340` / `2.1424` | **`2.1240`** / `2.1342` / `2.1429` | **`2.1247`** / `2.1295` / `2.1414` | **`-0.0085`** |

Meanwhile, general-corpus validation perplexity on `documents.jsonl` (`2,017` full blocks) **improved** slightly during Stage G2 on every `pilot` seed (`77.67` → **`76.96` / `76.94` / `76.91`**) versus `control_pilot` (`83.06` / `83.05` / `82.99`), confirming zero catastrophic forgetting of general prose.

## 4. Verified artefact & receipt digests

| Run / Artefact | Step-4000 Checkpoint SHA-256 | `validate_dense_ablation_receipt` SHA-256 |
| --- | --- | --- |
| `gpu_ablation_v4_control_pilot_s20260728` | `02f946ff70dd245a0fafe2c20dcb2eb6e661fedfb0bd20a5bc20448088bf78d4` | n/a (control) |
| `gpu_ablation_v4_pilot_s20260728` | `26f668829b3dbb87773240d8771660db5d400f1dc290775aa6f30c8fca23e081` | `b111ee68d22cfa25bd35d68e8c6909139b68db465982a968cea5a87d935eb810` |
| `gpu_ablation_v4_control_pilot_s20260729` | `81bfcc8e25b9d18ccb23313825686b0978bbcdd9398f283b3f74aa47a662e201` | n/a (control) |
| `gpu_ablation_v4_pilot_s20260729` | `1457fc81d0eadeedb04e1b58a47c5bfcbe56a456645ede09b0d33bf884bc7731` | `bac4c1b199cbab776962c14c86d566a3787b8ac3aec00111c1974fd885f669f6` |
| `gpu_ablation_v4_control_pilot_s20260730` | `609408d70d631fddfae50df065561bdb17dff640525837cf6b695e1f17cc7078` | n/a (control) |
| `gpu_ablation_v4_pilot_s20260730` | `5872bb2173a601d52c5096c0248c85d508eb2e9e137d74dffa8a0d7a0a81ae43` | `b98fc29a06ca4e9487bc55fc14c223d02e417556f34205674b50806224fa3b18` |

## 5. Limitations and next stage

- **Effect magnitude & curve slope:** The turn-specific `correct_state - shuffled_state` margin at step `4,000` averages `-0.00848` nats (`~0.85%` relative perplexity improvement; `-0.0105` and `-0.0102` on seeds `20260728`/`20260729`, `-0.0047` on seed `20260730`) and is still widening at step `4,000` without plateauing.
- **General base corpus size (`Gate 1: NOT_READY`):** Stage G1 and Stage G2 ran on the `9.8M`-token general `documents.jsonl` slice under `--allow-not-ready-gate1` rather than the full `250M`-token general + Python-Edu corpus. Expanding the general pretraining corpus remains required before removing `--allow-not-ready-gate1` for Stage G4 (`SMALL`, `~124M` parameters).
- **Stage G3 unlocked:** All three `pilot` runs pass `validate_dense_ablation_receipt`, unlocking Stage G3 (`MOE_PILOT` 8-expert Top-2 state-prior routing ablation: `--state-prior-scale 0.0` vs `--state-prior-scale 0.15`).
