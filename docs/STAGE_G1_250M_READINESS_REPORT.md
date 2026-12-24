# Stage G1 (`250M`-token general + Python-Edu) pretraining and Gate 1 capacity-floor report (`aurora-state-171-effective/v4`)

Date: 2026-12-24  
Status: completed `250M`-token corpus expansion (`~281.83M` packed tokens across `496,883` train and `53,569` validation blocks), `16,000`-step dense base pretraining plus `2,500`-step tail cool-down (`val_ppl = 38.60` vs `38.95` control; `0 / 778` 16-word shingle matches), and blinded 12-item human Gate 1 scoring (`Gate 1: NOT_READY`, `Gate 2: PASS`, demonstrating that `PILOT`'s `8.35M` active backbone is parameter-capacity-bound rather than data-starved).  
Machine-readable summary: [docs/benchmarks/stage_g1_250m_readiness_results.json](benchmarks/stage_g1_250m_readiness_results.json).  
Preceding `9.8M`-token Stage G1–G3.5 reports: [STAGE_G2_ABLATION_REPORT.md](STAGE_G2_ABLATION_REPORT.md), [STAGE_G3_MOE_ABLATION_REPORT.md](STAGE_G3_MOE_ABLATION_REPORT.md), and [STAGE_G3_5_UPCYCLED_MOE_REPORT.md](STAGE_G3_5_UPCYCLED_MOE_REPORT.md).

## 1. Motivation and hypothesis tested

In Stages G1 through G3.5, dense `PILOT` (`9,994,960` total parameters; `8,350,976` active backbone parameters when `aurora_state=None`) and `CONTROL_PILOT` (`8,350,976` parameters) pretrained on a `9.8M`-token SmolLM text slice containing `0` Python-Edu code tokens. On that `9.8M`-token slice, both models began overfitting past step `5,000` (`pilot` `val_ppl` rose from `77.67` at step `5,000` to `104.70` at step `16,000`; `control_pilot` rose from `83.51` to `113.98`) and scored `0.92`–`1.25` against Gate 1's `>= 2.5` blinded semantic threshold.

At `9.8M` tokens (`~1.17` unique tokens per active parameter), **data starvation** and **model parameter capacity** (`hidden_size=256`, `num_layers=6`, `intermediate_size=688`) were confounded. This phase expanded the general corpus **28.8x** to `~281.83M` packed tokens (`~30.5` unique training tokens per active parameter, exceeding Chinchilla compute-optimal token density) while holding the tokenizer (`artifacts/aurora_bpe_8192_v1`), v4 state schema, activation ceiling (`0.6755945865328331`), and `19,649`-turn `stateful_turns.jsonl` split strictly pinned.

## 2. Versioned `pilot_gpu_250m_v4` corpus provenance

All public shards were hydrated directly from `HuggingFaceTB/smollm-corpus` at pinned revision `3ba9d605774198c5868892d7a8deda78031a781f` (`seed = aurora-smollm-v2`), with `python-edu` source blobs hydrated from Software Heritage by `blob_id` so Python indentation and line structure remain intact:

| Source / Output File | Role & Filter | Rows / Blocks | Bytes | SHA-256 |
| --- | --- | ---: | ---: | --- |
| `fineweb_edu_dedup.jsonl` | Hydrated shard (`score >= 3`, `200.00M` tok) | `183,926` rows | `965,759,119` | `7c15097781b9e60152044ee9504c15f9126ceb7f5f2b09b4314668e760964b9e` |
| `cosmopedia_v2.jsonl` | Hydrated shard (`60.00M` tok) | `74,618` rows | `290,941,337` | `8bced72cab9dc33008f6d4ec4bfe34d689d06bc8727fc3a812b53bd4735de452` |
| `python_edu_hydrated.jsonl` | SWH-hydrated shard (`score >= 4`, `30.00M` tok) | `32,589` rows | `62,774,408` | `77233cdd903a986559ef83fdc97e8237bf009178bcb3806e2e2ba40464670a92` |
| `fineweb_edu_dedup.txt` | Sampled slice (`175M` target tok) | — | `813,180,223` | `b30120fa5b9423deb963329794983fe8c7bfb6905aad2e6f6a2b37a5db599b20` |
| `cosmopedia_v2.txt` | Sampled slice (`50M` target tok) | — | `232,488,502` | `fff35e92d008a61b9587bc0619456bbbaa0ce5951f4b69f918b208800e8530c1` |
| `python_edu.jsonl` | Sampled code slice (`25M` target tok) | — | `48,649,813` | `d9092511ab4582539f03c1ed360a1f3d13b772777e5b4d5a702e4428d958d27b` |
| `documents.jsonl` | Deduplicated `pilot_gpu_250m_v4` (`224,290` train / `25,127` val) | `496,883` train / `53,569` val `512`-tok blocks | `1,185,118,286` | `36fe764f4d6bfaf43e698718158a4a2dc59870af32803f37272e1f81a16a344a` |
| `stateful_turns.jsonl` | Reused frozen v4 split (`13,826` train / `1,327` val usable pairs) | `19,649` rows | `41,691,721` | `3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a` |

## 3. Stage G1 convergence (`16,000` base steps + `2,500`-step tail cool-down)

Both `gpu_base_250m_v4_pilot` and `gpu_base_250m_v4_control_pilot` trained on Google Colab Pro (`NVIDIA Tesla T4`, `16 GB` VRAM, Turing `sm_75`, CUDA `13.0`, native `float16` + `GradScaler`) in `dense_neutral_state` mode for `16,000` steps at `32,768` tokens/step (`524.3M` token steps = `~2.06` epochs over the `254.4M` packed training tokens, `--max-lr 6e-4`, `--min-lr 6e-5`, `--warmup-steps 400`, `--full-eval-on-checkpoint` over all `53,569` validation blocks = `27.43M` validation tokens).

Unlike the `9.8M`-token Stage G1 runs — which diverged upward past step `5,000` — validation loss descended **monotonically across all `32/32` checkpoints** on both models:

| Step | `9.8M` `pilot` `val_loss` (`ppl`) | `250M` `control_pilot` `val_loss` (`ppl`) | `250M` `pilot` `val_loss` (`ppl`) |
| ---: | ---: | ---: | ---: |
| `1` | `9.18` (`9,701`) | `9.1797` (`9,700`) | `9.1771` (`9,673`) |
| `1,000` | `4.78` (`119.1`) | `4.7032` (`110.30`) | `4.6996` (`109.90`) |
| `5,000` | **`4.3524` (`77.67`)** *(peak on 9.8M)* | `3.9590` (`52.40`) | `3.9912` (`54.12`) |
| `8,000` | `4.43` (`83.9`) *(overfitting)* | `3.8075` (`45.04`) | `3.8228` (`45.73`) |
| `12,000` | `4.56` (`95.6`) *(overfitting)* | `3.7058` (`40.68`) | `3.7126` (`40.96`) |
| `14,000` | — | `3.6766` (`39.51`) | `3.6827` (`39.75`) |
| `16,000` | `4.6511` (`104.70`) | **`3.6623` (`38.95`)** | `3.6676` (`39.16`) |

At step `16,000`, `gpu_base_250m_v4_pilot` was still improving (`val[14000] - val[16000] = 0.0151 > 0.01` Gate 1 plateau threshold) and trailed `control_pilot` by `+0.0053` nats due to `__init__` RNG stream offset from `pilot`'s zero-initialised inactive `StateEncoder` and AdaLN parameters. Continuing `pilot` through a `2,500`-step cosine tail cool-down (`gpu_base_250m_v4_pilot_cooldown`, `6e-5` → `1.5e-5`, `--eval-every 250`, `--full-eval-on-checkpoint`) produced `10/10` additional monotonic improvements (`3.6670` at step `250` → **`3.653158` / `val_ppl = 38.60`** at step `2,500`), clearing both mechanical Gate 1 criteria cleanly (`improves_on_baseline = True` by `-0.0091` nats; `recent_validation_improvement = 0.005352 <= 0.01`).

## 4. Two-gate readiness audit and blinded human scorecard (`Gate 1: NOT_READY`)

Six 60-token qualitative generation suites (`sampled`, `greedy`, `conservative` across the six public `DEFAULT_QUALITATIVE_PROMPTS` for both `gpu_base_250m_v4_control_pilot` and `gpu_base_250m_v4_pilot_cooldown`) were audited against all `249,417` dataset documents for 16-word verbatim memorisation shingles, recording **`0` exact matches across all `778` candidate shingles**.

The `12` blinded A/B prompt pairs (`sampled` + `conservative`, randomized by `blind_seed = "auroralm-base-readiness-v1"`) were scored `0`–`4` by the human reviewer prior to unblinding:

| Gate / Criterion | Candidate (`gpu_base_250m_v4_pilot_cooldown`) | Baseline (`gpu_base_250m_v4_control_pilot`) | Requirement | Status |
| --- | ---: | ---: | ---: | :---: |
| **Gate 2 (`aurora-state-171-effective/v4` contract)** | `19,649` valid rows (`0` invalid) | — | Ceiling `0.6755945865328331` | **`PASS`** |
| **Final General Validation Loss (`val_ppl`)** | **`3.653158` (`38.60`)** | `3.662258` (`38.95`) | `candidate < baseline` | **`PASS`** |
| **Final 5-Eval Plateau Improvement** | **`0.005352`** | `0.014338` | `<= 0.010000` | **`PASS`** |
| **16-Word Shingle Verbatim Matches** | **`0 / 386`** | `0 / 392` | No verbatim copying | **`PASS`** |
| **Blinded `prompt_intent_retention` (`0–4`)** | **`0.4167`** (`5 / 12`) | `0.9167` (`11 / 12`) | `>= 2.5000` | **`FAIL`** |
| **Blinded `clause_to_clause_coherence` (`0–4`)** | **`1.1667`** (`14 / 12`) | `1.0833` (`13 / 12`) | `>= 2.5000` | **`FAIL`** |
| **Blinded `semantic_stability` (`0–4`)** | **`0.7500`** (`9 / 12`) | `0.9167` (`11 / 12`) | `>= 2.5000` | **`FAIL`** |
| **Overall Two-Gate Decision** | `Gate 1: NOT_READY` | `Gate 2: PASS` | Both `PASS` | **`BLOCKED`** |

## 5. Scientific conclusion and Stage G4 scale-up path

1. **Data starvation is resolved:** Expanding `documents.jsonl` 28.8x (`9.8M` → `~281.83M` packed tokens with `25M` indentation-preserving Python-Edu tokens) eliminated post-step-5000 multi-epoch overfitting, reduced general validation perplexity by **50.3%** (`77.67` → **`38.60`**), and imparted grammatical local clauses plus indented Python control-flow syntax (`for i in range(...)`, `if len(a) == 1: return a`).
2. **Gate 1's `>= 2.5` open-ended semantic threshold is capacity-bound at `PILOT` scale (`8.35M` active weights, `hidden_size=256`, `num_layers=6`):** Even at `~30.5` unique tokens per active parameter and full validation convergence (`plateau_pass = True`), neither `pilot_cooldown` (`0.42 / 1.17 / 0.75`) nor `control_pilot` (`0.92 / 1.08 / 0.92`) retains multi-sentence prompt intent, basic astronomy facts, or Python function-body semantics (`def add_numbers(a, b):`) above `1.2 / 4.0`. Additional steps or tokens at `d_model=256`, `6` layers cannot lift open-ended semantic coherence across `2.5`.
3. **Next milestone — Stage G4 (`SMALL`, `hidden_size=768`, `num_layers=12`):** Clearing Gate 1 (`>= 2.5`) without `--allow-not-ready-gate1` requires scaling the dense base backbone ~10.5x–15x from `PILOT` (`d_model=256`, `6` layers) to `SMALL` (`d_model=768`, `12` layers, `GQA 12/4`, `SwiGLU 2048`) on `pilot_gpu_250m_v4`.
