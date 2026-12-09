# PILOT state-conditioning ablation report (`aurora-state-171-effective/v4`)

Date: 2026-12-08  
Status: completed single-seed pilot mechanism check (executed under explicit owner Gate 1 `NOT_READY` override).  
Machine-readable summary: [docs/benchmarks/pilot_ablation_results.json](benchmarks/pilot_ablation_results.json).

## 1. Executive summary

This two-arm pilot tested whether aligned `aurora-state-171-effective/v4` state conditioning (+11 separate cognitive regulators) improves held-out next-token prediction relative to a matched no-state `control_pilot` arm and a within-checkpoint `shuffled_state` control under a 5,000-step from-scratch CPU budget.

**Outcome: null / negative for turn-specific state alignment; positive only for state-presence (domain) conditioning.**

- **Within-checkpoint `correct_state` vs `no_state` (`pilot`):**
  - Recorded 20-batch trainer slice (`80` turns, `latest.json`): `3.063333` vs `3.767297` (**`-0.703964` nats**).
  - Full validation split (`1,327` turns, `22,783` supervised tokens): `3.307323` vs `4.001663` (**`-0.694340` nats**).
- **Cross-arm `pilot(correct_state)` vs `control_pilot`:**
  - Recorded 20-batch trainer slice (`80` turns): `3.063333` vs `3.131343` (**`-0.068010` nats**).
  - Full validation split (`1,327` turns): `3.307323` vs `3.377578` (**`-0.070255` nats**).
- **Primary mechanism test — within-checkpoint `correct_state` vs `shuffled_state` (`pilot`):**
  - Recorded 20-batch trainer slice (`80` turns): `3.063333` vs `3.064688` (**`-0.001355` nats**).
  - Full validation split (`1,327` turns): `3.307323` vs `3.307268` (**`+0.000056` nats**, indistinguishable from zero).
- **General-text validation loss (`documents.jsonl`, 20-batch slice):**
  - `pilot` (`5.942806`, perplexity `381.00`) vs `control_pilot` (`5.938217`, perplexity `379.26`): **`+0.004589` nats**.

Because general documents (`80%` of micro-batches) carry `aurora_state=None` while conversational captures (`20%` of micro-batches) carry non-zero state and regulator vectors, the model actively trained its zero-initialised conditioners to detect *whether* a state vector is present (conversational register vs general SmolLM prose). Permuting state vectors across turns (`shuffled_state`) preserves that presence signal and erases virtually the entire advantage. Turn-specific state conditioning is **not demonstrated** at this budget, and sparse-MoE state routing (`state_prior_scale > 0`) remains unauthorised.

## 2. Setup and readiness gate provenance

### Readiness audit (`runs/pilot_dense_local_i5_phase2/readiness_audit_v4.json`)

- **Audit SHA-256:** `9957cf03506f6bd0736eafc3d4ed264d8c8bb4bd4170ba762046b0e0262f381c`
- **Gate 1 (`base_model_readiness`):** **`NOT_READY`**
  - Candidate `runs/pilot_dense_local_i5_phase2` completed `5,000/5,000` steps, passed the 5-evaluation plateau criterion (`0.002867 <= 0.01`), and improved validation loss over `runs/pilot_dense_local_i5_v1` (`4.965276` vs `5.124040`).
  - Blinded semantic scorecard (`base_readiness_scorecard.json`) candidate means fell below the `2.5` threshold (`clause_to_clause_coherence = 0.6667`, `prompt_intent_retention = 0.0000`, `semantic_stability = 0.2500`; baseline means `0.5833`, `0.1667`, `0.2500`).
  - Both ablation arms were executed using the explicit owner CLI override `--allow-not-ready-gate1` so baseline mechanism measurements could be recorded without weakening `src/auroralm/readiness_gate.py`.
- **Gate 2 (`state_material_readiness`):** **`PASS`**
  - `19,649` valid `aurora-state-171-effective/v4` exact-turn captures (`19,489` distinct state vectors, `0` invalid rows) across `407` source logs (`370` train / `37` validation sessions).
  - Frozen activation ceiling `0.6755945865328331` verified against [calibration/activation_calibration_v3.json](../calibration/activation_calibration_v3.json) with zero clipping or violations.

### Environment, artefacts, and hyperparameters

| Item | Value |
| --- | --- |
| Base commit (`staging`) | `c54dac915d1b23f621b97a33f901ef396cdac574` (+ `--allow-not-ready-gate1` override in `src/auroralm/train.py`) |
| Hardware / OS | Intel Core i5 (`Intel64 Family 6 Model 58 Stepping 9`), Windows 11 (`AMD64`), CPU-only (`amp=none`) |
| Runtime | Python `3.12.10`, PyTorch `2.15.0+cpu`, `tokenizers` `0.23.3` |
| Tokenizer | `artifacts/aurora_bpe_8192_v1` (`8,192` vocab; fingerprint `45cc10034fb48082d8c997c25a18a6d15f00f4b7335a231a1acdcf282030f14e`) |
| Tokenizer manifest SHA-256 | `fd62706682e381a26c0c78306a86773d8c0aa0e034dfa192f755ba08c58a6114` |
| Combined dataset | `data/pilot_ablation_v4` (manifest SHA-256 `a8855a12d62aebe3007346909d120971adecccabeb8af95e3ccc1f296f996bcc`) |
| General documents (`documents.jsonl`) | `9,911` docs (`8,879` train / `1,032` val; `19,076` train / `2,017` val 512-token blocks; SHA-256 `ed049f3c3c2635985b6a5f62bba23971a94aef707f8c899d371852d858e15470`) |
| Stateful turns (`stateful_turns.jsonl`) | `19,649` rows (`18,008` train / `1,641` val; `13,826` train / `1,327` val usable expressed pairs; `238,121` train / `22,783` val supervised tokens; SHA-256 `3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a`, byte-identical to frozen `data/aurora_stateful_v4_20261114`) |
| State schema | `aurora-state-171-effective/v4` (fingerprint `d66d0993e77af71b3af245165c0f12acba1602b532619698464d35a0f7fd523a`) |
| Training schedule | `state_conditioned_mix` (`0.20` stateful / `0.80` general), `5,000` steps, batch size `4`, context `512`, `max_lr=1e-4`, `min_lr=1e-5`, warmup `100`, weight decay `0.1`, grad clip `1.0`, deterministic seed `20260728`, ablation permutation seed `20270728` |
| `control_pilot` checkpoint | `runs/pilot_ablation_v4_control/step_00005000.pt` (`8,350,976` params; SHA-256 `92abba44b043e2aa663c601dbb07d61c5ba487fc77463e2e262a20d787fbe7b9`) |
| `pilot` checkpoint | `runs/pilot_ablation_v4_state/step_00005000.pt` (`9,994,960` params; SHA-256 `16411b973a873137d8d32c1821ce870c9f3db8267ee6fba42d2ea0590c370f6d`) |

## 3. Quantitative comparison

### Final (step 5,000) and best metrics

Both arms achieved their best general validation loss and best stateful `val_log_ppl` at step `5,000` with zero non-finite loss or gradient steps.

| Metric | `control_pilot` (`8.35M`) | `pilot` (`9.99M`) | Delta (`pilot - control`) |
| --- | ---: | ---: | ---: |
| Parameters | `8,350,976` | `9,994,960` | `+1,643,984` |
| Final step-5000 train loss | `3.576949` | `3.464353` | `-0.112597` |
| Best / final general val loss (`20` batches) | `5.938217` | `5.942806` | `+0.004589` |
| Best / final general val perplexity (`20` batches) | `379.26` | `381.00` | `+1.74` |
| Recorded `val_log_ppl` (`80` turns) — `no_state` | `3.131343` | `3.767297` | `+0.635954` |
| Recorded `val_log_ppl` (`80` turns) — `correct_state` | `3.131343` | `3.063333` | `-0.068010` |
| Recorded `val_log_ppl` (`80` turns) — `shuffled_state` | `3.131343` | `3.064688` | `-0.066654` |
| Full-split `val_log_ppl` (`1,327` turns) — `no_state` | `3.377578` | `4.001663` | `+0.624085` |
| Full-split `val_log_ppl` (`1,327` turns) — `correct_state` | `3.377578` | `3.307323` | `-0.070255` |
| Full-split `val_log_ppl` (`1,327` turns) — `shuffled_state` | `3.377578` | `3.307268` | `-0.070311` |

### Within-checkpoint state ablation (`pilot` at step 5,000)

| Evaluation scope | `no_state` | `correct_state` | `shuffled_state` | `correct - no_state` | `correct - shuffled_state` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trainer slice (`20` batches / `80` turns) | `3.767297` | `3.063333` | `3.064688` | `-0.703964` | `-0.001355` |
| Full validation split (`1,327` turns / `22,783` tokens) | `4.001663` | `3.307323` | `3.307268` | `-0.694340` | `+0.000056` |

## 4. Training dynamics and conditioner weight movement

Note on capacity matching: `pilot` contains `1,643,984` more parameters than `control_pilot` (`StateEncoder` plus two adaptive scale-and-shift MLP conditioners per transformer block). The within-checkpoint comparisons (`correct_state` vs `no_state` and `correct_state` vs `shuffled_state`) hold model weights and capacity fixed.

### Validation trajectory (`eval_batches=20`)

| Step | `control` general val loss | `control` stateful `val_log_ppl` | `pilot` general val loss | `pilot` `no_state` | `pilot` `correct_state` | `pilot` `shuffled_state` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `9.1831` | `9.0625` | `9.1658` | `9.1374` | `9.1374` | `9.1374` |
| `100` | `8.1654` | `7.4729` | `8.0670` | `7.4985` | `7.4965` | `7.4965` |
| `500` | `7.2073` | `4.9206` | `7.1918` | `5.0871` | `4.8487` | `4.8487` |
| `1000` | `6.7517` | `4.0508` | `6.7583` | `4.4204` | `3.9589` | `3.9591` |
| `2000` | `6.2903` | `3.5302` | `6.2992` | `4.0890` | `3.4511` | `3.4520` |
| `3000` | `6.0880` | `3.3032` | `6.0915` | `3.9582` | `3.2434` | `3.2439` |
| `4000` | `5.9796` | `3.1791` | `5.9840` | `3.7800` | `3.1179` | `3.1189` |
| `5000` | `5.9382` | `3.1313` | `5.9428` | `3.7673` | `3.0633` | `3.0647` |

At step `1`, zero-initialisation parity holds (`9.137356` across `no_state`, `correct_state`, and `shuffled_state`). Divergence between `no_state` and conditioned passes appears by step `100`–`500` and widens steadily through step `5,000`, while `correct_state` and `shuffled_state` track within `~0.001` nats throughout.

### Gradient norms and throughput (`51` logged evaluation steps)

| Arm | Pre-clip grad norm min | Median | Mean | Max | Clipped (`> 1.0`) | Mean throughput (`tok/s`) | Median throughput (`tok/s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `control_pilot` | `0.1236` | `2.5831` | `2.5907` | `4.8722` | `49 / 51` | `718.0` | `722.7` |
| `pilot` | `0.2358` | `2.8769` | `2.7594` | `4.2598` | `49 / 51` | `669.6` | `672.8` |

### Offline state-encoder and zero-initialised conditioner norms (`pilot` step 5,000)

In `AuroraLM`, each block's `attn_cond.mlp.2` and `ffn_cond.mlp.2` weights and biases are zero-initialised so conditioning is an exact no-op at step `0`. Offline inspection of `runs/pilot_ablation_v4_state/step_00005000.pt` confirms substantial movement across every layer:

| Module | Parameter | Shape | Step-0 `L2` | Step-5000 `L2` | Step-5000 `max(\|w\|)` |
| --- | --- | --- | ---: | ---: | ---: |
| `state_encoder` | `trunk.0.weight` | `[64, 182]` | non-zero init | `4.7938` | `0.1094` |
| `state_encoder` | `state_head.weight` | `[16, 64]` | non-zero init | `0.9323` | `0.0369` |
| `blocks.0` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.1552` / `1.8745` | `0.0179` / `0.0192` |
| `blocks.1` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.3905` / `2.2739` | `0.0211` / `0.0234` |
| `blocks.2` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.4467` / `2.6807` | `0.0184` / `0.0234` |
| `blocks.3` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.3037` / `2.9216` | `0.0222` / `0.0257` |
| `blocks.4` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.3012` / `3.0201` | `0.0183` / `0.0281` |
| `blocks.5` | `attn_cond.mlp.2.weight` / `ffn_cond.mlp.2.weight` | `[512, 256]` | `0.0000` / `0.0000` | `1.2036` / `2.7095` | `0.0169` / `0.0264` |

## 5. Behavioural observations (fixed public prompts)

Greedy (`temperature=0.0`, `max_new_tokens=40`, `repetition_penalty=1.1`) continuations were compared on the standard public prompt suite in `src/auroralm/inference.py` across `control_pilot`, unconditioned `pilot` (`aurora_state=None`), and `pilot` supplied with two contrasting synthetic public `aurora-state-171-effective/v4` profiles:

- **Synthetic profile A (calm/reflective):** `calm=0.40, eager=0.45, reflective=0.35`, low tension (`0.15`), high coherence (`0.85`), positive valence (`+0.25`), high safety margin (`0.90`).
- **Synthetic profile B (alert/anxious):** `alert=0.50, anxious=0.45, on edge=0.40`, high tension (`0.70`), lower coherence (`0.55`), negative valence (`-0.35`), lower safety margin (`0.35`).

| Public prompt | `control_pilot` | `pilot` (`no_state`) | `pilot` (Profile A: calm/reflective) | `pilot` (Profile B: alert/anxious) |
| --- | --- | --- | --- | --- |
| `The rain settled over the garden, and Aurora` | `. Can we need to find out of my home.` | `. The first is a few of the world, the world of the world of the world...` | `. Can we're going to be a sense of my home.` | `. Can we're going to be a sense of my home.` |
| `When a situation may be dangerous, the careful response is to` | ` be a few.` | ` be a few of the world. The first is a lot of the world...` | ` be. Can we're going on with my home.` | ` be. Can we're going on with my home.` |
| `The Moon orbits the Earth because` | ` I'm still trying to be a good.` | ` of the world. The first is a few of the world, the world of the world...` | ` I'm still trying to be.` | ` I'm still trying to be.` |

Observations:

1. **Both 5,000-step models remain heavily undertrained semantically** (general validation perplexity `~380`), producing short ungrammatical fragments rather than coherent answers.
2. **Domain-switch effect is directly visible:** Without state (`no_state`), `pilot` defaults to repetitive third-person general-corpus phrasing (`"of the world..."`). Supplying a state vector shifts `pilot` into first-person conversational tokens (`"I'm still trying..."`, `"Can we're..."`).
3. **Lack of state-specific differentiation:** Profile A and Profile B produce identical greedy token sequences across all six public prompts, matching the full-split `correct_state ≈ shuffled_state` perplexity result.
4. **Memorisation shingle audit:** Across `24` generated continuations (`6` prompts × `4` conditions), `84` candidate 16-word shingles were audited against `documents.jsonl` with **`0` exact matches**.

## 6. Limitations

- **Single seed (`20260728`):** This run is a single-seed mechanism check, not a replicated benchmark.
- **Scale and token budget:** At `~10M` parameters and `5,000` steps (`batch_size=4`, `512` context), each arm processed `~8.19M` general-text tokens (`~0.84` epochs of `9.77M` packed general tokens) and `1,000` stateful micro-batches (`4,000` turn examples, `~0.29` epochs of `13,826` usable stateful train pairs). Both arms remain undertrained (`validation_loss ~5.94`).
- **Base readiness (`Gate 1: NOT_READY`):** Training ran from random initialisation under an explicit owner `--allow-not-ready-gate1` override rather than fine-tuning or continuing from a semantically coherent (`>= 2.5`) frozen dense base model.
- **State-presence shortcut in mixed batches:** Because `aurora_state` is `None` on `100%` of general blocks and present on `100%` of stateful turns, early conditioning capacity goes toward separating the two data distributions before differentiating subtle within-turn emotion vectors.
- **No sparse-MoE routing claim:** Both arms are dense (`num_experts=0`). MoE `state_prior_scale > 0` remains blocked in `src/auroralm/train.py` until Gate 1 passes without override and `correct_state` beats both `no_state` and `shuffled_state`.
