# AuroraLM

[![CI](https://github.com/oanewman26-dot/AuroraLM/actions/workflows/ci.yml/badge.svg)](https://github.com/oanewman26-dot/AuroraLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## What it is

AuroraLM is an experimental decoder-only language model designed to receive
Aurora's live cognitive state as a real model input, rather than reducing that
state to descriptive prompt text.

The project asks a focused research question:

> Can a versioned 171-dimensional state signal improve model behaviour or
> expert-routing efficiency when compared with no state and shuffled-state
> controls?

Aurora's memory, appraisal, values, world model and action controls remain
outside the language model. AuroraLM is intended to be a replaceable voice
component within that wider system, not the whole mind.

> **Status:** research prototype. The public repository contains the runnable
> dense (`PILOT` / `CONTROL_PILOT`) and 8-expert Top-2 Sparse-MoE (`MOE_PILOT`)
> transformer core with function-preserving dense-to-MoE sparse upcycling, the
> `aurora-state-171-effective/v4` state and 11-regulator contract, frozen
> tokenizer and activation-calibration artefacts, the Google Colab T4 GPU
> execution runner, 220 automated contract and policy tests, replicated
> 3-seed dense ([docs/STAGE_G2_ABLATION_REPORT.md](docs/STAGE_G2_ABLATION_REPORT.md)),
> from-scratch Sparse-MoE ([docs/STAGE_G3_MOE_ABLATION_REPORT.md](docs/STAGE_G3_MOE_ABLATION_REPORT.md)),
> and upcycled Sparse-MoE ([docs/STAGE_G3_5_UPCYCLED_MOE_REPORT.md](docs/STAGE_G3_5_UPCYCLED_MOE_REPORT.md))
> ablation reports, and the `250M`-token Stage G1 convergence & Gate 1
> capacity-floor report ([docs/STAGE_G1_250M_READINESS_REPORT.md](docs/STAGE_G1_250M_READINESS_REPORT.md)).
> It does not ship pretrained model weights or claim
> production readiness. See [docs/STATUS.md](docs/STATUS.md) and
> [research boundaries](docs/EXPERIMENTAL_PLAN.md#research-boundaries).

## Architecture overview

```mermaid
flowchart LR
    A["Aurora cognitive systems"] --> B["AuroraState171 (171-dim)"]
    R["11 separate cognitive regulators<br/>(zero-filled when omitted)"] --> C["StateEncoder"]
    B --> C
    C --> D["16-dimensional state latent"]
    C -. "bounded routing prior (MoE)" .-> F
    T["Token IDs"] --> E["Token embeddings"]
    E --> F["6 transformer blocks<br/>(dense SwiGLU or 8x Top-2 MoE)"]
    D --> F
    F --> G["RMSNorm"]
    G --> H["Vocabulary logits"]
```

The state encoder runs once per forward pass. Its compact latent is then
broadcast into the attention and feed-forward branches of every transformer
block through zero-initialised scale-and-shift conditioners.

This gives the project two important experimental properties:

1. At initialisation, random state and no state produce identical logits.
2. `CONTROL_PILOT` uses the same base architecture with state conditioning
   disabled, providing a clean comparison model.

The default `PILOT` path is dense (`9,994,960` parameters; full settings in
[docs/PILOT_CONFIGURATION.md](docs/PILOT_CONFIGURATION.md)). Sparse MoE
mechanics (`MOE_PILOT`, `32,199,944` parameters across 8 SwiGLU experts with
causal Top-2 dispatch) are active when `num_experts > 0`; positive state-prior
routing (`state_prior_scale > 0`) is gated on both the two-gate readiness
report and a verified dense ablation receipt proving `correct_state` beats
`no_state` and `shuffled_state`.

### Why structured state instead of prompt text?

A prompt can describe an internal state, but the model may ignore it, imitate
its language without using the signal, or confuse the description with user
content.

AuroraLM instead defines the state as a versioned numerical contract,
`aurora-state-171-effective/v4`. Aurora produces the state and owns the
schema; AuroraLM consumes it:

- each of the 171 values is an effective value: the strongest present evidence
  for that emotion (fresh activation or established slow mood) multiplied by
  Aurora's learned weight for the node;
- the 171 emotion dimensions have a fixed order;
- missing nodes are represented explicitly as zero;
- invalid, negative and non-finite values are rejected;
- serialised records include a schema version and fingerprint;
- training and inference can reject incompatible state layouts;
- records of the superseded versions (`aurora-state-171/v1` raw activations,
  `aurora-state-171x2/v2`, `aurora-state-171-weighted/v3`) are rejected, not
  converted, because their values mean something different;
- one fixed calibration ceiling preserves the difference between quiet and
  intense states.

The 11 regulator values remain separate from the 171 emotion nodes so signals
such as tension, coherence, sleep pressure and confidence cannot be mistaken
for emotions.

The schema is published as a versioned artifact,
[docs/contracts/aurora-state-171-effective-v4.json](docs/contracts/aurora-state-171-effective-v4.json),
carried unchanged in both repositories. `tests/test_shared_state_contract.py`
checks this repository's definitions against it, and the Aurora repository
has a test of the same name.

`activation_calibration.py` validates every state record and publishes only
aggregate statistics and source digests; raw logs and conversation text
remain outside Git. Training and readiness checks reject, rather than clip, a
future score above the frozen ceiling.

The v4 ceiling is frozen at `0.6755945865328331`, the maximum positive
effective value in 19,649 genuine v4 captures (250,412 active values across
407 session logs), recorded in `calibration/activation_calibration_v3.json`.
The two earlier receipts, with a ceiling of `0.88`, were measured on
`aurora-state-171/v1` raw activations and are kept as records only. Datasets
and checkpoints built on v1 records are rejected on load and must be rebuilt
from v4 captures.

## Quick start

### 1. Clone and create an environment

```bash
git clone https://github.com/oanewman26-dot/AuroraLM.git
cd AuroraLM
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The source lives in `src/auroralm/`; the editable install makes the
`auroralm` package importable from anywhere in the environment.

### 2. Run a model forward pass

```python
import torch

from auroralm.config import PILOT
from auroralm.NN import AuroraLM

model = AuroraLM(PILOT)
tokens = torch.randint(0, PILOT.vocab_size, (2, 32))
aurora_state = torch.zeros(2, 171)

with torch.no_grad():
    logits = model(tokens, aurora_state)

print(logits.shape)  # torch.Size([2, 32, 8192])
```

This verifies the architecture only. Randomly initialised logits are not useful
language generation.

### 3. Use the tokenizer CLI

Train an 8,192-token byte-level BPE tokenizer from clean UTF-8 text:

```bash
python -m auroralm.tokenizer train \
  --input corpus.txt \
  --output artifacts/aurora_bpe_8192_v1 \
  --vocab-size 8192 \
  --min-frequency 2
```

Inspect a saved artefact:

```bash
python -m auroralm.tokenizer inspect artifacts/aurora_bpe_8192_v1
```

Encode a short string:

```bash
python -m auroralm.tokenizer encode artifacts/aurora_bpe_8192_v1 "Aurora notices the change."
```

Training corpora, private journals, checkpoints and generated artefacts should
be reviewed carefully and kept out of commits unless they are intentionally
licensed and suitable for publication.

To regenerate the privacy-safe activation receipt from private Aurora logs:

```bash
python -m auroralm.activation_calibration \
  --sessions-dir /path/to/aurora/session_logs \
  --output calibration/activation_calibration_v4.json
```

## Tests

```bash
python -m pytest -q
```

The suite runs on CPU, needs no network and no private data. One marker is
registered in `pyproject.toml`: `slow`, deselected with `-m "not slow"`.

The architecture and MoE suites can also be run without pytest:

```bash
python tests/test_smoke.py
python -m unittest discover -s tests -p "test_moe*.py" -q
python -m unittest discover -s tests -p "test_experts.py" -q
```

CI (`.github/workflows/ci.yml`) runs the full set of checks on Python 3.12,
and they can be run locally the same way:

```bash
python -m pip check
python -m ruff format --check .
python -m ruff check .
python -m mypy
python -m compileall -q .
python -m pytest -q
```

`python -m pre_commit install` registers the same checks as commit and push
hooks. Contribution rules are in [CONTRIBUTING.md](CONTRIBUTING.md); rules for
automated agents are in [AGENTS.md](AGENTS.md).

## Repo layout

| Path | Purpose |
| --- | --- |
| `src/auroralm/NN.py` | Top-level `AuroraLM` model |
| `src/auroralm/config.py` | Dense, MoE, compute-ladder and stateless control contracts |
| `src/auroralm/state_schema.py` | Canonical 171-dimensional state schema |
| `src/auroralm/state_encoder.py` | State compression and optional routing-prior head |
| `src/auroralm/activation_calibration.py` | Privacy-safe activation-ceiling calibration |
| `calibration/activation_calibration_v3.json` | Frozen aggregate calibration receipt for the v4 schema (v1 and v2 are kept, measured on the superseded v1 schema) |
| `docs/contracts/aurora-state-171-effective-v4.json` | Published state schema, identical in the Aurora repository |
| `src/auroralm/transformer_block.py` | Pre-norm residual block with state conditioning |
| `src/auroralm/moe_router.py` | Bounded-state token router and routing losses |
| `src/auroralm/experts.py` | Sparse SwiGLU dispatch, capacity handling and telemetry |
| `src/auroralm/rotary_position_embedding.py` | RoPE and grouped-query attention |
| `src/auroralm/rms_norm.py` | RMSNorm implementation |
| `src/auroralm/feedforward.py` | SwiGLU feed-forward layer |
| `src/auroralm/tokenizer.py` | Byte-level BPE training, loading and encoding CLI |
| `src/auroralm/dataset.py` | Deterministic, privacy-conscious dataset preparation |
| `src/auroralm/smollm_sampler.py` | Deterministic sampler for bounded public-corpus and Python-Edu slices |
| `src/auroralm/train.py` | Deterministic dense and Sparse-MoE trainer, dense-to-MoE sparse upcycling, conditioning dropout, receipt gates and resume-exact checkpointing |
| `src/auroralm/inference.py` | Strict checkpoint loading, qualitative audit suites and hot-swappable loopback HTTP server |
| `src/auroralm/readiness_gate.py` | Two-gate readiness audit before state-conditioned experiments |
| `artifacts/aurora_bpe_8192_v1/` | Versioned tokenizer artefact |
| `scripts/colab_runner.py` | Disconnect-resilient Google Colab T4/L4/A100 bootstrap, pre-flight, NVMe staging and resume runner |
| `scripts/check_commit.py` | Commit-subject check used by CI and the commit hook |
| `scripts/venv_hook.py` | Runs local git hook tools from `.venv` regardless of `PATH` |
| `tests/` | 220-test suite covering architecture, contracts, training, MoE, Colab tooling and repository policy |
| `tests/test_smoke.py` | Ten model and architecture checks |
| `tests/test_tokenizer.py` | Nine tokenizer contract checks |
| `tests/test_moe_router.py` | Six router checks |
| `tests/test_experts.py` | Five sparse-dispatch checks |
| `tests/test_moe_integration.py` | Eight end-to-end MoE and sparse-upcycling compatibility checks |
| `docs/` | Status, GPU schedule, ablation reports ([benchmarks/](docs/benchmarks/)), configuration and roadmap; indexed in [docs/README.md](docs/README.md) |

## Roadmap and status

The current milestone and dated verification record live in
[docs/STATUS.md](docs/STATUS.md), and the four-stage Google Colab GPU runbook
is in [docs/GPU_TRAINING_SCHEDULE.md](docs/GPU_TRAINING_SCHEDULE.md):

- **Baseline CPU pilot ([docs/PILOT_ABLATION_REPORT.md](docs/PILOT_ABLATION_REPORT.md)):**
  5,000-step single-seed from-scratch CPU check (`val_ppl ~380`, `0%`
  conditioning dropout); identified the 1-bit state-presence shortcut with null
  aligned-vs-shuffled turn differentiation (`+0.000056` nats).
- **Stage G2 — replicated 3-seed GPU dense state-conditioning ablation
  ([docs/STAGE_G2_ABLATION_REPORT.md](docs/STAGE_G2_ABLATION_REPORT.md)):**
  initialised from converged Stage G1 Tesla T4 checkpoints (`step_00005000.pt`,
  `val_ppl 77.67` vs `83.51` control) with `--state-conditioning-dropout 0.30`
  and full `1,327`-turn checkpoint evaluations under `--allow-not-ready-gate1`
  on the `9.8M`-token general base. All `3/3` seeds achieved
  `correct_state < shuffled_state < no_state` and
  `pilot(correct_state) < control_pilot` (`mean correct - shuffled = -0.008478`
  nats, `mean correct - no_state = -0.018180` nats) without degrading general
  validation perplexity (`76.94`), passing `validate_dense_ablation_receipt` on
  all 3 seeds.
- **Stage G3 — replicated 3-seed GPU Sparse-MoE state-prior routing ablation
  ([docs/STAGE_G3_MOE_ABLATION_REPORT.md](docs/STAGE_G3_MOE_ABLATION_REPORT.md)):**
  trained `MOE_PILOT` (`32,199,944` parameters, 8 experts, Top-2 causal
  dispatch) from random initialisation for `6,000` steps across 3 seeds
  (`--state-prior-scale 0.0` vs `0.15`). All 36 MoE layers converged with zero
  router collapse (`mean_router_entropy` `1.963`–`1.979` vs `ln(8) = 2.079`),
  `correct_state < shuffled_state` held on `6/6` runs, and `--state-prior-scale
  0.15` edged out `0.0` on `3/3` seeds (`mean -0.000296` nats).
- **Stage G3.5 — replicated 3-seed GPU dense-to-MoE sparse-upcycled routing
  ablation ([docs/STAGE_G3_5_UPCYCLED_MOE_REPORT.md](docs/STAGE_G3_5_UPCYCLED_MOE_REPORT.md)):**
  upcycled `MOE_PILOT` directly from Stage G1 `step_00005000.pt` (`val_ppl
  77.67`) via `--upcycle-dense-to-moe` for `4,000` steps across 3 seeds.
  Sparse upcycling cut `correct_state` validation log-perplexity to `2.0220`
  (`7.554` ppl) — beating from-scratch Stage G3 MoE by `-0.201` nats (`-18.2%`
  ppl) and pretrained dense Stage G2 `PILOT` by `-0.102` nats (`-9.7%` ppl)
  while preserving general fluency (`val_ppl 77.38`) and widening turn-specific
  `correct_state < shuffled_state` separation by `+73%` (`mean -0.0147` nats
  across `6/6` runs), whereas additive sequence-uniform `state_prior_scale=0.15`
  was null versus `0.0` (`+0.000422` nats mean) on top of pre-router AdaLN
  conditioning.
- **Stage G1 (`250M`-token upgrade) & Gate 1 capacity-floor audit
  ([docs/STAGE_G1_250M_READINESS_REPORT.md](docs/STAGE_G1_250M_READINESS_REPORT.md)):**
  expanded general pretraining `28.8x` (`~281.83M` packed tokens: `175M`
  FineWeb-Edu, `50M` Cosmopedia-v2, and `25M` SWH-hydrated Python-Edu),
  eliminating post-step-5000 overfitting across `16,000 + 2,500` steps and
  halving general validation perplexity (`77.67` → `38.60`, `0 / 778` 16-word
  shingle matches, `Gate 2: PASS`). Blinded human Gate 1 scoring (`0.42 / 1.17 /
  0.75` candidate vs `>= 2.5` threshold; `Gate 1: NOT_READY`) demonstrated that
  open-ended multi-clause semantic coherence at `~30.5` unique tokens/parameter
  is strictly capacity-bound by `PILOT`'s `8.35M`-parameter (`d_model=256`,
  `6`-layer) backbone rather than data-starved.

The experimental design and research boundaries are in
[docs/EXPERIMENTAL_PLAN.md](docs/EXPERIMENTAL_PLAN.md), and the longer
architectural roadmap is in
[AuroraLM - State-Driven MoE Roadmap](./docs/AuroraLM%20-%20State-Driven%20MoE%20Roadmap.txt).

Next public milestones for Stage G4 (`SMALL`, `d_model=768`, `12` layers):

- wire `SMALL` and its stateless `CONTROL_SMALL` counterpart into the training
  CLI and pretrain on `pilot_gpu_250m_v4` to test clearing Readiness Gate 1
  (`>= 2.5`) without `--allow-not-ready-gate1`;
- replicate dense state-conditioning and sparse-upcycled MoE ablations on the
  Gate-1-cleared `SMALL` backbone.

## License and contact

AuroraLM's original source code and documentation are copyright 2026 Omari
Newman and licensed under the [Apache License 2.0](LICENSE). See
[NOTICE](NOTICE) for attribution.

Third-party libraries, datasets and generated artefacts retain their own terms.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the current dependency,
corpus and artefact scope. This repository does not release pretrained model
weights.

Citation metadata is available in [CITATION.cff](CITATION.cff).

Built by [Omari Newman](https://www.linkedin.com/in/omari-newman/).

- GitHub: [@oanewman26-dot](https://github.com/oanewman26-dot)
- LinkedIn: [linkedin.com/in/omari-newman](https://www.linkedin.com/in/omari-newman/)
