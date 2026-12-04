"""Tests for separate 11-regulator plumbing through AuroraLM.forward (P2-T03)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from auroralm.config import (
    ACTIVATION_CEILING,
    CONTROL_PILOT,
    REGULATOR_COUNT,
    REGULATOR_NAMES,
    AuroraLMConfig,
)
from auroralm.dataset import prepare_dataset
from auroralm.experts import SparseMoE
from auroralm.NN import AuroraLM
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
    SUPERSEDED_SCHEMA_VERSIONS,
    AuroraState171,
    StateSchemaError,
)


def _tiny_config(*, state_size: int = 4, num_experts: int = 0) -> AuroraLMConfig:
    return AuroraLMConfig(
        name="tiny_regulator_test",
        vocab_size=64,
        context_length=16,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        intermediate_size=32,
        state_size=state_size,
        state_hidden_dim=8 if state_size > 0 else 0,
        num_experts=num_experts,
        top_k_experts=2,
    )


def _canonical_regulator_tensor(batch_size: int = 2) -> torch.Tensor:
    base = [
        0.25,  # tension
        0.80,  # coherence
        0.15,  # sleep_pressure
        0.60,  # salience
        0.40,  # novelty
        0.75,  # confidence
        -0.30,  # dominant_valence in [-1.0, 1.0]
        0.50,  # arousal
        0.55,  # dominance
        0.10,  # withdrawal_signal
        0.90,  # safety_margin
    ]
    assert len(base) == REGULATOR_COUNT == 11
    row = torch.tensor(base, dtype=torch.float32)
    return row.unsqueeze(0).repeat(batch_size, 1)


def test_zero_init_baseline_holds_with_aurora_state_and_regulators() -> None:
    torch.manual_seed(101)
    config = _tiny_config(state_size=4, num_experts=4)
    model = AuroraLM(config).eval()

    tokens = torch.randint(0, config.vocab_size, (2, 8))
    aurora_state = torch.rand(2, EMOTION_COUNT)
    regulators = _canonical_regulator_tensor(batch_size=2)

    with torch.no_grad():
        stateless = model(tokens, None)
        state_only = model(tokens, aurora_state)
        state_and_regulators = model(tokens, aurora_state, regulators)

    assert torch.equal(stateless, state_only)
    assert torch.equal(stateless, state_and_regulators)


def test_regulators_receive_gradients_and_modulate_logits_independently() -> None:
    torch.manual_seed(102)
    config = _tiny_config(state_size=4, num_experts=0)
    model = AuroraLM(config)
    model.train()

    tokens = torch.randint(0, config.vocab_size, (2, 8))
    aurora_state = torch.rand(2, EMOTION_COUNT)
    regulators_a = _canonical_regulator_tensor(batch_size=2)
    regulators_b = torch.zeros_like(regulators_a)
    regulators_b[:, 0] = 0.95  # high tension
    regulators_b[:, 6] = 0.85  # positive dominant_valence

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    for _ in range(4):
        optimizer.zero_grad()
        logits = model(tokens, aurora_state, regulators_a)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = tokens[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, config.vocab_size),
            shift_labels.view(-1),
        )
        loss.backward()
        optimizer.step()

    optimizer.zero_grad()
    logits = model(tokens, aurora_state, regulators_a)
    loss = F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, config.vocab_size),
        tokens[:, 1:].contiguous().view(-1),
    )
    loss.backward()

    assert model.state_encoder is not None
    trunk_linear = model.state_encoder.trunk[0]
    assert isinstance(trunk_linear, nn.Linear)
    assert trunk_linear.weight.grad is not None

    emotion_grad = trunk_linear.weight.grad[:, :EMOTION_COUNT]
    regulator_grad = trunk_linear.weight.grad[:, EMOTION_COUNT:]
    assert emotion_grad.shape[-1] == 171
    assert regulator_grad.shape[-1] == 11
    assert torch.any(emotion_grad != 0.0)
    assert torch.any(regulator_grad != 0.0)

    model.eval()
    with torch.no_grad():
        logits_a = model(tokens, aurora_state, regulators_a)
        logits_b = model(tokens, aurora_state, regulators_b)

    assert not torch.allclose(logits_a, logits_b, atol=1e-6)


def test_moe_forward_passes_regulators_into_routing_pathway() -> None:
    torch.manual_seed(103)
    config = _tiny_config(state_size=4, num_experts=4)
    model = AuroraLM(config)
    for block in model.blocks:
        assert isinstance(block.ffn, SparseMoE)
        block.ffn.router.state_prior_scale = 0.5

    model.eval()
    tokens = torch.randint(0, config.vocab_size, (2, 6))
    aurora_state = torch.zeros(2, EMOTION_COUNT)
    regulators_a = _canonical_regulator_tensor(batch_size=2)
    regulators_b = -regulators_a

    with torch.no_grad():
        _, routing_a = model(tokens, aurora_state, regulators_a, return_routing=True)
        _, routing_b = model(tokens, aurora_state, regulators_b, return_routing=True)

    assert len(routing_a) == config.num_layers
    assert not torch.allclose(
        routing_a[0].router.state_bias,
        routing_b[0].router.state_bias,
    )


def test_regulators_fail_closed_on_missing_state_disabled_state_or_bad_shape() -> None:
    torch.manual_seed(104)
    tokens = torch.randint(0, 64, (2, 6))
    aurora_state = torch.rand(2, EMOTION_COUNT)
    regulators = _canonical_regulator_tensor(batch_size=2)

    pilot_like = AuroraLM(_tiny_config(state_size=4))
    with pytest.raises(ValueError, match="aurora_state is None"):
        pilot_like(tokens, None, regulators)

    with pytest.raises(ValueError, match="leading dimensions"):
        pilot_like(tokens, aurora_state, regulators[:1])

    with pytest.raises(ValueError, match="Expected 11 regulators"):
        pilot_like(tokens, aurora_state, regulators[:, :10])

    control = AuroraLM(
        AuroraLMConfig(
            **{
                **_tiny_config(state_size=4).__dict__,
                "name": "tiny_control",
                "state_size": 0,
                "state_hidden_dim": 0,
            }
        )
    )
    assert CONTROL_PILOT.state_size == 0
    with pytest.raises(ValueError, match="state conditioning is disabled"):
        control(tokens, aurora_state, regulators)


def test_dataset_stateful_turn_and_frozen_ceiling_feed_forward_cleanly() -> None:
    torch.manual_seed(105)
    raw_values = [0.0] * EMOTION_COUNT
    raw_values[0] = ACTIVATION_CEILING

    # Exact ceiling normalises to 1.0; anything above fails closed without clipping.
    valid_state = AuroraState171(
        values=tuple(raw_values),
        captured_at="2026-11-14T12:00:00+00:00",
    )
    normalised = valid_state.normalised_values(
        activation_ceiling=ACTIVATION_CEILING,
        clip=False,
    )
    assert normalised[0] == 1.0

    above_ceiling = list(raw_values)
    above_ceiling[0] = ACTIVATION_CEILING + 1e-6
    overflow_state = AuroraState171(
        values=tuple(above_ceiling),
        captured_at="2026-11-14T12:00:00+00:00",
    )
    with pytest.raises(StateSchemaError, match="exceeds calibration ceiling"):
        overflow_state.normalised_values(
            activation_ceiling=ACTIVATION_CEILING,
            clip=False,
        )

    for legacy_version in SUPERSEDED_SCHEMA_VERSIONS:
        with pytest.raises(StateSchemaError, match="Expected schema"):
            AuroraState171.from_record(
                {
                    "schema_version": legacy_version,
                    "schema_fingerprint": SCHEMA_FINGERPRINT,
                    "captured_at": "2026-11-14T12:00:00+00:00",
                    "source": STATE_SOURCE,
                    "values": [0.0] * EMOTION_COUNT,
                }
            )

    with tempfile.TemporaryDirectory() as tmp:
        sessions = Path(tmp) / "sessions"
        sessions.mkdir()
        regulator_map = {name: 0.25 for name in REGULATOR_NAMES}
        regulator_map["dominant_valence"] = -0.5
        capture_row = {
            "format_version": 1,
            "session_id": "s-regulator-plumbing",
            "timestamp": "2026-11-14T12:00:00+00:00",
            "turn": 1,
            "source": "omi",
            "input_text": "Status check.",
            "output_text": "All regulators isolated and online.",
            "expressed": True,
            "aurora_state": {
                "schema_version": SCHEMA_VERSION,
                "schema_fingerprint": SCHEMA_FINGERPRINT,
                "captured_at": "2026-11-14T12:00:00+00:00",
                "source": STATE_SOURCE,
                "values": raw_values,
            },
            "cognitive_regulators": regulator_map,
        }
        (sessions / "aurora_training_s1.jsonl").write_text(
            json.dumps(capture_row) + "\n",
            encoding="utf-8",
        )
        prepared = prepare_dataset(
            journal_path=None,
            memories_path=None,
            sessions_dir=sessions,
        )
        row = prepared["stateful_turns"][0]

        state_tensor = AuroraState171.from_record(row["aurora_state"]).to_torch(
            activation_ceiling=ACTIVATION_CEILING,
            clip=False,
        )
        reg_tensor = torch.tensor(
            [[row["regulators"][name] for name in REGULATOR_NAMES]],
            dtype=torch.float32,
        )
        model = AuroraLM(_tiny_config(state_size=4)).eval()
        tokens = torch.randint(0, 64, (1, 6))
        with torch.no_grad():
            logits = model(tokens, state_tensor, reg_tensor)
        assert logits.shape == (1, 6, 64)
