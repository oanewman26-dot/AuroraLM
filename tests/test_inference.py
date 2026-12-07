import hashlib
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

from auroralm.config import (
    ACTIVATION_CEILING,
    REGULATOR_NAMES,
    AuroraLMConfig,
)
from auroralm.inference import (
    STATE_CONDITIONED_MIX_MODE,
    GenerationSettings,
    InferenceContractError,
    _current_runtime_contract,
    audit_exact_shingles,
    create_inference_server,
    generate,
    load_inference_session,
    validate_generation_settings,
    validate_loopback_host,
)
from auroralm.NN import AuroraLM
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    AuroraState171,
)
from auroralm.tokenizer import BOS_TOKEN_ID, PAD_TOKEN_ID, UNK_TOKEN_ID, AuroraTokenizer


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tiny_config() -> AuroraLMConfig:
    return AuroraLMConfig(
        name="inference_test_tiny",
        vocab_size=280,
        context_length=8,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_kv_heads=1,
        intermediate_size=32,
        state_size=0,
        state_hidden_dim=0,
        num_experts=0,
    )


def _tiny_moe_config() -> AuroraLMConfig:
    return AuroraLMConfig(
        name="inference_test_moe",
        vocab_size=280,
        context_length=8,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_kv_heads=1,
        intermediate_size=32,
        state_size=8,
        state_hidden_dim=16,
        num_experts=4,
        top_k_experts=2,
        state_prior_scale=0.5,
    )


def _valid_v4_payload(*, active_value: float = 0.25) -> dict[str, Any]:
    values = [0.0] * EMOTION_COUNT
    values[0] = active_value
    values[18] = active_value * 0.5
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "values": values,
    }


def _valid_regulators(
    *, tension: float = 0.2, valence: float = 0.4
) -> dict[str, float]:
    regulators = {name: 0.3 for name in REGULATOR_NAMES}
    regulators["tension"] = tension
    regulators["dominant_valence"] = valence
    return regulators


def _save_moe_checkpoint(
    checkpoint_path: Path,
    tokenizer: AuroraTokenizer,
    *,
    seed: int,
    completed_steps: int,
) -> tuple[AuroraLMConfig, str]:
    config = _tiny_moe_config()
    torch.manual_seed(seed)
    model = AuroraLM(config)
    assert model.state_encoder is not None
    with torch.no_grad():
        model.state_encoder.state_head.weight.fill_(0.35)
        assert model.state_encoder.routing_head is not None
        model.state_encoder.routing_head.weight.fill_(0.25)
        for block in model.blocks:
            for attr in ("attn_cond", "ffn_cond"):
                conditioner = getattr(block, attr)
                assert conditioner is not None
                conditioner.mlp[-1].weight.fill_(0.30)

    payload = {
        "checkpoint_format_version": 1,
        "completed_steps": completed_steps,
        "contract": {
            "runtime_contract": _current_runtime_contract(),
            "model_config": config.__dict__,
            "contracts": {
                "training_mode": STATE_CONDITIONED_MIX_MODE,
                "tokenizer_fingerprint": tokenizer.fingerprint,
                "state_schema_version": SCHEMA_VERSION,
                "state_schema_fingerprint": SCHEMA_FINGERPRINT,
            },
        },
        "model_state": model.state_dict(),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    return config, _sha256(checkpoint_path)


def _write_champion_manifest(
    champion_dir: Path,
    checkpoint_name: str,
    sha256_hex: str,
    *,
    step_id: str,
) -> Path:
    manifest_path = champion_dir / "champion.json"
    temporary = champion_dir / ".champion.json.tmp"
    payload = {
        "format_version": 1,
        "checkpoint": checkpoint_name,
        "sha256": sha256_hex,
        "source_step_id": step_id,
        "training_mode": STATE_CONDITIONED_MIX_MODE,
        "schema_version": SCHEMA_VERSION,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "target_val_log_ppl": 3.25,
    }
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path


def _write_fixture(root: Path) -> tuple[Path, Path, AuroraTokenizer]:
    tokenizer_dir = root / "tokenizer"
    run_dir = root / "run"
    run_dir.mkdir(parents=True)
    training_texts = [
        "Aurora notices rain, uncertainty, and the quiet garden.",
        "A model continues text one token at a time.",
        "Unicode remains whole: café, naïve, stars ✨, and an em dash —.",
    ] * 30
    tokenizer = AuroraTokenizer.train(
        training_texts,
        vocab_size=280,
        min_frequency=1,
        show_progress=False,
        length=len(training_texts),
    )
    tokenizer.save(tokenizer_dir)

    config = _tiny_config()
    torch.manual_seed(91)
    model = AuroraLM(config)
    checkpoint = {
        "checkpoint_format_version": 1,
        "completed_steps": 7,
        "contract": {
            "runtime_contract": _current_runtime_contract(),
            "model_config": config.__dict__,
            "contracts": {
                "training_mode": "dense_neutral_state",
                "tokenizer_fingerprint": tokenizer.fingerprint,
                "state_schema_version": SCHEMA_VERSION,
                "state_schema_fingerprint": SCHEMA_FINGERPRINT,
            },
        },
        "model_state": model.state_dict(),
    }
    checkpoint_path = run_dir / "step_00000007.pt"
    torch.save(checkpoint, checkpoint_path)
    (run_dir / "latest.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint_path.name,
                "completed_steps": 7,
                "sha256": _sha256(checkpoint_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return run_dir, tokenizer_dir, tokenizer


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = json.loads(err.read().decode("utf-8"))
        return err.code, body


class TestInference(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run_dir, self.tokenizer_dir, self.tokenizer = _write_fixture(self.root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _load(self):
        return load_inference_session(
            self.run_dir,
            self.tokenizer_dir,
            device=torch.device("cpu"),
        )

    def test_strict_loader_reconstructs_checkpoint(self) -> None:
        session = self._load()
        self.assertEqual(session.completed_steps, 7)
        self.assertEqual(session.training_mode, "dense_neutral_state")
        self.assertEqual(session.config.vocab_size, 280)
        self.assertEqual(session.config.context_length, 8)
        self.assertEqual(
            session.checkpoint_sha256,
            _sha256(session.checkpoint_path),
        )

    def test_seeded_generation_is_exactly_repeatable(self) -> None:
        session = self._load()
        settings = GenerationSettings(
            max_new_tokens=6,
            min_new_tokens=6,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            repetition_penalty=1.1,
            seed=1234,
        )
        first = generate(session, "Aurora", settings)
        second = generate(session, "Aurora", settings)

        self.assertEqual(first.token_ids, second.token_ids)
        self.assertEqual(first.text, second.text)
        self.assertEqual(first.generated_tokens, 6)
        self.assertFalse(
            {PAD_TOKEN_ID, BOS_TOKEN_ID, UNK_TOKEN_ID}.intersection(first.token_ids)
        )

    def test_long_prompt_is_safely_truncated_to_context(self) -> None:
        session = self._load()
        result = generate(
            session,
            "a very long prompt " * 100,
            GenerationSettings(
                max_new_tokens=2,
                min_new_tokens=2,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                seed=1,
            ),
        )
        self.assertEqual(result.prompt_tokens, session.config.context_length)
        self.assertEqual(result.generated_tokens, 2)

    def test_latest_checkpoint_hash_tampering_is_rejected(self) -> None:
        checkpoint = self.run_dir / "step_00000007.pt"
        with checkpoint.open("ab") as handle:
            handle.write(b"tampered")
        with self.assertRaisesRegex(
            InferenceContractError,
            "hash does not match",
        ):
            self._load()

    def test_runtime_drift_is_rejected(self) -> None:
        checkpoint = self.run_dir / "step_00000007.pt"
        payload = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        payload["contract"]["runtime_contract"]["torch"] = "0.0.0"
        torch.save(payload, checkpoint)
        latest = json.loads((self.run_dir / "latest.json").read_text(encoding="utf-8"))
        latest["sha256"] = _sha256(checkpoint)
        (self.run_dir / "latest.json").write_text(
            json.dumps(latest) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            InferenceContractError,
            "runtime contract",
        ):
            self._load()

    def test_exact_shingle_audit_reports_matches_without_source_text(self) -> None:
        documents = self.root / "documents.jsonl"
        text = (
            "one two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen"
        )
        documents.write_text(
            json.dumps({"text": text}) + "\n",
            encoding="utf-8",
        )
        result = audit_exact_shingles(
            [text],
            documents,
            shingle_words=16,
        )
        self.assertEqual(result["candidate_shingles"], 2)
        self.assertEqual(result["exact_matches"], 2)

    def test_invalid_generation_settings_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_generation_settings(GenerationSettings(max_new_tokens=0))

    def test_state_conditioned_moe_session_generates_and_validates_bounds(self) -> None:
        moe_ckpt = self.root / "moe" / "candidate.pt"
        _save_moe_checkpoint(moe_ckpt, self.tokenizer, seed=17, completed_steps=12)
        session = load_inference_session(
            moe_ckpt,
            self.tokenizer_dir,
            device=torch.device("cpu"),
        )
        self.assertEqual(session.training_mode, STATE_CONDITIONED_MIX_MODE)
        self.assertEqual(session.config.num_experts, 4)

        settings = GenerationSettings(
            max_new_tokens=6,
            min_new_tokens=6,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            seed=7,
        )
        state_obj = AuroraState171.from_mapping({"calm": 0.45, "alert": 0.30})
        regs_map = _valid_regulators(tension=0.65, valence=-0.50)
        regs_seq = [regs_map[name] for name in REGULATOR_NAMES]

        first = generate(
            session,
            "Aurora notices",
            settings,
            aurora_state=state_obj,
            regulators=regs_map,
            require_state=True,
        )
        second = generate(
            session,
            "Aurora notices",
            settings,
            aurora_state=_valid_v4_payload(active_value=0.45),
            regulators=regs_seq,
            require_state=True,
        )
        unconditioned = generate(
            session,
            "Aurora notices",
            settings,
            aurora_state=None,
            require_state=False,
        )
        self.assertEqual(first.generated_tokens, 6)
        self.assertEqual(second.generated_tokens, 6)
        self.assertNotEqual(first.token_ids, unconditioned.token_ids)

        # Fail closed when require_state=True and state is missing
        with self.assertRaisesRegex(InferenceContractError, "requires a valid"):
            generate(session, "Aurora", settings, require_state=True)

        # Fail closed when regulators are supplied without aurora_state
        with self.assertRaisesRegex(InferenceContractError, "without a valid v4"):
            generate(session, "Aurora", settings, regulators=regs_map)

        # Fail closed on legacy v3 schema
        legacy_v3 = {
            "schema_version": "aurora-state-171-weighted/v3",
            "schema_fingerprint": SCHEMA_FINGERPRINT,
            "values": [0.0] * EMOTION_COUNT,
        }
        with self.assertRaisesRegex(InferenceContractError, "Expected schema"):
            generate(session, "Aurora", settings, aurora_state=legacy_v3)

        # Fail closed on above-ceiling state score (no silent clipping)
        above_ceiling = _valid_v4_payload(active_value=ACTIVATION_CEILING + 1e-4)
        with self.assertRaisesRegex(InferenceContractError, "exceeds calibration"):
            generate(session, "Aurora", settings, aurora_state=above_ceiling)

        # Fail closed on out-of-range regulator
        bad_regs = dict(regs_map, dominant_valence=-1.2)
        with self.assertRaisesRegex(InferenceContractError, "dominant_valence"):
            generate(
                session,
                "Aurora",
                settings,
                aurora_state=state_obj,
                regulators=bad_regs,
            )

        # Fail closed when passing conditioning state to unconditioned (state_size=0) base model
        dense_session = self._load()
        with self.assertRaisesRegex(InferenceContractError, "state_size=0"):
            generate(dense_session, "Aurora", settings, aurora_state=state_obj)

    def test_loopback_host_validator_refuses_non_loopback_interfaces(self) -> None:
        self.assertEqual(validate_loopback_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(validate_loopback_host("localhost"), "127.0.0.1")
        self.assertEqual(validate_loopback_host("::1"), "::1")

        for forbidden in (
            "0.0.0.0",
            "::",
            "192.168.1.20",
            "8.8.8.8",
            "example.com",
            "",
        ):
            with self.assertRaises(InferenceContractError):
                validate_loopback_host(forbidden)

        moe_ckpt = self.root / "moe_bind" / "candidate.pt"
        _save_moe_checkpoint(moe_ckpt, self.tokenizer, seed=3, completed_steps=4)
        with self.assertRaisesRegex(InferenceContractError, "non-loopback"):
            create_inference_server(
                host="0.0.0.0",
                port=0,
                tokenizer_dir=self.tokenizer_dir,
                checkpoint_path=moe_ckpt,
            )

    def test_loopback_server_hot_swaps_champion_without_dropping_inflight_generation(
        self,
    ) -> None:
        champion_dir = self.root / "runs" / "champion"
        champion_pt = champion_dir / "champion.pt"
        _, sha_v1 = _save_moe_checkpoint(
            champion_pt,
            self.tokenizer,
            seed=101,
            completed_steps=10,
        )
        manifest_path = _write_champion_manifest(
            champion_dir,
            "champion.pt",
            sha_v1,
            step_id="step_001",
        )

        # Prepare a distinct promoted checkpoint in a staging location.
        staged_v2 = self.root / "runs" / "rsi_step_002" / "candidate.pt"
        _, sha_v2 = _save_moe_checkpoint(
            staged_v2,
            self.tokenizer,
            seed=202,
            completed_steps=25,
        )
        self.assertNotEqual(sha_v1, sha_v2)

        server = create_inference_server(
            host="127.0.0.1",
            port=0,
            tokenizer_dir=self.tokenizer_dir,
            champion_manifest_path=manifest_path,
        )
        host, port = server.server_address[:2]
        base_url = f"http://{host}:{port}"

        # Pause session v1 inside its first forward pass while we atomically
        # promote champion_v2 and issue concurrent health + completion calls.
        session_v1 = server.runtime.acquire_session()
        entered_forward = threading.Event()
        release_forward = threading.Event()
        paused_once = False

        def forward_hook(_module: Any, _inputs: Any) -> None:
            nonlocal paused_once
            if not paused_once:
                paused_once = True
                entered_forward.set()
                assert release_forward.wait(timeout=10.0)

        hook_handle = session_v1.model.register_forward_pre_hook(forward_hook)

        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        try:
            status, health_1 = _http_json(f"{base_url}/health")
            self.assertEqual(status, 200)
            self.assertEqual(health_1["checkpoint_sha256"], sha_v1)

            valid_request = {
                "model": "aurora-moe-champion",
                "messages": [
                    {"role": "system", "content": "Your name is Aurora."},
                    {"role": "user", "content": "How does the garden feel?"},
                ],
                "stream": False,
                "max_tokens": 5,
                "temperature": 0.0,
                "top_p": 1.0,
                "aurora_state": _valid_v4_payload(active_value=0.30),
                "cognitive_regulators": _valid_regulators(),
            }

            inflight_holder: dict[str, Any] = {}

            def run_inflight() -> None:
                code, body = _http_json(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    payload=valid_request,
                )
                inflight_holder["code"] = code
                inflight_holder["body"] = body

            inflight_thread = threading.Thread(target=run_inflight)
            inflight_thread.start()
            self.assertTrue(entered_forward.wait(timeout=10.0))

            # Atomically promote v2 while v1 generation is mid-flight.
            tmp_pt = champion_dir / ".champion.pt.tmp"
            tmp_pt.write_bytes(staged_v2.read_bytes())
            tmp_pt.replace(champion_pt)
            _write_champion_manifest(
                champion_dir,
                "champion.pt",
                sha_v2,
                step_id="step_002",
            )

            status_2, health_2 = _http_json(f"{base_url}/health")
            self.assertEqual(status_2, 200)
            self.assertEqual(health_2["checkpoint_sha256"], sha_v2)
            self.assertEqual(health_2["completed_steps"], 25)
            self.assertEqual(server.runtime.reload_count, 1)

            # A new completion request immediately uses hot-swapped v2 while v1 is still paused!
            code_v2, body_v2 = _http_json(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload=valid_request,
            )
            self.assertEqual(code_v2, 200)
            self.assertEqual(body_v2["auroralm"]["checkpoint_sha256"], sha_v2)

            # Release v1 and verify it finishes cleanly on v1 without being dropped.
            release_forward.set()
            inflight_thread.join(timeout=10.0)
            self.assertFalse(inflight_thread.is_alive())
            self.assertEqual(inflight_holder["code"], 200)
            self.assertEqual(
                inflight_holder["body"]["auroralm"]["checkpoint_sha256"],
                sha_v1,
            )

            # Contract violations fail closed with HTTP 400.
            missing_state = dict(valid_request)
            missing_state.pop("aurora_state")
            code_missing, err_missing = _http_json(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload=missing_state,
            )
            self.assertEqual(code_missing, 400)
            self.assertIn("aurora_state", err_missing["error"]["message"])

            legacy_state_req = dict(
                valid_request,
                aurora_state={
                    "schema_version": "aurora-state-171/v1",
                    "schema_fingerprint": SCHEMA_FINGERPRINT,
                    "values": [0.0] * EMOTION_COUNT,
                },
            )
            code_legacy, _ = _http_json(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload=legacy_state_req,
            )
            self.assertEqual(code_legacy, 400)

            above_ceiling_req = dict(
                valid_request,
                aurora_state=_valid_v4_payload(active_value=ACTIVATION_CEILING + 0.01),
            )
            code_ceiling, _ = _http_json(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload=above_ceiling_req,
            )
            self.assertEqual(code_ceiling, 400)
        finally:
            release_forward.set()
            hook_handle.remove()
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
