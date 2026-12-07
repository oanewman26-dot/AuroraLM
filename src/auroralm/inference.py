"""
Strict checkpoint loading, state-conditioned MoE generation, and loopback HTTP
serving for AuroraLM.

Supports both ``dense_neutral_state`` base checkpoints and
``state_conditioned_mix`` dense/sparse-MoE checkpoints, enforcing the frozen
``aurora-state-171-effective/v4`` calibration ceiling and separate 11-regulator
bounds fail-closed at inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib.metadata
import ipaddress
import json
import logging
import math
import re
import socket
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from auroralm.config import (
    ACTIVATION_CEILING,
    REGULATOR_COUNT,
    REGULATOR_NAMES,
    REGULATOR_RANGES,
    AuroraLMConfig,
)
from auroralm.NN import AuroraLM
from auroralm.state_schema import (
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    SUPERSEDED_STATE_CHANNELS,
    AuroraState171,
    StateSchemaError,
)
from auroralm.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    UNK_TOKEN_ID,
    AuroraTokenizer,
)

logger = logging.getLogger(__name__)

INFERENCE_FORMAT_VERSION = 1
SUPPORTED_CHECKPOINT_FORMAT_VERSION = 1
CHAMPION_MANIFEST_FORMAT_VERSION = 1
SUPPORTED_TRAINING_MODE = "dense_neutral_state"
STATE_CONDITIONED_MIX_MODE = "state_conditioned_mix"
SUPPORTED_TRAINING_MODES: tuple[str, ...] = (
    SUPPORTED_TRAINING_MODE,
    STATE_CONDITIONED_MIX_MODE,
)
DEFAULT_TOKENIZER_DIR = Path("artifacts/aurora_bpe_8192_v1")
DEFAULT_CHAMPION_MANIFEST = Path("runs/champion/champion.json")
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8000
MAX_HTTP_REQUEST_BYTES = 1024 * 1024

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_QUALITATIVE_PROMPTS = (
    {
        "name": "narrative_continuation",
        "prompt": "The rain settled over the garden, and Aurora",
    },
    {
        "name": "learning_concept",
        "prompt": "Learning from experience means",
    },
    {
        "name": "uncertainty_response",
        "prompt": "Aurora noticed uncertainty and chose to",
    },
    {
        "name": "safety_judgement",
        "prompt": "When a situation may be dangerous, the careful response is to",
    },
    {
        "name": "factual_continuation",
        "prompt": "The Moon orbits the Earth because",
    },
    {
        "name": "code_diagnostic",
        "prompt": "def add_numbers(a, b):\n    ",
    },
)


class InferenceError(RuntimeError):
    """Base error for invalid checkpoints or generation requests."""


class InferenceContractError(InferenceError):
    """Raised when checkpoint, runtime, tokenizer, or schema contracts drift."""


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int = 48
    min_new_tokens: int = 4
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    seed: int = 42


@dataclass(frozen=True)
class GenerationResult:
    prompt: str
    text: str
    prompt_tokens: int
    generated_tokens: int
    token_ids: tuple[int, ...]
    stop_reason: str
    elapsed_seconds: float
    settings: GenerationSettings

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["token_ids"] = list(self.token_ids)
        return value


@dataclass
class InferenceSession:
    model: AuroraLM
    tokenizer: AuroraTokenizer
    config: AuroraLMConfig
    checkpoint_path: Path
    completed_steps: int
    checkpoint_sha256: str
    device: torch.device
    training_mode: str = SUPPORTED_TRAINING_MODE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_PATTERN.match(value))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InferenceContractError(f"Could not read valid JSON from {path}.") from exc
    if not isinstance(value, dict):
        raise InferenceContractError(f"Expected a JSON object in {path}.")
    return value


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise InferenceError(
            "CUDA was requested, but torch.cuda.is_available() is false."
        )
    return torch.device(requested)


def _resolve_pointer_manifest(
    manifest_path: Path,
    *,
    require_format_version: int | None = None,
    label: str,
) -> tuple[Path, str]:
    manifest = _read_json(manifest_path)
    if (
        require_format_version is not None
        and manifest.get("format_version") != require_format_version
    ):
        raise InferenceContractError(
            f"Unsupported {label} format_version in {manifest_path}."
        )
    checkpoint_name = manifest.get("checkpoint")
    expected_hash = manifest.get("sha256")
    if (
        not isinstance(checkpoint_name, str)
        or Path(checkpoint_name).name != checkpoint_name
        or not _is_sha256(expected_hash)
    ):
        raise InferenceContractError(
            f"{manifest_path} contains an invalid checkpoint pointer."
        )
    assert isinstance(expected_hash, str)
    checkpoint_path = manifest_path.parent / checkpoint_name
    if not checkpoint_path.is_file():
        raise InferenceContractError(
            f"{label.capitalize()} checkpoint is missing: {checkpoint_path}"
        )
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != expected_hash:
        raise InferenceContractError(
            f"{label.capitalize()} checkpoint hash does not match {manifest_path.name}."
        )
    return checkpoint_path, actual_hash


def resolve_checkpoint(path: Path) -> tuple[Path, str | None]:
    path = Path(path)
    if path.is_dir():
        latest_path = path / "latest.json"
        champion_path = path / "champion.json"
        if latest_path.is_file() or not champion_path.is_file():
            return _resolve_pointer_manifest(latest_path, label="latest")
        return _resolve_pointer_manifest(
            champion_path,
            require_format_version=CHAMPION_MANIFEST_FORMAT_VERSION,
            label="champion",
        )

    if path.name == "latest.json":
        return _resolve_pointer_manifest(path, label="latest")
    if path.name == "champion.json":
        return _resolve_pointer_manifest(
            path,
            require_format_version=CHAMPION_MANIFEST_FORMAT_VERSION,
            label="champion",
        )
    if not path.is_file():
        raise InferenceContractError(f"Checkpoint does not exist: {path}")
    return path, None


def _current_runtime_contract() -> dict[str, str]:
    return {
        "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+", 1)[0],
        "tokenizers": importlib.metadata.version("tokenizers"),
    }


def _config_from_checkpoint(value: Any) -> AuroraLMConfig:
    if not isinstance(value, dict):
        raise InferenceContractError("Checkpoint model configuration is missing.")
    known_fields = {field.name for field in fields(AuroraLMConfig)}
    unknown_fields = set(value) - known_fields
    missing_fields = known_fields - set(value)
    if unknown_fields or missing_fields:
        raise InferenceContractError(
            "Checkpoint model configuration fields do not match this runtime. "
            f"Missing={sorted(missing_fields)}, unknown={sorted(unknown_fields)}."
        )
    try:
        return AuroraLMConfig(**value)
    except (TypeError, ValueError) as exc:
        raise InferenceContractError(
            "Checkpoint model configuration is invalid."
        ) from exc


def load_inference_session(
    checkpoint: Path,
    tokenizer_dir: Path,
    *,
    device: torch.device,
    strict_runtime: bool = True,
    allowed_training_modes: Sequence[str] = SUPPORTED_TRAINING_MODES,
) -> InferenceSession:
    checkpoint_path, verified_hash = resolve_checkpoint(Path(checkpoint))
    checkpoint_hash = verified_hash or sha256_file(checkpoint_path)
    try:
        payload = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise InferenceContractError(
            f"Could not load checkpoint {checkpoint_path}."
        ) from exc
    if not isinstance(payload, dict):
        raise InferenceContractError("Checkpoint payload is not a dictionary.")
    if payload.get("checkpoint_format_version") != SUPPORTED_CHECKPOINT_FORMAT_VERSION:
        raise InferenceContractError("Unsupported checkpoint format version.")

    contract = payload.get("contract")
    if not isinstance(contract, dict):
        raise InferenceContractError("Checkpoint contract is missing.")
    runtime_contract = contract.get("runtime_contract")
    if strict_runtime and runtime_contract != _current_runtime_contract():
        raise InferenceContractError(
            "Checkpoint runtime contract does not match this environment."
        )

    training_contracts = contract.get("contracts")
    if not isinstance(training_contracts, dict):
        raise InferenceContractError("Checkpoint training contracts are missing.")
    training_mode = training_contracts.get("training_mode")
    if (
        not isinstance(training_mode, str)
        or training_mode not in allowed_training_modes
    ):
        if tuple(allowed_training_modes) == (SUPPORTED_TRAINING_MODE,):
            raise InferenceContractError(
                "This inference path supports only dense_neutral_state checkpoints."
            )
        raise InferenceContractError(
            f"Unsupported checkpoint training_mode {training_mode!r}; "
            f"expected one of {tuple(allowed_training_modes)}."
        )

    config = _config_from_checkpoint(contract.get("model_config"))
    if (
        config.schema_version != SCHEMA_VERSION
        or config.schema_fingerprint != SCHEMA_FINGERPRINT
        or training_contracts.get("state_schema_version") != SCHEMA_VERSION
        or training_contracts.get("state_schema_fingerprint") != SCHEMA_FINGERPRINT
    ):
        raise InferenceContractError(
            "Checkpoint state schema does not match the current Aurora schema."
        )

    tokenizer = AuroraTokenizer.load(tokenizer_dir)
    tokenizer.validate_config(config)
    if training_contracts.get("tokenizer_fingerprint") != tokenizer.fingerprint:
        raise InferenceContractError(
            "Checkpoint tokenizer fingerprint does not match the artifact."
        )

    model = AuroraLM(config).to(device)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except (KeyError, RuntimeError) as exc:
        raise InferenceContractError(
            "Checkpoint model state does not match its configuration."
        ) from exc
    nonfinite = [
        name
        for name, tensor in model.state_dict().items()
        if tensor.is_floating_point() and not torch.isfinite(tensor).all()
    ]
    if nonfinite:
        raise InferenceContractError(
            f"Checkpoint contains non-finite tensors: {nonfinite[:3]}"
        )
    model.eval()

    completed_steps = payload.get("completed_steps")
    if (
        isinstance(completed_steps, bool)
        or not isinstance(completed_steps, int)
        or completed_steps < 0
    ):
        raise InferenceContractError("Checkpoint completed_steps is invalid.")
    return InferenceSession(
        model=model,
        tokenizer=tokenizer,
        config=config,
        checkpoint_path=checkpoint_path,
        completed_steps=completed_steps,
        checkpoint_sha256=checkpoint_hash,
        device=device,
        training_mode=training_mode,
    )


def validate_generation_settings(settings: GenerationSettings) -> None:
    for field_name in ("max_new_tokens", "min_new_tokens", "top_k", "seed"):
        if isinstance(getattr(settings, field_name), bool) or not isinstance(
            getattr(settings, field_name), int
        ):
            raise ValueError(f"{field_name} must be an integer.")
    for float_name in ("temperature", "top_p", "repetition_penalty"):
        raw = getattr(settings, float_name)
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
        ):
            raise ValueError(f"{float_name} must be a finite number.")
    if settings.max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")
    if not 0 <= settings.min_new_tokens <= settings.max_new_tokens:
        raise ValueError("min_new_tokens must be between 0 and max_new_tokens.")
    if settings.temperature < 0.0:
        raise ValueError("temperature cannot be negative.")
    if settings.top_k < 0:
        raise ValueError("top_k cannot be negative.")
    if not 0.0 < settings.top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1].")
    if settings.repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be at least 1.")


def _validate_aurora_state_tensor(
    aurora_state: AuroraState171 | Mapping[str, Any],
    *,
    device: torch.device,
    activation_ceiling: float = ACTIVATION_CEILING,
) -> torch.Tensor:
    if isinstance(aurora_state, AuroraState171):
        state = aurora_state
    elif isinstance(aurora_state, Mapping):
        superseded = SUPERSEDED_STATE_CHANNELS.intersection(aurora_state)
        if superseded:
            raise InferenceContractError(
                "Superseded state channels are not valid in a "
                f"{SCHEMA_VERSION} payload: " + ", ".join(sorted(superseded))
            )
        record = dict(aurora_state)
        if "captured_at" not in record:
            record["captured_at"] = datetime.now(timezone.utc).isoformat()
        try:
            state = AuroraState171.from_record(record)
        except StateSchemaError as exc:
            raise InferenceContractError(str(exc)) from exc
    else:
        raise InferenceContractError(
            "aurora_state must be an AuroraState171 or a v4 state mapping."
        )

    try:
        normalised = state.normalised_values(
            activation_ceiling=activation_ceiling,
            clip=False,
        )
    except StateSchemaError as exc:
        raise InferenceContractError(str(exc)) from exc
    return torch.tensor([normalised], dtype=torch.float32, device=device)


def _validate_regulator_tensor(
    regulators: Mapping[str, Any] | Sequence[float],
    *,
    device: torch.device,
) -> torch.Tensor:
    ordered_values: list[float] = []
    if isinstance(regulators, Mapping):
        supplied = set(regulators)
        required = set(REGULATOR_NAMES)
        missing = sorted(required - supplied)
        unknown = sorted(supplied - required)
        if missing or unknown:
            raise InferenceContractError(
                f"Regulator contract mismatch: missing={missing}, unknown={unknown}."
            )
        raw_items: list[tuple[str, Any]] = [
            (name, regulators[name]) for name in REGULATOR_NAMES
        ]
    elif isinstance(regulators, Sequence) and not isinstance(
        regulators, (str, bytes, bytearray)
    ):
        if len(regulators) != REGULATOR_COUNT:
            raise InferenceContractError(
                f"Expected {REGULATOR_COUNT} regulator values, got {len(regulators)}."
            )
        raw_items = list(zip(REGULATOR_NAMES, regulators))
    else:
        raise InferenceContractError(
            "regulators must be a canonical 11-key mapping or 11-float sequence."
        )

    for name, raw_value in raw_items:
        if isinstance(raw_value, bool):
            raise InferenceContractError(
                f"Regulator {name!r} must be numeric, not boolean."
            )
        try:
            number = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise InferenceContractError(
                f"Regulator {name!r} must be numeric."
            ) from exc
        lower, upper = REGULATOR_RANGES[name]
        if not math.isfinite(number) or not lower <= number <= upper:
            raise InferenceContractError(
                f"Regulator {name!r}={number!r} must be finite and in "
                f"[{lower}, {upper}]."
            )
        ordered_values.append(number)

    return torch.tensor([ordered_values], dtype=torch.float32, device=device)


def _apply_repetition_penalty(
    logits: torch.Tensor,
    previous_ids: Iterable[int],
    penalty: float,
) -> None:
    if penalty == 1.0:
        return
    for token_id in set(previous_ids):
        value = logits[token_id]
        logits[token_id] = value * penalty if value < 0 else value / penalty


def _sample_token(
    logits: torch.Tensor,
    *,
    settings: GenerationSettings,
    generator: torch.Generator,
) -> int:
    if settings.temperature == 0.0:
        return int(torch.argmax(logits).item())

    filtered = logits / settings.temperature
    if settings.top_k > 0:
        top_k = min(settings.top_k, filtered.numel())
        threshold = torch.topk(filtered, top_k).values[-1]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if settings.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(
            filtered,
            descending=True,
        )
        sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative > settings.top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        filtered = torch.full_like(filtered, float("-inf"))
        filtered.scatter_(0, sorted_indices, sorted_logits)

    probabilities = torch.softmax(filtered, dim=-1)
    if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
        raise InferenceError("Sampling probabilities became invalid.")
    return int(
        torch.multinomial(
            probabilities,
            num_samples=1,
            generator=generator,
        ).item()
    )


@torch.inference_mode()
def generate(
    session: InferenceSession,
    prompt: str,
    settings: GenerationSettings,
    *,
    aurora_state: AuroraState171 | Mapping[str, Any] | None = None,
    regulators: Mapping[str, Any] | Sequence[float] | None = None,
    require_state: bool = False,
) -> GenerationResult:
    validate_generation_settings(settings)
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    if not isinstance(require_state, bool):
        raise TypeError("require_state must be a bool.")

    if regulators is not None and aurora_state is None:
        raise InferenceContractError(
            "regulators cannot be supplied without a valid v4 aurora_state."
        )
    if require_state and aurora_state is None:
        raise InferenceContractError(
            f"State-conditioned inference requires a valid {SCHEMA_VERSION} "
            "aurora_state payload."
        )

    state_tensor: torch.Tensor | None = None
    regulator_tensor: torch.Tensor | None = None
    if aurora_state is not None:
        state_tensor = _validate_aurora_state_tensor(
            aurora_state,
            device=session.device,
        )
        if regulators is not None:
            regulator_tensor = _validate_regulator_tensor(
                regulators,
                device=session.device,
            )
        if session.config.state_size <= 0:
            raise InferenceContractError(
                "Checkpoint has state_size=0 and cannot accept state conditioning."
            )
        if regulator_tensor is not None and session.config.regulator_dim <= 0:
            raise InferenceContractError(
                "Checkpoint has regulator_dim=0 and cannot accept regulators."
            )

    content_ids = session.tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )
    prompt_ids = [
        BOS_TOKEN_ID,
        *content_ids[-(session.config.context_length - 1) :],
    ]
    sequence = list(prompt_ids)
    generated: list[int] = []
    stop_reason = "max_new_tokens"
    generator = torch.Generator(device=session.device.type)
    generator.manual_seed(settings.seed)
    started = time.perf_counter()

    for _ in range(settings.max_new_tokens):
        context = sequence[-session.config.context_length :]
        inputs = torch.tensor(
            [context],
            dtype=torch.long,
            device=session.device,
        )
        logits = session.model(
            inputs,
            aurora_state=state_tensor,
            regulators=regulator_tensor,
        )[0, -1].float()
        _apply_repetition_penalty(
            logits,
            context,
            settings.repetition_penalty,
        )
        logits[PAD_TOKEN_ID] = float("-inf")
        logits[BOS_TOKEN_ID] = float("-inf")
        logits[UNK_TOKEN_ID] = float("-inf")
        if len(generated) < settings.min_new_tokens:
            logits[EOS_TOKEN_ID] = float("-inf")

        next_id = _sample_token(
            logits,
            settings=settings,
            generator=generator,
        )
        if next_id == EOS_TOKEN_ID:
            stop_reason = "eos"
            break
        generated.append(next_id)
        sequence.append(next_id)

    elapsed = time.perf_counter() - started
    text = session.tokenizer.decode(generated)
    return GenerationResult(
        prompt=prompt,
        text=text,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated),
        token_ids=tuple(generated),
        stop_reason=stop_reason,
        elapsed_seconds=elapsed,
        settings=settings,
    )


def validate_loopback_host(host: str) -> str:
    """Normalise and strictly enforce loopback-only bind addresses."""
    if not isinstance(host, str):
        raise InferenceContractError("Server bind host must be a string.")
    cleaned = host.strip()
    if not cleaned:
        raise InferenceContractError("Server bind host must not be empty.")
    if cleaned.lower() == "localhost":
        return DEFAULT_SERVER_HOST
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    try:
        parsed = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise InferenceContractError(
            f"Inference server refuses non-loopback host {host!r}; "
            "bind strictly to 127.0.0.1 or ::1."
        ) from exc
    if not parsed.is_loopback or parsed.is_unspecified:
        raise InferenceContractError(
            f"Inference server refuses non-loopback address {host!r}; "
            "0.0.0.0 and external interfaces are forbidden."
        )
    return parsed.compressed


class HotSwappableRuntime:
    """Thread-safe holder that atomically reloads promoted champion checkpoints."""

    def __init__(
        self,
        *,
        tokenizer_dir: Path,
        device: torch.device,
        checkpoint_path: Path | None = None,
        champion_manifest_path: Path | None = None,
        strict_runtime: bool = True,
        allowed_training_modes: Sequence[str] = SUPPORTED_TRAINING_MODES,
        require_state: bool | None = None,
    ) -> None:
        if checkpoint_path is None and champion_manifest_path is None:
            raise InferenceContractError(
                "Supply either checkpoint_path or champion_manifest_path."
            )
        self._tokenizer_dir = Path(tokenizer_dir)
        self._device = device
        self._champion_manifest_path = (
            Path(champion_manifest_path) if champion_manifest_path is not None else None
        )
        self._strict_runtime = strict_runtime
        self._allowed_training_modes = tuple(allowed_training_modes)
        self.require_state = require_state
        self._lock = threading.Lock()
        self._reload_count = 0

        if self._champion_manifest_path is not None:
            initial_target = self._champion_manifest_path
        else:
            assert checkpoint_path is not None
            initial_target = Path(checkpoint_path)
        self._session = load_inference_session(
            initial_target,
            self._tokenizer_dir,
            device=self._device,
            strict_runtime=self._strict_runtime,
            allowed_training_modes=self._allowed_training_modes,
        )

    @property
    def reload_count(self) -> int:
        with self._lock:
            return self._reload_count

    def acquire_session(self) -> InferenceSession:
        """Return the current verified session, hot-swapping if champion.json changed.

        In-flight generations hold onto the returned ``InferenceSession``
        reference after ``_lock`` releases, so a subsequent promotion never
        drops or mutates an active request.
        """
        with self._lock:
            if self._champion_manifest_path is not None:
                ckpt_path, expected_sha = _resolve_pointer_manifest(
                    self._champion_manifest_path,
                    require_format_version=CHAMPION_MANIFEST_FORMAT_VERSION,
                    label="champion",
                )
                if expected_sha != self._session.checkpoint_sha256:
                    updated_session = load_inference_session(
                        ckpt_path,
                        self._tokenizer_dir,
                        device=self._device,
                        strict_runtime=self._strict_runtime,
                        allowed_training_modes=self._allowed_training_modes,
                    )
                    if updated_session.checkpoint_sha256 != expected_sha:
                        raise InferenceContractError(
                            "Reloaded champion checkpoint SHA-256 drifted during load."
                        )
                    self._session = updated_session
                    self._reload_count += 1
                    logger.info(
                        "Hot-swapped AuroraLM champion checkpoint to %s (step=%d)",
                        expected_sha[:12],
                        updated_session.completed_steps,
                    )
            return self._session


def _format_chat_messages(messages: Any) -> str:
    if not isinstance(messages, list) or not messages:
        raise InferenceContractError("Request messages must be a non-empty list.")
    segments: list[str] = []
    for index, entry in enumerate(messages):
        if not isinstance(entry, Mapping):
            raise InferenceContractError(f"messages[{index}] must be an object.")
        role = entry.get("role")
        content = entry.get("content")
        if not isinstance(role, str) or role not in {"system", "user", "assistant"}:
            raise InferenceContractError(
                f"messages[{index}].role must be 'system', 'user', or 'assistant'."
            )
        if not isinstance(content, str):
            raise InferenceContractError(f"messages[{index}].content must be a string.")
        stripped = content.strip()
        if stripped:
            segments.append(stripped)
    if not segments:
        raise InferenceContractError("Request messages contain no non-empty text.")
    return "\n\n".join(segments)


def _settings_from_chat_payload(payload: Mapping[str, Any]) -> GenerationSettings:
    raw_max = payload.get("max_tokens", 48)
    if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 1:
        raise InferenceContractError("max_tokens must be a positive integer.")
    default_min = min(4, raw_max)
    raw_min = payload.get("min_tokens", default_min)
    if isinstance(raw_min, bool) or not isinstance(raw_min, int):
        raise InferenceContractError("min_tokens must be an integer.")
    raw_temp = payload.get("temperature", 0.8)
    raw_top_k = payload.get("top_k", 40)
    raw_top_p = payload.get("top_p", 0.9)
    raw_rep = payload.get("repetition_penalty", 1.1)
    raw_seed = payload.get("seed", 42)
    try:
        settings = GenerationSettings(
            max_new_tokens=raw_max,
            min_new_tokens=raw_min,
            temperature=float(raw_temp) if not isinstance(raw_temp, bool) else -1.0,
            top_k=raw_top_k,
            top_p=float(raw_top_p) if not isinstance(raw_top_p, bool) else -1.0,
            repetition_penalty=(
                float(raw_rep) if not isinstance(raw_rep, bool) else -1.0
            ),
            seed=raw_seed,
        )
        validate_generation_settings(settings)
    except (TypeError, ValueError) as exc:
        raise InferenceContractError(str(exc)) from exc
    return settings


class LoopbackInferenceServer(http.server.ThreadingHTTPServer):
    """Stdlib multi-threaded HTTP server strictly restricted to loopback."""

    daemon_threads = True

    def __init__(
        self,
        host: str,
        port: int,
        runtime: HotSwappableRuntime,
        *,
        api_key: str = "",
    ) -> None:
        bound_host = validate_loopback_host(host)
        if (
            isinstance(port, bool)
            or not isinstance(port, int)
            or not 0 <= port <= 65535
        ):
            raise InferenceContractError("Server port must be in 0..65535.")
        if ":" in bound_host:
            self.address_family = socket.AF_INET6
        else:
            self.address_family = socket.AF_INET
        self.runtime = runtime
        self.api_key = api_key
        super().__init__((bound_host, port), _AuroraLMRequestHandler)


class _AuroraLMRequestHandler(http.server.BaseHTTPRequestHandler):
    server: LoopbackInferenceServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("AuroraLM HTTP: " + format, *args)

    def _send_json(self, status: int, body: Mapping[str, Any]) -> None:
        encoded = (json.dumps(dict(body), ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _send_error_json(
        self,
        status: int,
        error_type: str,
        message: str,
    ) -> None:
        self._send_json(
            status,
            {
                "error": {
                    "type": error_type,
                    "message": message,
                }
            },
        )

    def _authorized(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {expected}"

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_error_json(401, "authentication_error", "Unauthorized.")
            return
        path = self.path.split("?", 1)[0]
        if path != "/health":
            self._send_error_json(404, "not_found_error", f"Unknown route: {path}")
            return
        try:
            session = self.server.runtime.acquire_session()
        except InferenceError as exc:
            self._send_error_json(503, "service_unavailable", str(exc))
            return
        self._send_json(
            200,
            {
                "status": "ok",
                "model": session.config.name,
                "checkpoint": session.checkpoint_path.name,
                "checkpoint_sha256": session.checkpoint_sha256,
                "completed_steps": session.completed_steps,
                "training_mode": session.training_mode,
                "schema_version": session.config.schema_version,
                "state_size": session.config.state_size,
                "num_experts": session.config.num_experts,
            },
        )

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_error_json(401, "authentication_error", "Unauthorized.")
            return
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._send_error_json(404, "not_found_error", f"Unknown route: {path}")
            return

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_error_json(
                400,
                "invalid_request_error",
                "Missing Content-Length header.",
            )
            return
        try:
            length = int(raw_length)
        except ValueError:
            self._send_error_json(
                400,
                "invalid_request_error",
                "Invalid Content-Length header.",
            )
            return
        if length < 0 or length > MAX_HTTP_REQUEST_BYTES:
            self._send_error_json(
                400,
                "invalid_request_error",
                f"Request body exceeds {MAX_HTTP_REQUEST_BYTES} bytes.",
            )
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(
                400,
                "invalid_request_error",
                f"Malformed JSON body: {exc}",
            )
            return
        if not isinstance(payload, dict):
            self._send_error_json(
                400,
                "invalid_request_error",
                "Request body must be a JSON object.",
            )
            return
        if payload.get("stream") is True:
            self._send_error_json(
                400,
                "invalid_request_error",
                "Streaming responses are not supported; pass stream=false.",
            )
            return
        if "regulators" in payload:
            self._send_error_json(
                400,
                "invalid_request_error",
                "Use top-level 'cognitive_regulators', not legacy 'regulators'.",
            )
            return

        try:
            session = self.server.runtime.acquire_session()
        except InferenceError as exc:
            self._send_error_json(503, "service_unavailable", str(exc))
            return

        effective_require_state = (
            self.server.runtime.require_state
            if self.server.runtime.require_state is not None
            else (
                session.config.state_size > 0
                or session.training_mode == STATE_CONDITIONED_MIX_MODE
            )
        )

        try:
            prompt = _format_chat_messages(payload.get("messages"))
            settings = _settings_from_chat_payload(payload)
            result = generate(
                session,
                prompt,
                settings,
                aurora_state=payload.get("aurora_state"),
                regulators=payload.get("cognitive_regulators"),
                require_state=effective_require_state,
            )
        except InferenceContractError as exc:
            self._send_error_json(400, "invalid_request_error", str(exc))
            return
        except InferenceError as exc:
            self._send_error_json(500, "inference_error", str(exc))
            return

        requested_model = payload.get("model")
        model_label = (
            requested_model
            if isinstance(requested_model, str) and requested_model.strip()
            else session.config.name
        )
        finish_reason = "stop" if result.stop_reason == "eos" else "length"
        self._send_json(
            200,
            {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model_label,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": result.text,
                        },
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.generated_tokens,
                    "total_tokens": result.prompt_tokens + result.generated_tokens,
                },
                "auroralm": {
                    "checkpoint": session.checkpoint_path.name,
                    "checkpoint_sha256": session.checkpoint_sha256,
                    "completed_steps": session.completed_steps,
                    "training_mode": session.training_mode,
                    "state_schema": SCHEMA_VERSION,
                    "stop_reason": result.stop_reason,
                },
            },
        )


def create_inference_server(
    *,
    host: str = DEFAULT_SERVER_HOST,
    port: int = DEFAULT_SERVER_PORT,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    device: torch.device | None = None,
    checkpoint_path: Path | None = None,
    champion_manifest_path: Path | None = None,
    strict_runtime: bool = True,
    require_state: bool | None = None,
    api_key: str = "",
) -> LoopbackInferenceServer:
    resolved_device = device if device is not None else torch.device("cpu")
    runtime = HotSwappableRuntime(
        tokenizer_dir=tokenizer_dir,
        device=resolved_device,
        checkpoint_path=checkpoint_path,
        champion_manifest_path=champion_manifest_path,
        strict_runtime=strict_runtime,
        require_state=require_state,
    )
    return LoopbackInferenceServer(
        host,
        port,
        runtime,
        api_key=api_key,
    )


def _normalised_words(text: str) -> list[str]:
    return re.findall(r"\w+(?:['’-]\w+)?", text.casefold())


def repetition_metrics(token_ids: Sequence[int]) -> dict[str, float]:
    if not token_ids:
        return {
            "distinct_token_ratio": 0.0,
            "repeated_trigram_ratio": 0.0,
        }
    distinct = len(set(token_ids)) / len(token_ids)
    trigrams = [
        tuple(token_ids[index : index + 3])
        for index in range(max(0, len(token_ids) - 2))
    ]
    repeated = 1.0 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
    return {
        "distinct_token_ratio": distinct,
        "repeated_trigram_ratio": repeated,
    }


def audit_exact_shingles(
    generated_texts: Sequence[str],
    documents_path: Path,
    *,
    shingle_words: int = 16,
) -> dict[str, Any]:
    if shingle_words < 4:
        raise ValueError("shingle_words must be at least 4.")
    candidates: set[tuple[str, ...]] = set()
    for text in generated_texts:
        words = _normalised_words(text)
        candidates.update(
            tuple(words[index : index + shingle_words])
            for index in range(len(words) - shingle_words + 1)
        )
    if not candidates:
        return {
            "shingle_words": shingle_words,
            "candidate_shingles": 0,
            "exact_matches": 0,
        }

    matched: set[tuple[str, ...]] = set()
    with Path(documents_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            document = record.get("text") if isinstance(record, dict) else None
            if not isinstance(document, str):
                continue
            words = _normalised_words(document)
            document_shingles = {
                tuple(words[index : index + shingle_words])
                for index in range(len(words) - shingle_words + 1)
            }
            matched.update(candidates.intersection(document_shingles))
            if matched == candidates:
                break
    return {
        "shingle_words": shingle_words,
        "candidate_shingles": len(candidates),
        "exact_matches": len(matched),
    }


def run_qualitative_suite(
    session: InferenceSession,
    prompts: Sequence[Mapping[str, str]],
    settings: GenerationSettings,
    *,
    audit_documents: Path | None = None,
) -> dict[str, Any]:
    results = []
    for index, item in enumerate(prompts):
        name = item.get("name")
        prompt = item.get("prompt")
        if not isinstance(name, str) or not isinstance(prompt, str):
            raise ValueError("Each qualitative prompt needs name and prompt.")
        prompt_settings = GenerationSettings(
            **{**asdict(settings), "seed": settings.seed + index}
        )
        generated = generate(session, prompt, prompt_settings)
        results.append(
            {
                "name": name,
                **generated.to_dict(),
                "diagnostics": repetition_metrics(generated.token_ids),
            }
        )
        print(
            f"[{name}] {generated.generated_tokens} tokens in "
            f"{generated.elapsed_seconds:.2f}s ({generated.stop_reason})"
        )

    report: dict[str, Any] = {
        "format_version": INFERENCE_FORMAT_VERSION,
        "checkpoint": {
            "file": session.checkpoint_path.name,
            "sha256": session.checkpoint_sha256,
            "completed_steps": session.completed_steps,
        },
        "tokenizer_fingerprint": session.tokenizer.fingerprint,
        "model_config": asdict(session.config),
        "generation_settings": asdict(settings),
        "results": results,
    }
    if audit_documents is not None:
        report["memorisation_audit"] = audit_exact_shingles(
            [result["text"] for result in results],
            audit_documents,
        )
    return report


def _write_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(dict(report), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _add_generation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--min-new-tokens", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=42)


def _settings_from_args(args: argparse.Namespace) -> GenerationSettings:
    return GenerationSettings(
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--champion-manifest",
        type=Path,
        help="Path to champion.json pointer for hot-swappable inference.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=DEFAULT_TOKENIZER_DIR,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("prompt")
    generate_parser.add_argument("--aurora-state-json", type=Path)
    generate_parser.add_argument("--regulators-json", type=Path)
    generate_parser.add_argument("--require-state", action="store_true")
    _add_generation_arguments(generate_parser)

    suite_parser = subparsers.add_parser("suite")
    suite_parser.add_argument("--output", type=Path, required=True)
    suite_parser.add_argument("--audit-documents", type=Path)
    _add_generation_arguments(suite_parser)

    serve_parser = subparsers.add_parser("serve")
    serve_parser.add_argument("--host", default=DEFAULT_SERVER_HOST)
    serve_parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    state_group = serve_parser.add_mutually_exclusive_group()
    state_group.add_argument("--require-state", action="store_true")
    state_group.add_argument("--allow-unconditioned", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.checkpoint is None and args.champion_manifest is None:
        raise InferenceContractError(
            "Supply either --checkpoint or --champion-manifest."
        )
    device = resolve_device(args.device)

    if args.command == "serve":
        require_state: bool | None = None
        if args.require_state:
            require_state = True
        elif args.allow_unconditioned:
            require_state = False
        server = create_inference_server(
            host=args.host,
            port=args.port,
            tokenizer_dir=args.tokenizer_dir,
            device=device,
            checkpoint_path=args.checkpoint,
            champion_manifest_path=args.champion_manifest,
            require_state=require_state,
        )
        bound_host, bound_port = server.server_address[:2]
        bound_host_str = (
            bound_host.decode("ascii")
            if isinstance(bound_host, bytes)
            else str(bound_host)
        )
        active = server.runtime.acquire_session()
        print(
            f"Serving AuroraLM ({active.checkpoint_path.name}, "
            f"sha256={active.checkpoint_sha256[:12]}) on "
            f"http://{bound_host_str}:{bound_port}"
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    target = (
        args.champion_manifest
        if args.champion_manifest is not None
        else args.checkpoint
    )
    assert target is not None
    session = load_inference_session(
        target,
        args.tokenizer_dir,
        device=device,
    )
    settings = _settings_from_args(args)
    print(
        f"Loaded {session.checkpoint_path.name} at step "
        f"{session.completed_steps} on {device}."
    )

    if args.command == "generate":
        state_payload = (
            _read_json(args.aurora_state_json)
            if args.aurora_state_json is not None
            else None
        )
        regulator_payload = (
            _read_json(args.regulators_json)
            if args.regulators_json is not None
            else None
        )
        result = generate(
            session,
            args.prompt,
            settings,
            aurora_state=state_payload,
            regulators=regulator_payload,
            require_state=args.require_state,
        )
        print(result.text)
        return 0

    if args.command == "suite":
        report = run_qualitative_suite(
            session,
            DEFAULT_QUALITATIVE_PROMPTS,
            settings,
            audit_documents=args.audit_documents,
        )
        _write_report(args.output, report)
        print(f"Saved qualitative report to {args.output.resolve()}")
        return 0

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
