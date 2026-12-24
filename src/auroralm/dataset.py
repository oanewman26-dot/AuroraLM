"""
Deterministic, privacy-conscious dataset preparation for AuroraLM.

The builder reads only explicitly supplied, allowlisted sources:

* Aurora journal ``entry`` text and legacy ``context`` input/response pairs;
* memory ``summary`` text (never embeddings);
* verified state-aligned JSONL emitted by Aurora's session logger;
* optional UTF-8 general-corpus text files.

It produces separate outputs for clean documents, legacy unverified turns, and
verified stateful turns. Generated data belongs under ``data/`` or
``datasets/``, both of which are ignored by this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Any

from auroralm.config import ACTIVATION_CEILING, REGULATOR_NAMES, REGULATOR_RANGES
from auroralm.state_schema import STATE_SOURCE, AuroraState171

DATASET_FORMAT_VERSION = 1
DEFAULT_SEED = "aurora-dataset-v1"
DEFAULT_VALIDATION_FRACTION = 0.10
DEFAULT_MIN_CHARS = 3
SESSION_GLOB = "aurora_training_*.jsonl"
SYNTHETIC_ROLLOUT_SOURCE = "soup_teacher_rollout_v1"
SYNTHETIC_ALIGNMENT_QUALITY = "synthetic_teacher_rollout"
SYNTHETIC_ROLLOUTS_FILENAME = "synthetic_rollouts.jsonl"

OUTPUT_FILENAMES = (
    "documents.jsonl",
    "legacy_turns.jsonl",
    "stateful_turns.jsonl",
    SYNTHETIC_ROLLOUTS_FILENAME,
    "tokenizer_corpus.txt",
    "manifest.json",
)


class DatasetError(RuntimeError):
    """Raised when an input cannot safely enter the AuroraLM dataset."""


def clean_text(value: Any) -> str:
    """Return stable NFKC text with internal whitespace collapsed."""
    if not isinstance(value, str):
        return ""
    normalised = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", normalised).strip()


def clean_code_text(value: Any) -> str:
    """Return stable NFKC code text preserving line breaks and leading indentation."""
    if not isinstance(value, str):
        return ""
    normalised = (
        unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    )
    lines = [line.rstrip() for line in normalised.split("\n")]
    return "\n".join(lines).strip("\n")


def _normalised_text_key(text: str) -> str:
    return clean_text(text).casefold()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_fingerprint(text: str) -> str:
    """Fingerprint text for case-insensitive, whitespace-stable deduplication."""
    return _sha256_bytes(_normalised_text_key(text).encode("utf-8"))


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assign_split(
    group_key: str,
    *,
    seed: str = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> str:
    """Assign a stable train/validation split without global RNG state."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    payload = f"{seed}\0{group_key}".encode()
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    score = bucket / float(2**64)
    return "validation" if score < validation_fraction else "train"


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Could not read valid UTF-8 JSON from {path.name}") from exc


def _source_descriptor(path: Path, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "name": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_fingerprint(path),
    }


def _safe_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise DatasetError("Metadata contains a non-finite float")
        return value
    item = getattr(value, "item", None)
    if callable(item):
        return _safe_scalar(item())
    raise DatasetError(f"Metadata scalar has unsupported type {type(value).__name__}")


def _safe_subset(mapping: Any, fields: Sequence[str]) -> dict[str, Any]:
    if not isinstance(mapping, Mapping):
        return {}
    return {
        field: _safe_scalar(mapping.get(field)) for field in fields if field in mapping
    }


CAPTURE_REGULATORS_KEY = "cognitive_regulators"
ALLOWED_STATEFUL_EVENT_KEYS = (
    "dominant_emotion",
    "memory_writes",
    "curiosity_triggered",
)
PREBUILT_STATEFUL_KEYS = frozenset(
    {
        "format_version",
        "record_id",
        "split",
        "source",
        "session_id",
        "turn",
        "timestamp",
        "input_text",
        "output_text",
        "expressed",
        "alignment_quality",
        "aurora_state",
        "regulators",
        "events",
    }
)


def _validate_regulators(value: Any, *, location: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise DatasetError(f"{location} has no regulator mapping")

    supplied = set(value)
    required = set(REGULATOR_NAMES)
    missing = sorted(required - supplied)
    unknown = sorted(supplied - required)
    if missing or unknown:
        raise DatasetError(
            f"{location} regulator contract mismatch: "
            f"missing={missing}, unknown={unknown}"
        )

    regulators: dict[str, float] = {}
    for name in REGULATOR_NAMES:
        raw_value = value[name]
        if isinstance(raw_value, bool):
            raise DatasetError(f"{location} regulator {name!r} must be numeric")
        try:
            number = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                f"{location} regulator {name!r} must be numeric"
            ) from exc
        lower, upper = REGULATOR_RANGES[name]
        if not isfinite(number) or not lower <= number <= upper:
            raise DatasetError(
                f"{location} regulator {name!r}={number!r} must be in "
                f"[{lower}, {upper}]"
            )
        regulators[name] = number
    return regulators


def _day_group(timestamp: Any, fallback: str) -> str:
    if isinstance(timestamp, str) and len(timestamp) >= 10:
        return timestamp[:10]
    return fallback


class DocumentAccumulator:
    """Globally deduplicate clean text while preserving allowlisted provenance."""

    def __init__(self, min_chars: int):
        self.min_chars = min_chars
        self._documents: dict[str, dict[str, Any]] = {}
        self.skipped_short = 0
        self.duplicates = 0

    def add(
        self,
        text: Any,
        *,
        source: str,
        source_index: int,
        metadata: Mapping[str, Any] | None = None,
        preserve_newlines: bool = False,
    ) -> None:
        cleaned = clean_code_text(text) if preserve_newlines else clean_text(text)
        if len(cleaned.strip()) < self.min_chars:
            self.skipped_short += 1
            return

        dedup_key = (
            _sha256_bytes(cleaned.casefold().encode("utf-8"))
            if preserve_newlines
            else text_fingerprint(cleaned)
        )
        provenance = {
            "source": source,
            "source_index": source_index,
            "metadata": dict(metadata or {}),
        }
        existing = self._documents.get(dedup_key)
        if existing is not None:
            self.duplicates += 1
            if provenance not in existing["provenance"]:
                existing["provenance"].append(provenance)
            return

        self._documents[dedup_key] = {
            "text": cleaned,
            "text_sha256": _sha256_bytes(cleaned.encode("utf-8")),
            "dedup_sha256": dedup_key,
            "provenance": [provenance],
        }

    def records(
        self,
        *,
        seed: str,
        validation_fraction: float,
    ) -> list[dict[str, Any]]:
        records = []
        for dedup_key, document in sorted(self._documents.items()):
            records.append(
                {
                    "format_version": DATASET_FORMAT_VERSION,
                    "record_id": f"doc-{dedup_key[:24]}",
                    "split": assign_split(
                        f"document:{dedup_key}",
                        seed=seed,
                        validation_fraction=validation_fraction,
                    ),
                    **document,
                }
            )
        return records


def _legacy_turn_key(input_text: str, output_text: str) -> str:
    payload = (
        _normalised_text_key(input_text) + "\0" + _normalised_text_key(output_text)
    )
    return _sha256_bytes(payload.encode("utf-8"))


def extract_journal(
    path: Path,
    documents: DocumentAccumulator,
    *,
    seed: str,
    validation_fraction: float,
    min_chars: int,
) -> tuple[list[dict[str, Any]], int]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise DatasetError(f"{path.name} must contain a list of journal entries")

    legacy_by_key: dict[str, dict[str, Any]] = {}
    duplicate_turns = 0

    for index, item in enumerate(data):
        if not isinstance(item, Mapping):
            raise DatasetError(f"{path.name} entry {index} is not an object")

        timestamp = item.get("timestamp")
        trigger = item.get("trigger")
        documents.add(
            item.get("entry"),
            source="journal.entry",
            source_index=index,
            metadata=_safe_subset(
                item,
                ("timestamp", "trigger", "pfc_state"),
            ),
        )

        context = item.get("context")
        if not isinstance(context, Mapping):
            continue
        input_text = clean_text(context.get("last_input"))
        output_text = clean_text(context.get("last_response"))
        if len(input_text) < min_chars or len(output_text) < min_chars:
            continue

        pair_key = _legacy_turn_key(input_text, output_text)
        if pair_key in legacy_by_key:
            duplicate_turns += 1
            continue

        group = _day_group(timestamp, f"legacy:{pair_key}")
        legacy_by_key[pair_key] = {
            "format_version": DATASET_FORMAT_VERSION,
            "record_id": f"legacy-turn-{pair_key[:24]}",
            "split": assign_split(
                f"legacy-day:{group}",
                seed=seed,
                validation_fraction=validation_fraction,
            ),
            "source": "journal.context",
            "source_index": index,
            "timestamp": timestamp,
            "input_text": input_text,
            "output_text": output_text,
            "expressed": None,
            "alignment_quality": "legacy_unverified",
            "aurora_state": None,
            "regulators": {
                "tension": _safe_scalar(item.get("tension_at_writing")),
                "coherence": _safe_scalar(item.get("coherence_at_writing")),
                "prediction_bias": _safe_scalar(item.get("bias_at_writing")),
                "pfc_state": _safe_scalar(item.get("pfc_state")),
            },
            "events": {
                "trigger": _safe_scalar(trigger),
                "dominant_emotion": _safe_scalar(context.get("dominant_emotion")),
            },
        }

    return list(
        sorted(legacy_by_key.values(), key=lambda row: row["record_id"])
    ), duplicate_turns


def extract_memories(path: Path, documents: DocumentAccumulator) -> None:
    data = _load_json(path)
    if not isinstance(data, Mapping) or not isinstance(data.get("memories"), list):
        raise DatasetError(f"{path.name} must contain a 'memories' list")

    for index, item in enumerate(data["memories"]):
        if not isinstance(item, Mapping):
            raise DatasetError(f"{path.name} memory {index} is not an object")
        metadata = item.get("metadata")
        safe_metadata = {
            "memory_type": _safe_scalar(item.get("memory_type")),
            **_safe_subset(
                metadata,
                ("encoding_emotion", "encoded_at", "promoted_at"),
            ),
        }
        documents.add(
            item.get("summary"),
            source="memory.summary",
            source_index=index,
            metadata=safe_metadata,
        )


def _validate_stateful_record(
    record: Any,
    *,
    filename: str,
    line_number: int,
    seed: str,
    validation_fraction: float,
) -> dict[str, Any]:
    location = f"{filename}:{line_number}"
    if not isinstance(record, Mapping):
        raise DatasetError(f"{location} is not a JSON object")

    input_text = clean_text(record.get("input_text"))
    if not input_text:
        raise DatasetError(f"{location} has no usable input_text")

    raw_output = record.get("output_text")
    if raw_output is not None and not isinstance(raw_output, str):
        raise DatasetError(f"{location} output_text must be a string or null")
    output_text = clean_text(raw_output) if raw_output is not None else None
    if raw_output is not None and not output_text:
        output_text = None

    expressed = record.get("expressed")
    if not isinstance(expressed, bool):
        raise DatasetError(f"{location} expressed must be boolean")
    if expressed != (output_text is not None):
        raise DatasetError(f"{location} expressed/output_text disagree")

    state_record = record.get("aurora_state")
    if not isinstance(state_record, Mapping):
        raise DatasetError(f"{location} has no Aurora state record")
    try:
        state = AuroraState171.from_record(state_record)
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"{location} has an invalid Aurora state") from exc

    session_id = clean_text(record.get("session_id")) or filename
    raw_turn = record.get("turn")
    try:
        turn_number = int(raw_turn)  # type: ignore[arg-type]  # None is rejected by the except below
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"{location} turn must be an integer") from exc

    timestamp = record.get("timestamp")
    identity_payload = json.dumps(
        {
            "session_id": session_id,
            "turn": turn_number,
            "timestamp": timestamp,
            "input_sha256": text_fingerprint(input_text),
            "state_sha256": _sha256_bytes(
                json.dumps(state.values, separators=(",", ":")).encode("utf-8")
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    record_id = _sha256_bytes(identity_payload.encode("utf-8"))

    # An aurora-state-171-effective/v4 capture stores the regulators as
    # telemetry beside the state, under "cognitive_regulators". The
    # superseded v1 capture used "regulators".
    regulators = _validate_regulators(
        record.get(CAPTURE_REGULATORS_KEY),
        location=location,
    )
    events = _safe_subset(
        record.get("events"),
        ("dominant_emotion", "memory_writes", "curiosity_triggered"),
    )

    return {
        "format_version": DATASET_FORMAT_VERSION,
        "record_id": f"stateful-turn-{record_id[:24]}",
        "split": assign_split(
            f"session:{session_id}",
            seed=seed,
            validation_fraction=validation_fraction,
        ),
        "source": clean_text(record.get("source")) or "unknown",
        "session_id": session_id,
        "turn": turn_number,
        "timestamp": timestamp,
        "input_text": input_text,
        "output_text": output_text,
        "expressed": expressed,
        "alignment_quality": "exact_turn_capture",
        "aurora_state": state.to_record(),
        "regulators": regulators,
        "events": events,
    }


def extract_stateful_sessions(
    sessions_dir: Path | None,
    *,
    seed: str,
    validation_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if sessions_dir is None:
        return [], []
    if not sessions_dir.is_dir():
        raise DatasetError(f"Session directory not found: {sessions_dir}")

    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for path in sorted(sessions_dir.glob(SESSION_GLOB)):
        sources.append(_source_descriptor(path, "stateful_session_jsonl"))
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise DatasetError(
                f"Could not read UTF-8 session file {path.name}"
            ) from exc

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"{path.name}:{line_number} is invalid JSON"
                ) from exc
            record = _validate_stateful_record(
                raw_record,
                filename=path.name,
                line_number=line_number,
                seed=seed,
                validation_fraction=validation_fraction,
            )
            if record["record_id"] in seen_ids:
                raise DatasetError(
                    f"Duplicate stateful turn identity in {path.name}:{line_number}"
                )
            seen_ids.add(record["record_id"])
            records.append(record)

    records.sort(key=lambda row: (row["session_id"], row["turn"], row["record_id"]))
    return records, sources


def _validate_prebuilt_stateful_record(
    record: Any,
    *,
    filename: str,
    line_number: int,
) -> dict[str, Any]:
    location = f"{filename}:{line_number}"
    if not isinstance(record, Mapping):
        raise DatasetError(f"{location} is not a JSON object")
    if set(record) != PREBUILT_STATEFUL_KEYS:
        missing = sorted(PREBUILT_STATEFUL_KEYS - set(record))
        unexpected = sorted(set(record) - PREBUILT_STATEFUL_KEYS)
        raise DatasetError(
            f"{location} prebuilt stateful record keys violate allowlist: "
            f"missing={missing}, unexpected={unexpected}"
        )
    if record.get("format_version") != DATASET_FORMAT_VERSION:
        raise DatasetError(f"{location} unsupported stateful format_version")

    record_id = record.get("record_id")
    if not isinstance(record_id, str) or not record_id.startswith("stateful-turn-"):
        raise DatasetError(f"{location} has invalid stateful record_id")

    split = record.get("split")
    if split not in {"train", "validation"}:
        raise DatasetError(f"{location} split must be 'train' or 'validation'")

    if record.get("alignment_quality") != "exact_turn_capture":
        raise DatasetError(f"{location} alignment_quality must be 'exact_turn_capture'")

    raw_source = record.get("source")
    source = clean_text(raw_source)
    if not isinstance(raw_source, str) or not source or raw_source != source:
        raise DatasetError(f"{location} has invalid source")
    if source == SYNTHETIC_ROLLOUT_SOURCE:
        raise DatasetError(
            f"{location} synthetic rollout source cannot enter stateful_turns.jsonl"
        )

    raw_session_id = record.get("session_id")
    session_id = clean_text(raw_session_id)
    if (
        not isinstance(raw_session_id, str)
        or not session_id
        or raw_session_id != session_id
    ):
        raise DatasetError(f"{location} has invalid session_id")

    turn_number = record.get("turn")
    if isinstance(turn_number, bool) or not isinstance(turn_number, int):
        raise DatasetError(f"{location} turn must be an integer")

    raw_input = record.get("input_text")
    input_text = clean_text(raw_input)
    if not isinstance(raw_input, str) or not input_text or raw_input != input_text:
        raise DatasetError(f"{location} has invalid or uncleaned input_text")

    raw_output = record.get("output_text")
    if raw_output is not None and not isinstance(raw_output, str):
        raise DatasetError(f"{location} output_text must be a string or null")
    output_text = clean_text(raw_output) if raw_output is not None else None
    if raw_output is not None and (not output_text or raw_output != output_text):
        raise DatasetError(f"{location} has invalid or uncleaned output_text")

    expressed = record.get("expressed")
    if not isinstance(expressed, bool) or expressed != (output_text is not None):
        raise DatasetError(f"{location} expressed/output_text disagree")

    state_record = record.get("aurora_state")
    if not isinstance(state_record, Mapping):
        raise DatasetError(f"{location} has no Aurora state record")
    try:
        state = AuroraState171.from_record(state_record)
        state.normalised_values(
            activation_ceiling=ACTIVATION_CEILING,
            clip=False,
        )
    except (TypeError, ValueError) as exc:
        raise DatasetError(
            f"{location} violates Aurora state or calibration contract: {exc}"
        ) from exc
    if state.source != STATE_SOURCE:
        raise DatasetError(
            f"{location} state source must be {STATE_SOURCE!r}, got {state.source!r}"
        )

    timestamp = record.get("timestamp")
    if not isinstance(timestamp, str) or timestamp != state.captured_at:
        raise DatasetError(
            f"{location} turn timestamp does not match state.captured_at"
        )

    regulators = _validate_regulators(
        record.get("regulators"),
        location=location,
    )
    raw_events = record.get("events")
    if not isinstance(raw_events, Mapping) or not (
        set(raw_events) <= set(ALLOWED_STATEFUL_EVENT_KEYS)
    ):
        raise DatasetError(f"{location} events violate allowlist")
    events = _safe_subset(raw_events, ALLOWED_STATEFUL_EVENT_KEYS)

    return {
        "format_version": DATASET_FORMAT_VERSION,
        "record_id": record_id,
        "split": split,
        "source": source,
        "session_id": session_id,
        "turn": turn_number,
        "timestamp": timestamp,
        "input_text": input_text,
        "output_text": output_text,
        "expressed": expressed,
        "alignment_quality": "exact_turn_capture",
        "aurora_state": state.to_record(),
        "regulators": regulators,
        "events": events,
    }


def extract_prebuilt_stateful_turns(
    prebuilt_path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if prebuilt_path is None:
        return [], []
    if not prebuilt_path.is_file():
        raise DatasetError(f"Prebuilt stateful turns file not found: {prebuilt_path}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    try:
        lines = prebuilt_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetError(
            f"Could not read UTF-8 prebuilt stateful turns file {prebuilt_path.name}"
        ) from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw_record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(
                f"{prebuilt_path.name}:{line_number} is invalid JSON"
            ) from exc
        validated = _validate_prebuilt_stateful_record(
            raw_record,
            filename=prebuilt_path.name,
            line_number=line_number,
        )
        if validated["record_id"] in seen_ids:
            raise DatasetError(
                f"Duplicate stateful turn identity in {prebuilt_path.name}:{line_number}"
            )
        seen_ids.add(validated["record_id"])
        records.append(validated)

    if not records:
        raise DatasetError(
            f"Prebuilt stateful turns file contains no records: {prebuilt_path.name}"
        )
    records.sort(key=lambda row: (row["session_id"], row["turn"], row["record_id"]))
    return records, [_source_descriptor(prebuilt_path, "prebuilt_stateful_turns_jsonl")]


def _validate_synthetic_rollout_record(
    record: Any,
    *,
    filename: str,
    line_number: int,
    seed: str,
    validation_fraction: float,
) -> dict[str, Any]:
    location = f"{filename}:{line_number}"
    if not isinstance(record, Mapping):
        raise DatasetError(f"{location} is not a JSON object")

    source = clean_text(record.get("source"))
    if source != SYNTHETIC_ROLLOUT_SOURCE:
        raise DatasetError(
            f"{location} synthetic rollout source must be "
            f"{SYNTHETIC_ROLLOUT_SOURCE!r}, got {source!r}"
        )

    alignment = record.get("alignment_quality", SYNTHETIC_ALIGNMENT_QUALITY)
    if alignment != SYNTHETIC_ALIGNMENT_QUALITY:
        raise DatasetError(
            f"{location} alignment_quality must be "
            f"{SYNTHETIC_ALIGNMENT_QUALITY!r}, got {alignment!r}"
        )

    input_text = clean_text(record.get("input_text"))
    if not input_text:
        raise DatasetError(f"{location} has no usable input_text")

    raw_output = record.get("output_text")
    if not isinstance(raw_output, str):
        raise DatasetError(f"{location} synthetic rollout requires string output_text")
    output_text = clean_text(raw_output)
    if not output_text:
        raise DatasetError(f"{location} has no usable output_text")

    expressed = record.get("expressed", True)
    if expressed is not True:
        raise DatasetError(f"{location} synthetic rollout must have expressed=true")

    state_record = record.get("aurora_state")
    if not isinstance(state_record, Mapping):
        raise DatasetError(f"{location} has no Aurora state record")
    try:
        state = AuroraState171.from_record(state_record)
    except (TypeError, ValueError) as exc:
        raise DatasetError(f"{location} has an invalid Aurora state") from exc

    if state.source == STATE_SOURCE or state.source != SYNTHETIC_ROLLOUT_SOURCE:
        raise DatasetError(
            f"{location} synthetic rollout aurora_state.source must be "
            f"{SYNTHETIC_ROLLOUT_SOURCE!r} (never {STATE_SOURCE!r})"
        )
    try:
        state.normalised_values(
            activation_ceiling=ACTIVATION_CEILING,
            clip=False,
        )
    except (TypeError, ValueError) as exc:
        raise DatasetError(
            f"{location} state violates frozen calibration ceiling: {exc}"
        ) from exc

    regulators = _validate_regulators(
        record.get(CAPTURE_REGULATORS_KEY),
        location=location,
    )

    raw_turn = record.get("turn", line_number)
    if isinstance(raw_turn, bool) or not isinstance(raw_turn, int) or raw_turn < 0:
        raise DatasetError(f"{location} turn must be a non-negative integer")

    timestamp = record.get("timestamp", state.captured_at)
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise DatasetError(f"{location} timestamp must be a non-empty string")

    session_id = (
        clean_text(record.get("rollout_group") or record.get("session_id"))
        or Path(filename).stem
    )
    identity_payload = json.dumps(
        {
            "source": SYNTHETIC_ROLLOUT_SOURCE,
            "session_id": session_id,
            "turn": raw_turn,
            "timestamp": timestamp,
            "input_sha256": text_fingerprint(input_text),
            "output_sha256": text_fingerprint(output_text),
            "state_sha256": _sha256_bytes(
                json.dumps(state.values, separators=(",", ":")).encode("utf-8")
            ),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    record_id = _sha256_bytes(identity_payload.encode("utf-8"))
    teacher_model = clean_text(record.get("teacher_model")) or None

    return {
        "format_version": DATASET_FORMAT_VERSION,
        "record_id": f"synthetic-rollout-{record_id[:24]}",
        "split": assign_split(
            f"synthetic-session:{session_id}",
            seed=seed,
            validation_fraction=validation_fraction,
        ),
        "source": SYNTHETIC_ROLLOUT_SOURCE,
        "session_id": session_id,
        "turn": raw_turn,
        "timestamp": timestamp,
        "input_text": input_text,
        "output_text": output_text,
        "expressed": True,
        "alignment_quality": SYNTHETIC_ALIGNMENT_QUALITY,
        "aurora_state": state.to_record(),
        "regulators": regulators,
        "teacher_model": teacher_model,
    }


def extract_synthetic_rollouts(
    paths: Iterable[Path],
    *,
    seed: str,
    validation_fraction: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for path in sorted(paths, key=lambda value: str(value)):
        if not path.is_file():
            raise DatasetError(f"Synthetic rollouts file not found: {path}")
        sources.append(_source_descriptor(path, "synthetic_teacher_rollout_jsonl"))
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise DatasetError(
                f"Could not read UTF-8 synthetic rollouts file {path.name}"
            ) from exc

        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                raw_record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"{path.name}:{line_number} is invalid JSON"
                ) from exc
            validated = _validate_synthetic_rollout_record(
                raw_record,
                filename=path.name,
                line_number=line_number,
                seed=seed,
                validation_fraction=validation_fraction,
            )
            if validated["record_id"] in seen_ids:
                raise DatasetError(
                    f"Duplicate synthetic rollout identity in {path.name}:{line_number}"
                )
            seen_ids.add(validated["record_id"])
            records.append(validated)

    records.sort(key=lambda row: (row["session_id"], row["turn"], row["record_id"]))
    return records, sources


def _iter_general_paragraphs(path: Path) -> Iterator[str]:
    """Stream paragraphs matching ``re.split(r"\\n\\s*\\n+", path.read_text("utf-8"))``."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            buf: list[str] = []
            in_sep = False
            saw_any = False
            last_ended_with_nl = False
            for line_idx, raw_line in enumerate(handle):
                saw_any = True
                has_nl = raw_line.endswith("\n")
                last_ended_with_nl = has_nl
                content = raw_line[:-1] if has_nl else raw_line
                if line_idx == 0:
                    buf.append(content)
                    continue
                if has_nl and (content == "" or content.isspace()):
                    if not in_sep:
                        yield "\n".join(buf)
                        buf = []
                        in_sep = True
                else:
                    if in_sep:
                        buf = [content]
                        in_sep = False
                    else:
                        buf.append(content)
            if not saw_any:
                yield ""
            elif last_ended_with_nl:
                if in_sep:
                    yield ""
                else:
                    buf.append("")
                    yield "\n".join(buf)
            else:
                yield "\n".join(buf)
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetError(f"General text is not valid UTF-8: {path.name}") from exc


def extract_general_text(
    paths: Iterable[Path],
    documents: DocumentAccumulator,
) -> list[dict[str, Any]]:
    sources = []
    for path in sorted(paths, key=lambda value: str(value)):
        if not path.is_file():
            raise DatasetError(f"General text file not found: {path}")
        sources.append(_source_descriptor(path, "general_text"))
        for index, paragraph in enumerate(_iter_general_paragraphs(path)):
            documents.add(
                paragraph,
                source="general.text",
                source_index=index,
                metadata={"source_name": path.name},
            )
    return sources


def extract_code_jsonl(
    paths: Iterable[Path],
    documents: DocumentAccumulator,
) -> list[dict[str, Any]]:
    sources = []
    for path in sorted(paths, key=lambda value: str(value)):
        if not path.is_file():
            raise DatasetError(f"Code JSONL file not found: {path}")
        sources.append(_source_descriptor(path, "code_jsonl"))
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise DatasetError(
                            f"{path.name}:{line_number} is invalid JSON"
                        ) from exc
                    if not isinstance(record, Mapping) or not isinstance(
                        record.get("text"), str
                    ):
                        raise DatasetError(
                            f"{path.name}:{line_number} must be a JSON object with string 'text'"
                        )
                    documents.add(
                        record["text"],
                        source="general.code",
                        source_index=line_number - 1,
                        metadata={"source_name": path.name},
                        preserve_newlines=True,
                    )
        except (OSError, UnicodeDecodeError) as exc:
            raise DatasetError(f"Code JSONL is not valid UTF-8: {path.name}") from exc
    return sources


def _split_counts(records: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(record.get("split", "unknown") for record in records)
    return dict(sorted(counts.items()))


def _tokenizer_texts(
    documents: Sequence[Mapping[str, Any]],
    legacy_turns: Sequence[Mapping[str, Any]],
    stateful_turns: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Use train-split text only and globally deduplicate individual strings."""
    by_key: dict[str, str] = {}

    def add(text: Any) -> None:
        cleaned = clean_text(text)
        if cleaned:
            by_key.setdefault(text_fingerprint(cleaned), cleaned)

    for document in documents:
        if document["split"] == "train":
            provenance = document.get("provenance")
            first_source = (
                provenance[0].get("source")
                if isinstance(provenance, Sequence)
                and provenance
                and isinstance(provenance[0], Mapping)
                else None
            )
            doc_text = document.get("text")
            dedup_sha = document.get("dedup_sha256")
            if (
                first_source != "general.code"
                and isinstance(doc_text, str)
                and doc_text
                and isinstance(dedup_sha, str)
            ):
                by_key.setdefault(dedup_sha, doc_text)
            else:
                add(doc_text)
    for turn in [*legacy_turns, *stateful_turns]:
        if turn["split"] == "train":
            add(turn["input_text"])
            add(turn.get("output_text"))

    return [by_key[key] for key in sorted(by_key)]


def _jsonl_bytes(records: Sequence[Mapping[str, Any]]) -> bytes:
    if not records:
        return b""
    text = "\n".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        for record in records
    )
    return (text + "\n").encode("utf-8")


def _iter_jsonl_chunks(records: Sequence[Mapping[str, Any]]) -> Iterator[bytes]:
    for record in records:
        line = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        yield (line + "\n").encode("utf-8")


def _iter_line_chunks(lines: Sequence[str]) -> Iterator[bytes]:
    for line in lines:
        yield (line + "\n").encode("utf-8")


def _atomic_write_chunks(
    path: Path,
    chunks: Iterable[bytes],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    digest = hashlib.sha256()
    byte_count = 0
    try:
        with temporary.open("wb") as handle:
            for chunk in chunks:
                handle.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "bytes": byte_count,
        "sha256": digest.hexdigest(),
    }


def _atomic_write(path: Path, data: bytes) -> None:
    _atomic_write_chunks(path, (data,) if data else ())


def prepare_dataset(
    *,
    journal_path: Path | None = None,
    memories_path: Path | None = None,
    sessions_dir: Path | None = None,
    prebuilt_stateful_turns_path: Path | None = None,
    general_text_paths: Sequence[Path] = (),
    code_jsonl_paths: Sequence[Path] = (),
    synthetic_rollout_paths: Sequence[Path] = (),
    seed: str = DEFAULT_SEED,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> dict[str, Any]:
    """Load approved sources and return records plus a text-free audit summary."""
    if sessions_dir is not None and prebuilt_stateful_turns_path is not None:
        raise DatasetError(
            "Cannot combine sessions_dir and prebuilt_stateful_turns_path"
        )
    if (
        journal_path is None
        and memories_path is None
        and sessions_dir is None
        and prebuilt_stateful_turns_path is None
        and not general_text_paths
        and not code_jsonl_paths
        and not synthetic_rollout_paths
    ):
        raise DatasetError("At least one input source is required")
    if min_chars < 1:
        raise ValueError("min_chars must be at least 1")
    # Validate early so empty inputs do not bypass split validation.
    assign_split(
        "validation-check",
        seed=seed,
        validation_fraction=validation_fraction,
    )

    documents = DocumentAccumulator(min_chars=min_chars)
    sources = []
    legacy_turns: list[dict[str, Any]] = []
    legacy_duplicates = 0

    if journal_path is not None:
        if not journal_path.is_file():
            raise DatasetError(f"Journal file not found: {journal_path}")
        sources.append(_source_descriptor(journal_path, "aurora_journal"))
        legacy_turns, legacy_duplicates = extract_journal(
            journal_path,
            documents,
            seed=seed,
            validation_fraction=validation_fraction,
            min_chars=min_chars,
        )

    if memories_path is not None:
        if not memories_path.is_file():
            raise DatasetError(f"Memories file not found: {memories_path}")
        sources.append(_source_descriptor(memories_path, "aurora_memories"))
        extract_memories(memories_path, documents)

    sources.extend(extract_general_text(general_text_paths, documents))
    sources.extend(extract_code_jsonl(code_jsonl_paths, documents))
    if prebuilt_stateful_turns_path is not None:
        stateful_turns, session_sources = extract_prebuilt_stateful_turns(
            prebuilt_stateful_turns_path
        )
    else:
        stateful_turns, session_sources = extract_stateful_sessions(
            sessions_dir,
            seed=seed,
            validation_fraction=validation_fraction,
        )
    sources.extend(session_sources)
    synthetic_rollouts, rollout_sources = extract_synthetic_rollouts(
        synthetic_rollout_paths,
        seed=seed,
        validation_fraction=validation_fraction,
    )
    sources.extend(rollout_sources)

    document_records = documents.records(
        seed=seed,
        validation_fraction=validation_fraction,
    )
    tokenizer_texts = _tokenizer_texts(
        document_records,
        legacy_turns,
        stateful_turns,
    )

    summary = {
        "documents": {
            "total": len(document_records),
            "splits": _split_counts(document_records),
            "duplicates_removed": documents.duplicates,
            "short_or_empty_skipped": documents.skipped_short,
        },
        "legacy_turns": {
            "total": len(legacy_turns),
            "splits": _split_counts(legacy_turns),
            "duplicates_removed": legacy_duplicates,
            "alignment_quality": "legacy_unverified",
        },
        "stateful_turns": {
            "total": len(stateful_turns),
            "splits": _split_counts(stateful_turns),
            "alignment_quality": "exact_turn_capture",
        },
        "synthetic_rollouts": {
            "total": len(synthetic_rollouts),
            "splits": _split_counts(synthetic_rollouts),
            "alignment_quality": SYNTHETIC_ALIGNMENT_QUALITY,
            "source": SYNTHETIC_ROLLOUT_SOURCE,
        },
        "tokenizer_train_texts": len(tokenizer_texts),
    }

    return {
        "documents": document_records,
        "legacy_turns": legacy_turns,
        "stateful_turns": stateful_turns,
        "synthetic_rollouts": synthetic_rollouts,
        "tokenizer_texts": tokenizer_texts,
        "sources": sources,
        "summary": summary,
        "settings": {
            "seed": seed,
            "validation_fraction": validation_fraction,
            "min_chars": min_chars,
        },
    }


def write_dataset(
    prepared: Mapping[str, Any],
    output_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write all outputs atomically and return the complete manifest."""
    targets = {name: output_dir / name for name in OUTPUT_FILENAMES}
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise DatasetError(
            f"Output already exists ({names}); pass --overwrite explicitly"
        )

    output_descriptors: dict[str, dict[str, Any]] = {}
    chunk_builders: tuple[tuple[str, Iterable[bytes]], ...] = (
        ("documents.jsonl", _iter_jsonl_chunks(prepared["documents"])),
        ("legacy_turns.jsonl", _iter_jsonl_chunks(prepared["legacy_turns"])),
        ("stateful_turns.jsonl", _iter_jsonl_chunks(prepared["stateful_turns"])),
        (
            SYNTHETIC_ROLLOUTS_FILENAME,
            _iter_jsonl_chunks(prepared.get("synthetic_rollouts", ())),
        ),
        ("tokenizer_corpus.txt", _iter_line_chunks(prepared["tokenizer_texts"])),
    )
    for name, chunks in chunk_builders:
        output_descriptors[name] = _atomic_write_chunks(targets[name], chunks)

    manifest = {
        "dataset_format_version": DATASET_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": prepared["settings"],
        "sources": prepared["sources"],
        "summary": prepared["summary"],
        "privacy_contract": {
            "allowlisted_text_fields": [
                "journal.entry",
                "journal.context.last_input",
                "journal.context.last_response",
                "memories.summary",
                "session.input_text",
                "session.output_text",
                "general_text",
                "synthetic_rollouts.input_text",
                "synthetic_rollouts.output_text",
            ],
            "excluded_fields": [
                "embedding",
                "raw_fragments",
                "memory metadata outside the explicit allowlist",
                "journal context outside the explicit allowlist",
                "backup files",
                "live state files",
                "Minecraft logs",
            ],
            "legacy_turn_policy": (
                "kept separate and tagged legacy_unverified; never represented "
                "as exact state-aligned supervision"
            ),
            "synthetic_rollout_policy": (
                f"kept separate in {SYNTHETIC_ROLLOUTS_FILENAME} under "
                f"source={SYNTHETIC_ROLLOUT_SOURCE}; never written to "
                "stateful_turns.jsonl or counted toward readiness Gate 2"
            ),
        },
        "outputs": output_descriptors,
    }
    manifest_bytes = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _atomic_write(targets["manifest.json"], manifest_bytes)
    return manifest


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--memories", type=Path)
    parser.add_argument("--sessions-dir", type=Path)
    parser.add_argument(
        "--prebuilt-stateful-turns",
        type=Path,
        help=(
            "Reuse a previously built and allowlist-verified stateful_turns.jsonl "
            "without re-reading raw session logs (mutually exclusive with "
            "--sessions-dir)."
        ),
    )
    parser.add_argument(
        "--general-text",
        type=Path,
        action="append",
        default=[],
        help="UTF-8 general-corpus text file; repeat for multiple files.",
    )
    parser.add_argument(
        "--code-jsonl",
        type=Path,
        action="append",
        default=[],
        help=(
            "UTF-8 JSONL code corpus ({'text': ...}) preserving newlines and "
            "indentation; repeat for multiple files."
        ),
    )
    parser.add_argument(
        "--synthetic-rollouts",
        type=Path,
        action="append",
        default=[],
        help=(
            "Calibrated teacher rollout JSONL (source=soup_teacher_rollout_v1); "
            "repeat for multiple files."
        ),
    )
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser(
        "audit",
        help="Inspect counts, splits, duplicates, and hashes without writing text.",
    )
    _add_source_arguments(audit)

    build = subparsers.add_parser(
        "build",
        help="Build deterministic JSONL datasets and tokenizer corpus.",
    )
    _add_source_arguments(build)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--overwrite", action="store_true")
    return parser


def _prepare_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return prepare_dataset(
        journal_path=args.journal,
        memories_path=args.memories,
        sessions_dir=args.sessions_dir,
        prebuilt_stateful_turns_path=args.prebuilt_stateful_turns,
        general_text_paths=args.general_text,
        code_jsonl_paths=args.code_jsonl,
        synthetic_rollout_paths=args.synthetic_rollouts,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        min_chars=args.min_chars,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        prepared = _prepare_from_args(args)
        if args.command == "audit":
            report = {
                "settings": prepared["settings"],
                "sources": prepared["sources"],
                "summary": prepared["summary"],
            }
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        manifest = write_dataset(
            prepared,
            args.output,
            overwrite=args.overwrite,
        )
        print(f"Built AuroraLM dataset in {args.output.resolve()}")
        print(json.dumps(manifest["summary"], indent=2, sort_keys=True))
        return 0
    except (DatasetError, OSError, ValueError) as exc:
        print(f"Dataset build failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
