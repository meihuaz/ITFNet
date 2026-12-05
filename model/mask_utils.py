"""Strict parsing and application of passage-specific source--lag masks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


DYNAMIC_PHYSICAL_GROUPS = {"ssh_eof", "wind_stress", "sss_eof", "sst_eof"}


def parse_yaml_scalar(value: str) -> object:
    text = value.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text.strip("'\"")


def physical_group_for_source(source: str) -> str:
    if source.startswith("ssh_"):
        return "ssh_eof"
    if source.startswith(("taux_", "tauy_", "curl_", "tau_", "ssw_")):
        return "wind_stress"
    if source.startswith("sss_"):
        return "sss_eof"
    if source.startswith("sst_"):
        return "sst_eof"
    return "unknown"


def load_causal_prior_mask_yaml(path: str | Path) -> dict[str, object]:
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Causal prior YAML not found: {yaml_path}")

    metadata: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    section = ""
    current: dict[str, object] | None = None
    current_list_key: str | None = None
    for line_number, raw_line in enumerate(
        yaml_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if not raw_line.startswith((" ", "\t")):
            if current is not None and section == "excluded_edges":
                rows.append(current)
                current = None
            key, separator, value = stripped.partition(":")
            if not separator:
                raise ValueError(f"Malformed top-level YAML at {yaml_path}:{line_number}")
            section = key
            metadata[key] = parse_yaml_scalar(value)
            current_list_key = None
            continue

        if section != "excluded_edges":
            continue

        if stripped == "-":
            if current is not None:
                rows.append(current)
            current = {}
            current_list_key = None
            continue

        if stripped.startswith("- "):
            if current is None or current_list_key is None:
                raise ValueError(f"Orphan YAML list item at {yaml_path}:{line_number}")
            values = current.setdefault(current_list_key, [])
            if not isinstance(values, list):
                raise ValueError(f"Expected a YAML list at {yaml_path}:{line_number}")
            values.append(parse_yaml_scalar(stripped[2:]))
            continue

        key, separator, value = stripped.partition(":")
        if not separator:
            raise ValueError(f"Malformed excluded edge at {yaml_path}:{line_number}")
        if current is None:
            raise ValueError(f"Excluded edge has no list marker at {yaml_path}:{line_number}")
        if value.strip():
            current[key] = parse_yaml_scalar(value)
            current_list_key = None
        else:
            current[key] = []
            current_list_key = key

    if current is not None and section == "excluded_edges":
        rows.append(current)
    metadata["excluded_edges"] = rows
    return metadata


def validate_causal_prior_document(
    document: dict[str, object],
    *,
    expected_target: str,
    allowed_lag_labels: Iterable[str],
) -> list[dict[str, object]]:
    mask_target = str(document.get("target", ""))
    if mask_target != expected_target:
        raise ValueError(
            f"Causal prior target mismatch: expected {expected_target!r}, "
            f"found {mask_target!r}"
        )

    allowed_lags = set(allowed_lag_labels)
    raw_edges = document.get("excluded_edges")
    if not isinstance(raw_edges, list):
        raise ValueError("Causal prior YAML must contain an excluded_edges list")

    edges: list[dict[str, object]] = []
    for edge_number, raw_edge in enumerate(raw_edges, start=1):
        if not isinstance(raw_edge, dict):
            raise ValueError(f"Excluded edge {edge_number} must be a mapping")
        source = str(raw_edge.get("source", ""))
        edge_target = str(raw_edge.get("target", ""))
        lag_labels = raw_edge.get("lag_windows")
        if not source:
            raise ValueError(f"Excluded edge {edge_number} has no source")
        if physical_group_for_source(source) == "unknown":
            raise ValueError(
                f"Excluded edge {edge_number} has an unknown source label: {source!r}"
            )
        if edge_target != expected_target:
            raise ValueError(
                f"Excluded edge {edge_number} target mismatch: expected "
                f"{expected_target!r}, found {edge_target!r}"
            )
        if isinstance(lag_labels, str):
            lag_labels = [lag_labels]
        if not isinstance(lag_labels, list) or not lag_labels:
            raise ValueError(f"Excluded edge {edge_number} has no lag windows")
        unknown_lags = [str(label) for label in lag_labels if str(label) not in allowed_lags]
        if unknown_lags:
            raise ValueError(
                f"Excluded edge {edge_number} has unknown lag windows: {unknown_lags}"
            )
        edges.append(raw_edge)
    return edges


def validate_causal_prior_yaml(
    path: str | Path,
    *,
    expected_target: str,
    allowed_lag_labels: Iterable[str],
) -> list[dict[str, object]]:
    return validate_causal_prior_document(
        load_causal_prior_mask_yaml(path),
        expected_target=expected_target,
        allowed_lag_labels=allowed_lag_labels,
    )


def load_excluded_edges_from_mask_yaml(path: str | Path) -> list[dict[str, object]]:
    """Backward-compatible loader for callers that only need excluded edges."""
    document = load_causal_prior_mask_yaml(path)
    edges = document.get("excluded_edges")
    if not isinstance(edges, list):
        raise ValueError("Causal prior YAML must contain an excluded_edges list")
    return [edge for edge in edges if isinstance(edge, dict)]


def apply_causal_prior_mask(
    source_lag_mask: list[list[float]],
    causal_prior_yaml: str | Path | None,
    source_labels: list[str],
    num_dynamic_sources: int,
    lag_windows: list[tuple[int, int]],
    *,
    expected_target: str,
) -> tuple[list[list[float]], dict[str, object]]:
    if causal_prior_yaml is None:
        return source_lag_mask, {
            "path": None,
            "excluded_edges": 0,
            "applied_edges": 0,
            "skipped_edges": 0,
            "skipped_removed_source_edges": 0,
        }

    dynamic_labels = source_labels[:num_dynamic_sources]
    if len(set(dynamic_labels)) != len(dynamic_labels):
        raise ValueError("Dynamic source labels must be unique before applying a mask")
    dynamic_source_to_pos = {label: pos for pos, label in enumerate(dynamic_labels)}
    active_groups = {physical_group_for_source(label) for label in dynamic_labels}
    if "unknown" in active_groups:
        unknown = [label for label in dynamic_labels if physical_group_for_source(label) == "unknown"]
        raise ValueError(f"Cannot classify active dynamic source labels: {unknown}")

    lag_to_idx = {
        f"{int(start)}:{int(end)}": idx
        for idx, (start, end) in enumerate(lag_windows)
    }
    excluded_edges = validate_causal_prior_yaml(
        causal_prior_yaml,
        expected_target=expected_target,
        allowed_lag_labels=lag_to_idx,
    )

    applied = 0
    skipped_removed = 0
    for edge_number, edge in enumerate(excluded_edges, start=1):
        source = str(edge["source"])
        source_pos = dynamic_source_to_pos.get(source)
        lag_labels = edge["lag_windows"]
        if isinstance(lag_labels, str):
            lag_labels = [lag_labels]

        if source_pos is None:
            source_group = physical_group_for_source(source)
            if source_group in DYNAMIC_PHYSICAL_GROUPS - active_groups:
                skipped_removed += len(lag_labels)
                continue
            raise ValueError(
                f"Excluded edge {edge_number} references source {source!r}, which is "
                "missing from an active physical group"
            )

        for lag_label in lag_labels:
            lag_idx = lag_to_idx[str(lag_label)]
            if source_lag_mask[lag_idx][source_pos] != 0.0:
                source_lag_mask[lag_idx][source_pos] = 0.0
                applied += 1

    retained_edges = sum(value > 0.0 for row in source_lag_mask for value in row)
    if retained_edges == 0:
        raise ValueError("Causal prior removed every active source--lag edge")

    return source_lag_mask, {
        "path": str(causal_prior_yaml),
        "target": expected_target,
        "excluded_edges": len(excluded_edges),
        "applied_edges": applied,
        "skipped_edges": skipped_removed,
        "skipped_removed_source_edges": skipped_removed,
        "retained_edges": retained_edges,
        "application": "global_source_lag_mask",
    }
