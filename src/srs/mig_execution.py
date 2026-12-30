"""MIG v0.1-compatible envelopes for SRS experiment work items.

This module implements the message envelope and validation contract only. It
does not vendor or embed the MIG gateway runtime.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

MIG_VERSION = "0.1"
PHASE45_CAPABILITY = "srs.experiments.phase45.run_seed"


def build_phase45_seed_job(seed: int, config: dict[str, Any]) -> dict[str, Any]:
    """Build a MIG-shaped INVOKE envelope for one deterministic seed cluster."""
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {
        "header": {
            "mig_version": MIG_VERSION,
            "message_id": str(uuid4()),
            "timestamp": now,
            "tenant_id": "srs-research",
            "session_id": None,
            "traceparent": None,
            "idempotency_key": f"phase45:{config['experiment_seed']}:{int(seed)}",
            "deadline_ms": 1_800_000,
            "meta": {
                "srs.experiment": "srui_phase_4_5_capacity_aware_routing_recovery_v1",
                "srs.seed": int(seed),
                "srs.execution_contract": "mig-v0.1-invoke-envelope",
            },
        },
        "capability": PHASE45_CAPABILITY,
        "payload": {"seed": int(seed), "config": config},
    }


def validate_phase45_seed_job(job: dict[str, Any]) -> dict[str, Any]:
    """Validate the subset of MIG v0.1 INVOKE envelope required by this worker."""
    if not isinstance(job, dict):
        raise ValueError("MIG job must be an object")
    header = job.get("header")
    payload = job.get("payload")
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise ValueError("MIG job requires object header and payload")
    if header.get("mig_version") != MIG_VERSION:
        raise ValueError("unsupported MIG version")
    if not header.get("message_id") or not header.get("tenant_id"):
        raise ValueError("MIG message_id and tenant_id are required")
    if not header.get("idempotency_key"):
        raise ValueError("MIG idempotency_key is required")
    if int(header.get("deadline_ms", 0)) <= 0:
        raise ValueError("MIG deadline_ms must be positive")
    if job.get("capability") != PHASE45_CAPABILITY:
        raise ValueError("unsupported experiment capability")
    if not isinstance(payload.get("seed"), int) or not isinstance(payload.get("config"), dict):
        raise ValueError("payload requires integer seed and config object")
    return payload
