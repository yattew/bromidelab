"""Control-plane IPC message types and framing constants (swappable transport)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

# 1 MiB ceiling checked BEFORE readexactly() to prevent corrupt-length OOM.
MAX_IPC_FRAME_BYTES = 1_048_576


class MsgType(StrEnum):
    # Orchestrator -> Worker
    JOB = "JOB"
    KILL_JOB = "KILL_JOB"
    SET_COMPUTE_PROFILE = "SET_COMPUTE_PROFILE"
    SHUTDOWN = "SHUTDOWN"
    PING = "PING"

    # Worker -> Orchestrator
    READY = "READY"
    HEARTBEAT = "HEARTBEAT"
    PROGRESS = "PROGRESS"
    DONE = "DONE"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"
    SHUTDOWN_ACK = "SHUTDOWN_ACK"


class IpcEnvelope(BaseModel):
    """Uniform JSON envelope carried over any TransportPort implementation."""

    model_config = ConfigDict(extra="ignore")

    type: MsgType
    worker_epoch: int = 0
    session_epoch: int = 0
    payload: dict[str, Any] = {}
