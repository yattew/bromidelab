"""Swappable IPC transport boundary + fast local AF_UNIX implementation.

Guarantees:
- 4-byte big-endian length-prefixed JSON frames.
- MAX_IPC_FRAME_BYTES enforced before reading payload.
- Per-connection asyncio.Lock around single concatenated write + drain (zero interleaving).
- Epoch-stamped socket files so exiting workers never unlink a replacement worker's socket.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import hmac
import json
import os
from pathlib import Path
import secrets
import socket
import struct
from typing import Protocol

from pydantic import ValidationError

from bromidelab.hardware import get_hardware_profile
from bromidelab.ipc.protocol import MAX_IPC_FRAME_BYTES, IpcEnvelope, MsgType

_HEADER = struct.Struct(">I")


class TransportError(RuntimeError):
    """Raised on framing violations or closed IPC connections."""


def encode_frame(envelope: IpcEnvelope) -> bytes:
    body = json.dumps(envelope.model_dump(mode="json"), separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_IPC_FRAME_BYTES:
        raise TransportError(f"IPC frame too large: {len(body)} > {MAX_IPC_FRAME_BYTES}")
    return _HEADER.pack(len(body)) + body


async def read_frame(reader: asyncio.StreamReader) -> IpcEnvelope | None:
    """Read one framed envelope, returning None on clean EOF."""
    try:
        hdr = await reader.readexactly(_HEADER.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            return None
        raise TransportError("Truncated IPC frame header") from exc
    (length,) = _HEADER.unpack(hdr)
    if length <= 0 or length > MAX_IPC_FRAME_BYTES:
        raise TransportError(f"Invalid IPC frame length: {length}")
    try:
        body = await reader.readexactly(length)
    except asyncio.IncompleteReadError as exc:
        raise TransportError("Truncated IPC frame body") from exc
    try:
        data = json.loads(body.decode("utf-8"))
        return IpcEnvelope.model_validate(data)
    except (UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise TransportError("Malformed IPC frame") from exc


class TransportConnection(Protocol):
    async def send(self, envelope: IpcEnvelope) -> None: ...
    async def close(self) -> None: ...


class UdsConnection:
    """Thread/task-safe async writer over an AF_UNIX stream connection."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self._write_lock = asyncio.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed or self.writer.is_closing()

    async def send(self, envelope: IpcEnvelope) -> None:
        if self._closed:
            raise TransportError("IPC connection closed")
        frame = encode_frame(envelope)
        async with self._write_lock:
            if self._closed:
                raise TransportError("IPC connection closed")
            try:
                self.writer.write(frame)
                await self.writer.drain()
            except (ConnectionResetError, BrokenPipeError, OSError) as exc:
                self._closed = True
                raise TransportError("IPC send failed") from exc

    async def recv(self) -> IpcEnvelope | None:
        return await read_frame(self.reader)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except OSError:
            pass


class LocalUdsServer:
    """Orchestrator-side AF_UNIX listener for a single epoch-stamped worker socket."""

    def __init__(
        self,
        socket_path: str,
        on_message: Callable[[IpcEnvelope, UdsConnection], Awaitable[None]],
        on_disconnect: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.socket_path = socket_path
        self._on_message = on_message
        self._on_disconnect = on_disconnect
        self._server: asyncio.AbstractServer | None = None
        self._conn: UdsConnection | None = None
        self._auth_token: str | None = None
        self._connected_event = asyncio.Event()
        self._serve_task: asyncio.Task[None] | None = None

    @property
    def connection(self) -> UdsConnection | None:
        return self._conn

    async def start(self) -> None:
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass
        if get_hardware_profile().ipc_mode == "tcp_loopback":
            self._server = await asyncio.start_server(
                self._handle_client,
                host="127.0.0.1",
                port=0,
                limit=MAX_IPC_FRAME_BYTES + 64,
            )
            sock = self._server.sockets[0] if self._server.sockets else None
            if sock is None:
                raise TransportError("Failed to bind Windows loopback IPC server")
            host, port = sock.getsockname()[:2]
            self._auth_token = secrets.token_hex(16)
            Path(self.socket_path).write_text(
                f"{host}:{port}\n{self._auth_token}", encoding="utf-8"
            )
            return
        self._server = await asyncio.start_unix_server(
            self._handle_client,
            path=self.socket_path,
            limit=MAX_IPC_FRAME_BYTES + 64,
        )
        try:
            os.chmod(self.socket_path, 0o600)
        except OSError:
            pass

    async def wait_connected(self, timeout: float = 15.0) -> UdsConnection:
        await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)
        assert self._conn is not None
        return self._conn

    async def send(self, envelope: IpcEnvelope) -> None:
        conn = self._conn
        if conn is None or conn.closed:
            raise TransportError("Worker not connected")
        await conn.send(envelope)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._conn is not None and not self._conn.closed:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return
        if self._auth_token is not None:
            try:
                raw_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                token = raw_line.decode("utf-8").strip()
            except (asyncio.TimeoutError, UnicodeDecodeError, OSError):
                token = ""
            if not token or not hmac.compare_digest(token, self._auth_token):
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass
                return
            if self._conn is not None and not self._conn.closed:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass
                return
        conn = UdsConnection(reader, writer)
        self._conn = conn
        self._connected_event.set()
        try:
            while True:
                env = await conn.recv()
                if env is None:
                    break
                await self._on_message(env, conn)
        except (TransportError, ConnectionResetError, BrokenPipeError, OSError, json.JSONDecodeError):
            pass
        finally:
            await conn.close()
            if self._conn is conn:
                self._conn = None
                if self._on_disconnect is not None:
                    await self._on_disconnect()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except OSError:
                pass
            self._server = None
        try:
            os.unlink(self.socket_path)
        except FileNotFoundError:
            pass


async def connect_uds(socket_path: str, *, retries: int = 40, delay_s: float = 0.05) -> UdsConnection:
    """Worker-side connect helper with bounded retries while Orchestrator finishes bind."""
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            if get_hardware_profile().ipc_mode == "tcp_loopback":
                raw = Path(socket_path).read_text(encoding="utf-8").strip()
                lines = raw.splitlines()
                endpoint = lines[0].strip() if lines else ""
                token = lines[1].strip() if len(lines) > 1 else ""
                if not token:
                    raise ValueError("Missing IPC auth token")
                host, raw_port = endpoint.rsplit(":", 1)
                reader, writer = await asyncio.open_connection(
                    host=host,
                    port=int(raw_port),
                    limit=MAX_IPC_FRAME_BYTES + 64,
                )
                try:
                    writer.write((token + "\n").encode("utf-8"))
                    await writer.drain()
                except OSError:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except OSError:
                        pass
                    raise
            else:
                reader, writer = await asyncio.open_unix_connection(
                    path=socket_path,
                    limit=MAX_IPC_FRAME_BYTES + 64,
                )
            return UdsConnection(reader, writer)
        except (FileNotFoundError, ConnectionRefusedError, ValueError, OSError) as exc:
            last_err = exc
            await asyncio.sleep(delay_s)
    raise TransportError(f"Failed to connect to IPC socket {socket_path}: {last_err}")


def send_sync_frame(sock: socket.socket, envelope: IpcEnvelope) -> None:
    """Minimal blocking helper for synchronous smoke tests or tools."""
    sock.sendall(encode_frame(envelope))


def make_envelope(
    msg_type: MsgType,
    payload: dict | None = None,
    *,
    worker_epoch: int = 0,
    session_epoch: int = 0,
) -> IpcEnvelope:
    return IpcEnvelope(
        type=msg_type,
        worker_epoch=worker_epoch,
        session_epoch=session_epoch,
        payload=payload or {},
    )
