"""TCP transport framing tests."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator, Mapping

import pytest
from hkrl.transport.factory import make_transport
from hkrl.transport.tcp import MAX_FRAME_BYTES, TcpTransport
from hkrl.utils.config import SecurityConfig, TrainConfig, TransportConfig


class _UnreadableEnvironment(Mapping[str, str]):
    def __getitem__(self, key: str) -> str:
        raise AssertionError(f"environment variable {key!r} must not be read")

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


def _start_server(handler: Callable[[socket.socket], None]) -> tuple[str, int, threading.Thread]:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    host, port = server.getsockname()

    def run() -> None:
        try:
            conn, _ = server.accept()
            with conn:
                handler(conn)
        finally:
            server.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return host, port, thread


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size

    while remaining > 0:
        chunk = conn.recv(remaining)
        if chunk == b"":
            raise ConnectionError("peer closed")
        chunks.append(chunk)
        remaining -= len(chunk)

    return b"".join(chunks)


def test_tcp_transport_sends_and_receives_length_prefixed_frames() -> None:
    received: list[bytes] = []

    def handler(conn: socket.socket) -> None:
        header = _recv_exact(conn, 4)
        (length,) = struct.unpack("<I", header)
        received.append(_recv_exact(conn, length))
        response = b"step-response"
        conn.sendall(struct.pack("<I", len(response)) + response)

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port)

    transport.connect(timeout_s=1.0)
    transport.send(b"step-request")

    assert transport.recv(timeout_s=1.0) == b"step-response"
    assert received == [b"step-request"]
    assert transport.is_connected()

    transport.close()
    assert not transport.is_connected()
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_tcp_transport_recv_timeout() -> None:
    def handler(_conn: socket.socket) -> None:
        time.sleep(0.2)

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port)

    transport.connect(timeout_s=1.0)
    with pytest.raises(TimeoutError):
        transport.recv(timeout_s=0.01)

    transport.close()
    thread.join(timeout=1.0)


def test_tcp_transport_rejects_oversized_frame_header() -> None:
    def handler(conn: socket.socket) -> None:
        conn.sendall(struct.pack("<I", MAX_FRAME_BYTES + 1))

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port)

    transport.connect(timeout_s=1.0)
    with pytest.raises(ValueError, match="frame too large"):
        transport.recv(timeout_s=1.0)

    assert not transport.is_connected()
    thread.join(timeout=1.0)


def test_tcp_transport_optionally_sends_auth_token_before_frames() -> None:
    received: list[bytes] = []

    def handler(conn: socket.socket) -> None:
        for _ in range(2):
            header = _recv_exact(conn, 4)
            (length,) = struct.unpack("<I", header)
            received.append(_recv_exact(conn, length))
        response = b"ok"
        conn.sendall(struct.pack("<I", len(response)) + response)

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port, auth_token="secret")

    transport.connect(timeout_s=1.0)
    transport.send(b"step-request")

    assert transport.recv(timeout_s=1.0) == b"ok"
    assert received == [b"HKRL_AUTH\0secret", b"step-request"]

    transport.close()
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_tcp_transport_rejects_empty_auth_token() -> None:
    with pytest.raises(ValueError, match="auth_token"):
        TcpTransport(auth_token="")


def test_tcp_factory_does_not_read_auth_when_disabled() -> None:
    config = TrainConfig(
        transport=TransportConfig(host="example.invalid"),
        security=SecurityConfig(require_token=False),
    )

    transport = make_transport(config, environ=_UnreadableEnvironment())

    assert isinstance(transport, TcpTransport)
    assert transport.host == "example.invalid"
    assert transport.auth_token is None


def test_tcp_factory_rejects_remote_auth_before_reading_environment() -> None:
    config = TrainConfig(
        transport=TransportConfig(host="attacker.example"),
        security=SecurityConfig(require_token=True),
    )

    with pytest.raises(ValueError, match="loopback"):
        make_transport(config, environ=_UnreadableEnvironment())


def test_tcp_factory_reads_fixed_token_for_loopback_auth() -> None:
    config = TrainConfig(
        transport=TransportConfig(host="127.0.0.1"),
        security=SecurityConfig(require_token=True),
    )

    transport = make_transport(
        config,
        environ={
            "HKRL_AUTH_TOKEN": "local-game-token",
            "AWS_SECRET_ACCESS_KEY": "unrelated-cloud-secret",
        },
    )

    assert isinstance(transport, TcpTransport)
    assert transport.host == "127.0.0.1"
    assert transport.auth_token == "local-game-token"
