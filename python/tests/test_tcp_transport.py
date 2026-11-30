"""TCP transport framing tests."""

from __future__ import annotations

import hmac
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator, Mapping

import pytest
from hkrl.transport.factory import make_transport
from hkrl.transport.tcp import (
    AUTH_CHALLENGE_PREFIX,
    AUTH_INIT_PREFIX,
    AUTH_NONCE_BYTES,
    AUTH_PROOF_BYTES,
    AUTH_RESPONSE_PREFIX,
    CLIENT_PROOF_LABEL,
    MAX_FRAME_BYTES,
    SERVER_PROOF_LABEL,
    TcpTransport,
)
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


def _recv_frame(conn: socket.socket) -> bytes:
    header = _recv_exact(conn, 4)
    (length,) = struct.unpack("<I", header)
    return _recv_exact(conn, length)


def _send_frame(conn: socket.socket, payload: bytes) -> None:
    conn.sendall(struct.pack("<I", len(payload)) + payload)


def _auth_proof(token: str, label: bytes, client_nonce: bytes, server_nonce: bytes) -> bytes:
    return hmac.digest(
        token.encode("utf-8"),
        label + client_nonce + server_nonce,
        "sha256",
    )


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


def test_tcp_transport_authenticates_without_sending_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[bytes] = []
    client_nonce = b"C" * AUTH_NONCE_BYTES
    server_nonce = b"S" * AUTH_NONCE_BYTES
    monkeypatch.setattr("hkrl.transport.tcp.secrets.token_bytes", lambda size: client_nonce)

    def handler(conn: socket.socket) -> None:
        received.append(_recv_frame(conn))
        server_proof = _auth_proof(
            "secret",
            SERVER_PROOF_LABEL,
            client_nonce,
            server_nonce,
        )
        _send_frame(conn, AUTH_CHALLENGE_PREFIX + server_nonce + server_proof)
        received.append(_recv_frame(conn))
        received.append(_recv_frame(conn))
        _send_frame(conn, b"ok")

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port, auth_token="secret")

    transport.connect(timeout_s=1.0)
    transport.send(b"step-request")

    assert transport.recv(timeout_s=1.0) == b"ok"
    assert received == [
        AUTH_INIT_PREFIX + client_nonce,
        AUTH_RESPONSE_PREFIX
        + _auth_proof("secret", CLIENT_PROOF_LABEL, client_nonce, server_nonce),
        b"step-request",
    ]

    transport.close()
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_tcp_transport_rejects_unauthenticated_server_without_disclosing_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[bytes] = []
    client_nonce = b"C" * AUTH_NONCE_BYTES
    server_nonce = b"S" * AUTH_NONCE_BYTES
    monkeypatch.setattr("hkrl.transport.tcp.secrets.token_bytes", lambda size: client_nonce)

    def handler(conn: socket.socket) -> None:
        received.append(_recv_frame(conn))
        valid_proof = _auth_proof(
            "secret",
            SERVER_PROOF_LABEL,
            client_nonce,
            server_nonce,
        )
        invalid_proof = bytes([valid_proof[0] ^ 1]) + valid_proof[1:]
        _send_frame(conn, AUTH_CHALLENGE_PREFIX + server_nonce + invalid_proof)

    host, port, thread = _start_server(handler)
    transport = TcpTransport(host, port, auth_token="secret")

    with pytest.raises(ConnectionError, match="server authentication failed"):
        transport.connect(timeout_s=1.0)

    assert received == [AUTH_INIT_PREFIX + client_nonce]
    assert not transport.is_connected()
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_tcp_auth_frames_use_fixed_nonce_and_proof_sizes() -> None:
    assert AUTH_NONCE_BYTES == 32
    assert AUTH_PROOF_BYTES == 32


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
