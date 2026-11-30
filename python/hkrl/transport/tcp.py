"""TCP transport (MVP, cross-machine-capable).

Length-prefixed FlatBuffers frames over a TCP socket (docs/protocol.md §1).
Bind/connect localhost or LAN only (security: PRD §9.10). Registered as
``"tcp"`` in the transport registry.
"""

from __future__ import annotations

import hmac
import secrets
import socket
import struct
from contextlib import suppress

from hkrl.transport.base import Transport
from hkrl.utils.registry import register_transport

MAX_FRAME_BYTES = 1 * 1024 * 1024
AUTH_NONCE_BYTES = 32
AUTH_PROOF_BYTES = 32
AUTH_INIT_PREFIX = b"HKRL_AUTH_INIT\0"
AUTH_CHALLENGE_PREFIX = b"HKRL_AUTH_CHALLENGE\0"
AUTH_RESPONSE_PREFIX = b"HKRL_AUTH_RESPONSE\0"
SERVER_PROOF_LABEL = b"HKRL_SERVER_PROOF\0"
CLIENT_PROOF_LABEL = b"HKRL_CLIENT_PROOF\0"


@register_transport("tcp")
class TcpTransport(Transport):
    """Blocking TCP client to HKRLEnvMod's TcpServer.

    Frame = ``uint32 LE length`` + payload. Implements heartbeat/timeout/reconnect
    per docs/protocol.md §5.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5555,
        auth_token: str | None = None,
    ) -> None:
        if auth_token == "":
            raise ValueError("auth_token must not be empty")

        self.host = host
        self.port = port
        self.auth_token = auth_token
        self._sock: socket.socket | None = None

    def connect(self, timeout_s: float = 10.0) -> None:
        self.close()
        self._sock = socket.create_connection((self.host, self.port), timeout=timeout_s)
        if self.auth_token is not None:
            try:
                self._authenticate(self._sock, timeout_s)
            except (OSError, ValueError, ConnectionError) as exc:
                self.close()
                raise ConnectionError("TCP server authentication failed") from exc

    def send(self, frame: bytes) -> None:
        sock = self._require_socket()
        try:
            self._send_frame(sock, frame)
        except OSError as exc:
            self.close()
            raise ConnectionError("failed to send TCP frame") from exc

    def recv(self, timeout_s: float | None = None) -> bytes:
        sock = self._require_socket()
        previous_timeout = sock.gettimeout()
        sock.settimeout(timeout_s)
        try:
            header = self._recv_exact(4)
            (length,) = struct.unpack("<I", header)
            if length > MAX_FRAME_BYTES:
                self.close()
                raise ValueError("TCP frame too large")
            return self._recv_exact(length)
        finally:
            if self._sock is sock:
                sock.settimeout(previous_timeout)

    def is_connected(self) -> bool:
        return self._sock is not None

    def reconnect(self, timeout_s: float = 10.0) -> None:
        self.close()
        self.connect(timeout_s=timeout_s)

    def close(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is None:
            return

        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        sock.close()

    def _require_socket(self) -> socket.socket:
        if self._sock is None:
            raise ConnectionError("TCP transport is not connected")
        return self._sock

    @staticmethod
    def _send_frame(sock: socket.socket, frame: bytes) -> None:
        if len(frame) > MAX_FRAME_BYTES:
            raise ValueError("TCP frame too large")
        sock.sendall(struct.pack("<I", len(frame)) + frame)

    def _authenticate(self, sock: socket.socket, timeout_s: float) -> None:
        assert self.auth_token is not None
        client_nonce = secrets.token_bytes(AUTH_NONCE_BYTES)
        self._send_frame(sock, AUTH_INIT_PREFIX + client_nonce)

        challenge = self.recv(timeout_s=timeout_s)
        expected_length = len(AUTH_CHALLENGE_PREFIX) + AUTH_NONCE_BYTES + AUTH_PROOF_BYTES
        if len(challenge) != expected_length or not challenge.startswith(AUTH_CHALLENGE_PREFIX):
            raise ConnectionError("TCP server returned an invalid authentication challenge")

        offset = len(AUTH_CHALLENGE_PREFIX)
        server_nonce = challenge[offset : offset + AUTH_NONCE_BYTES]
        server_proof = challenge[offset + AUTH_NONCE_BYTES :]
        expected_proof = self._auth_proof(
            self.auth_token,
            SERVER_PROOF_LABEL,
            client_nonce,
            server_nonce,
        )
        if not hmac.compare_digest(server_proof, expected_proof):
            raise ConnectionError("TCP server returned an invalid authentication proof")

        client_proof = self._auth_proof(
            self.auth_token,
            CLIENT_PROOF_LABEL,
            client_nonce,
            server_nonce,
        )
        self._send_frame(sock, AUTH_RESPONSE_PREFIX + client_proof)

    @staticmethod
    def _auth_proof(
        auth_token: str,
        label: bytes,
        client_nonce: bytes,
        server_nonce: bytes,
    ) -> bytes:
        message = label + client_nonce + server_nonce
        return hmac.digest(auth_token.encode("utf-8"), message, "sha256")

    def _recv_exact(self, size: int) -> bytes:
        sock = self._require_socket()
        chunks: list[bytes] = []
        remaining = size

        while remaining > 0:
            try:
                chunk = sock.recv(remaining)
            except TimeoutError as exc:
                raise TimeoutError("timed out receiving TCP frame") from exc
            except OSError as exc:
                self.close()
                raise ConnectionError("failed to receive TCP frame") from exc

            if chunk == b"":
                self.close()
                raise ConnectionError("TCP peer closed the connection")

            chunks.append(chunk)
            remaining -= len(chunk)

        return b"".join(chunks)
