"""Checkpoint client request-boundary tests."""

from __future__ import annotations

from email.message import Message
from io import BytesIO
from unittest.mock import MagicMock
from urllib.error import HTTPError
from urllib.request import Request

import pytest
from hkrl.worker import checkpoint_client


@pytest.mark.parametrize(
    "target",
    [
        "https://registry.example/checkpoints/checkpoint.pt",
        "https://storage.example/checkpoint.pt",
        "http://registry.example/checkpoint.pt",
        "https://registry.example:8443/checkpoint.pt",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
    ],
)
def test_checkpoint_redirects_are_rejected_before_credentials_move(target: str) -> None:
    request = Request(
        "https://registry.example/checkpoints/index.jsonl",
        headers={"Authorization": "Bearer secret"},
    )
    response_headers = Message()
    response_headers["Location"] = target
    handler = checkpoint_client._NoCheckpointRedirectHandler()

    with pytest.raises(HTTPError, match="redirects are not allowed") as redirect_error:
        handler.http_error_302(request, MagicMock(), 302, "Found", response_headers)

    assert redirect_error.value.url == request.full_url


def test_checkpoint_direct_response_preserves_authenticated_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://registry.example/checkpoints/index.jsonl"
    body = BytesIO(b"checkpoint index")
    response = MagicMock()
    response.__enter__.return_value = response
    response.geturl.return_value = url
    response.headers = {}
    response.read.side_effect = body.read
    opener = MagicMock()
    opener.open.return_value = response
    installed_handlers: list[object] = []

    def build_fake_opener(*handlers: object) -> MagicMock:
        installed_handlers.extend(handlers)
        return opener

    monkeypatch.setattr(checkpoint_client, "build_opener", build_fake_opener)

    assert (
        checkpoint_client._http_get_bytes(
            url,
            auth_token="secret",
            timeout_s=3.0,
            max_bytes=1024,
            resource="checkpoint index",
        )
        == b"checkpoint index"
    )
    request = opener.open.call_args.args[0]
    assert request.full_url == url
    assert request.get_header("Authorization") == "Bearer secret"
    assert opener.open.call_args.kwargs == {"timeout": 3.0}
    assert any(
        isinstance(handler, checkpoint_client._NoCheckpointRedirectHandler)
        for handler in installed_handlers
    )


def test_checkpoint_response_origin_is_checked_before_body_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = MagicMock()
    response.__enter__.return_value = response
    response.geturl.return_value = "http://127.0.0.1/internal"
    opener = MagicMock()
    opener.open.return_value = response
    monkeypatch.setattr(checkpoint_client, "build_opener", lambda *handlers: opener)

    with pytest.raises(ValueError, match="escaped request origin"):
        checkpoint_client._http_get_bytes(
            "https://registry.example/checkpoints/checkpoint.pt",
            auth_token="secret",
            timeout_s=3.0,
            max_bytes=1024,
            resource="checkpoint",
        )

    response.read.assert_not_called()
