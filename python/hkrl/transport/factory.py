"""Config-driven transport construction."""

from __future__ import annotations

import os
from collections.abc import Mapping
from ipaddress import ip_address

from hkrl.transport import shared_memory as _shared_memory  # noqa: F401
from hkrl.transport import tcp as _tcp  # noqa: F401
from hkrl.transport.base import Transport
from hkrl.utils.config import TrainConfig, resolve_auth_token
from hkrl.utils.registry import get

INPROCESS_SHM_ENV = "HKRL_ENABLE_INPROCESS_SHM"


def make_transport(
    config: TrainConfig,
    *,
    host: str | None = None,
    port: int | None = None,
    environ: Mapping[str, str] | None = None,
) -> Transport:
    """Build the env transport selected by ``config.transport.name``."""
    transport_cls = get("transport", config.transport.name)

    if config.transport.name == "tcp":
        tcp_host = host or config.transport.host
        return transport_cls(
            host=tcp_host,
            port=config.transport.port if port is None else port,
            auth_token=_env_transport_auth_token(config, tcp_host, environ),
        )

    if config.transport.name == "shm":
        if not _inprocess_shm_enabled(environ):
            raise ValueError(
                "transport.name='shm' is currently an in-process Python prototype, "
                "not a live HKRLEnvMod shared-memory transport. Use transport.name='tcp' "
                f"for live game runs, or set {INPROCESS_SHM_ENV}=1 for explicit "
                "prototype/test use."
            )
        return transport_cls(
            name=config.transport.shm_name,
            req_slots=config.transport.req_slots,
            resp_slots=config.transport.resp_slots,
        )

    raise ValueError(f"unsupported transport {config.transport.name!r}")


def _env_transport_auth_token(
    config: TrainConfig,
    host: str,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve explicitly enabled HKRLEnvMod auth for a loopback peer.

    Enabled tokens are used only for a mutual challenge-response. The TCP
    client does not send the token itself.
    """
    if not config.security.require_token:
        return None

    if not _is_loopback_host(host):
        raise ValueError("TCP auth tokens may only be sent to a loopback host")

    return resolve_auth_token(config, environ)


def _is_loopback_host(host: str) -> bool:
    if host.casefold() == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _inprocess_shm_enabled(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(INPROCESS_SHM_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
