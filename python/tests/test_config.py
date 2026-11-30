"""Config loader and repository configuration integrity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from hkrl.utils.config import (
    CoordinatorRuntimeConfig,
    ModelConfig,
    ObservationConfig,
    SecurityConfig,
    TrainConfig,
    TransportConfig,
    load_task_config,
    load_train_config,
    load_yaml,
    resolve_auth_token,
    validate_bind_address,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_yaml(path: Path, data: dict[str, object]) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_load_yaml_composes_defaults_with_deep_override(tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    child = tmp_path / "nested" / "child.yaml"
    child.parent.mkdir()

    _write_yaml(
        base,
        {
            "algorithm": "recurrent_ppo",
            "model": {"name": "entity_attention_gru", "rnn_hidden": 256},
            "transport": {"host": "127.0.0.1", "port": 5555},
        },
    )
    _write_yaml(
        child,
        {
            "defaults": ["../base.yaml"],
            "algorithm": "ppo",
            "model": {"name": "mlp"},
        },
    )

    assert load_yaml(child) == {
        "algorithm": "ppo",
        "model": {"name": "mlp", "rnn_hidden": 256},
        "transport": {"host": "127.0.0.1", "port": 5555},
    }


def test_load_yaml_rejects_default_cycles(tmp_path: Path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"

    _write_yaml(first, {"defaults": ["second.yaml"], "algorithm": "ppo"})
    _write_yaml(second, {"defaults": ["first.yaml"], "algorithm": "recurrent_ppo"})

    with pytest.raises(ValueError, match="cyclic config defaults"):
        load_yaml(first)


def test_sisters_repo_configs_load_cleanly() -> None:
    train_cfg = load_train_config(REPO_ROOT / "configs/sisters_train.yaml")
    task_cfg = load_task_config(REPO_ROOT / "configs/sisters_task.yaml")

    assert train_cfg.algorithm == "recurrent_ppo"
    assert train_cfg.transport.name == "tcp"
    assert train_cfg.transport.host == "127.0.0.1"
    assert train_cfg.transport.port == 5555

    assert task_cfg.task_id == "sisters_of_battle"
    assert task_cfg.wire_id == 2010
    assert task_cfg.scene == "GG_Mantis_Lords_V"
    assert task_cfg.action.enable_macro_actions is True
    assert task_cfg.action.n_macro_actions == 11


@pytest.mark.parametrize(
    ("model_type", "field", "maximum"),
    [
        (ObservationConfig, "max_entities", 256),
        (ModelConfig, "entity_hidden", 1024),
        (ModelConfig, "attention_layers", 16),
        (ModelConfig, "attention_heads", 32),
        (ModelConfig, "rnn_hidden", 2048),
        (TransportConfig, "req_slots", 64),
        (TransportConfig, "resp_slots", 64),
        (CoordinatorRuntimeConfig, "num_workers", 64),
        (TrainConfig, "rollout_steps", 8192),
        (TrainConfig, "minibatch_size", 8192),
        (TrainConfig, "epochs", 32),
        (TrainConfig, "sequence_length", 2048),
        (TrainConfig, "burn_in", 2048),
    ],
)
def test_resource_dimensions_accept_maximum_and_reject_larger(
    model_type: type[BaseModel],
    field: str,
    maximum: int,
) -> None:
    model_type.model_validate({field: maximum})

    with pytest.raises(ValidationError):
        model_type.model_validate({field: maximum + 1})


def test_resource_aggregate_budgets_reject_unsafe_combinations() -> None:
    with pytest.raises(ValidationError, match="shared-memory slot budget exceeded"):
        TransportConfig(name="shm", req_slots=64, resp_slots=64)

    with pytest.raises(ValidationError, match="model parameter budget exceeded"):
        ModelConfig(entity_hidden=1024, attention_layers=16, rnn_hidden=2048)

    with pytest.raises(ValidationError, match="training work budget exceeded"):
        TrainConfig(rollout_steps=8192, epochs=32, coordinator={"num_workers": 32})

    with pytest.raises(ValidationError, match="recurrent minibatch budget exceeded"):
        TrainConfig(minibatch_size=8192, sequence_length=2048)

    with pytest.raises(ValidationError, match="rollout buffer memory budget exceeded"):
        TrainConfig(rollout_steps=8192, epochs=1, coordinator={"num_workers": 64})


def test_security_helpers_validate_loopback_and_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    assert validate_bind_address("127.0.0.1:5555", bind_scope="localhost") == "127.0.0.1:5555"
    with pytest.raises(ValueError):
        validate_bind_address("0.0.0.0:5555", bind_scope="localhost")

    cfg = TrainConfig(security=SecurityConfig(require_token=True))
    monkeypatch.setenv("HKRL_AUTH_TOKEN", "secret-token")
    assert resolve_auth_token(cfg) == "secret-token"

    with pytest.raises(ValueError, match="auth_token_env"):
        SecurityConfig(auth_token_env="HKRL_TEST_TOKEN")
