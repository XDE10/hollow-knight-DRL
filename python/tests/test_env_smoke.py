"""Env protocol and validation tests without a live game."""

from __future__ import annotations

import hmac
import socket
import struct
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np
import pytest
from hkrl import protocol
from hkrl.schema.HKRL import EntityState as FbEntityState
from hkrl.schema.HKRL import GlobalState as FbGlobalState
from hkrl.schema.HKRL import Observation as FbObservation
from hkrl.schema.HKRL import PlayerState as FbPlayerState
from hkrl.schema.HKRL import RewardEvent as FbRewardEvent
from hkrl.schema.HKRL import StepRequest as FbStepRequest
from hkrl.schema.HKRL import StepResponse as FbStepResponse
from hkrl.transport.tcp import (
    AUTH_CHALLENGE_PREFIX,
    AUTH_INIT_PREFIX,
    AUTH_NONCE_BYTES,
    AUTH_RESPONSE_PREFIX,
    CLIENT_PROOF_LABEL,
    SERVER_PROOF_LABEL,
)
from hkrl.utils.config import load_task_config

SISTERS_TASK = Path(__file__).resolve().parents[2] / "configs/sisters_task.yaml"


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_env_rejects_invalid_step_timeout(timeout: float) -> None:
    from hkrl.env import HKRLEnv

    with pytest.raises(ValueError, match="step_timeout_s"):
        HKRLEnv(
            transport=DummyTransport(),
            task=load_task_config(SISTERS_TASK),
            step_timeout_s=timeout,
        )


class DummyTransport:
    def __init__(self) -> None:
        self.closed = False

    def connect(self, timeout_s: float = 10.0) -> None:
        pass

    def send(self, frame: bytes) -> None:
        pass

    def recv(self, timeout_s: float | None = None) -> bytes:
        raise TimeoutError

    def is_connected(self) -> bool:
        return not self.closed

    def reconnect(self, timeout_s: float = 10.0) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class ScriptedTransport:
    def __init__(self, handlers: list[Callable[[Any], bytes]]) -> None:
        self.handlers = handlers
        self.requests: list[Any] = []
        self.frames: list[bytes] = []
        self.connected = False
        self.closed = False

    def connect(self, timeout_s: float = 10.0) -> None:
        del timeout_s
        self.connected = True
        self.closed = False

    def send(self, frame: bytes) -> None:
        assert FbStepRequest.StepRequest.StepRequestBufferHasIdentifier(frame, 0)
        self.frames.append(frame)
        self.requests.append(FbStepRequest.StepRequest.GetRootAs(frame, 0))

    def recv(self, timeout_s: float | None = None) -> bytes:
        del timeout_s
        if not self.handlers:
            raise AssertionError("unexpected recv without scripted response")
        return self.handlers.pop(0)(self.requests[-1])

    def is_connected(self) -> bool:
        return self.connected and not self.closed

    def reconnect(self, timeout_s: float = 10.0) -> None:
        self.close()
        self.connect(timeout_s=timeout_s)

    def close(self) -> None:
        self.closed = True
        self.connected = False


class TcpModStub:
    def __init__(
        self,
        *,
        auth_token: str | None = None,
        response_lifecycles: list[protocol.LifecycleState] | None = None,
    ) -> None:
        self.auth_token = auth_token
        self.response_lifecycles = response_lifecycles or [protocol.LifecycleState.RUNNING]
        self.auth_payloads: list[bytes] = []
        self.requests: list[Any] = []
        self.error: BaseException | None = None
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._thread: threading.Thread | None = None

    def start(self) -> tuple[str, int]:
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(1)
        host, port = self._server.getsockname()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return str(host), int(port)

    def join(self, *, timeout_s: float) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        self._server.close()
        if self._thread is not None and self._thread.is_alive():
            raise AssertionError("TCP mod stub did not stop")

    def _run(self) -> None:
        try:
            self._server.settimeout(2.0)
            conn, _ = self._server.accept()
            with conn:
                conn.settimeout(2.0)
                self._serve(conn)
        except BaseException as exc:
            self.error = exc
        finally:
            self._server.close()

    def _serve(self, conn: socket.socket) -> None:
        expected_requests = len(self.response_lifecycles)
        authenticated = self.auth_token is None
        client_nonce: bytes | None = None
        server_nonce = b"S" * AUTH_NONCE_BYTES
        while len(self.requests) < expected_requests:
            payload = _recv_tcp_frame(conn)
            if not authenticated and client_nonce is None:
                assert self.auth_token is not None
                if not payload.startswith(AUTH_INIT_PREFIX):
                    raise AssertionError("request arrived before auth initialization")
                self.auth_payloads.append(payload)
                client_nonce = payload.removeprefix(AUTH_INIT_PREFIX)
                if len(client_nonce) != AUTH_NONCE_BYTES:
                    raise AssertionError("invalid auth nonce")
                server_proof = _auth_proof(
                    self.auth_token,
                    SERVER_PROOF_LABEL,
                    client_nonce,
                    server_nonce,
                )
                _send_tcp_frame(
                    conn,
                    AUTH_CHALLENGE_PREFIX + server_nonce + server_proof,
                )
                continue
            if not authenticated:
                assert self.auth_token is not None
                assert client_nonce is not None
                self.auth_payloads.append(payload)
                expected_proof = _auth_proof(
                    self.auth_token,
                    CLIENT_PROOF_LABEL,
                    client_nonce,
                    server_nonce,
                )
                supplied_proof = payload.removeprefix(AUTH_RESPONSE_PREFIX)
                if (
                    not payload.startswith(AUTH_RESPONSE_PREFIX)
                    or not hmac.compare_digest(supplied_proof, expected_proof)
                ):
                    raise AssertionError("invalid auth proof")
                authenticated = True
                continue

            assert FbStepRequest.StepRequest.StepRequestBufferHasIdentifier(payload, 0)
            request = FbStepRequest.StepRequest.GetRootAs(payload, 0)
            self.requests.append(request)
            lifecycle = self.response_lifecycles[len(self.requests) - 1]
            response = _build_response(
                request,
                lifecycle=lifecycle,
                reward_kind=(
                    protocol.RewardEventKind.DAMAGE_DEALT
                    if len(self.requests) == expected_requests
                    else None
                ),
                reward_amount=2.0,
                server_tick=100 + len(self.requests),
            )
            conn.sendall(struct.pack("<I", len(response)) + response)


def test_env_module_imports() -> None:
    from hkrl.env import HKRLEnv

    assert HKRLEnv is not None


def test_env_constructs_spaces_from_task_config() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 11})
    transport = DummyTransport()

    env = HKRLEnv(transport=transport, task=task)

    assert env.observation_space["entities"].shape[0] == task.observation.max_entities
    assert "macro" in env.action_space.spaces
    assert env.action_space["macro"].n == task.action.n_macro_actions + 1

    env.close()
    assert transport.closed


def test_registry_has_builtin_components() -> None:
    # Importing the packages registers their components by name.
    import hkrl.models.mlp
    import hkrl.models.recurrent_policy
    import hkrl.training.ppo
    import hkrl.transport.tcp  # noqa: F401
    from hkrl.utils import registry

    assert "mlp" in registry.available("model")
    assert "entity_attention_gru" in registry.available("model")
    assert "tcp" in registry.available("transport")
    assert "ppo" in registry.available("algo")


def test_env_reset_polls_until_running_and_returns_space_observation() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 11})
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.COUNTDOWN),
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    obs, info = env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    assert [protocol.Command(req.Command()) for req in transport.requests] == [
        protocol.Command.RESET,
        protocol.Command.STEP,
    ]
    assert all(req.ActionRepeat() == 1 for req in transport.requests)
    assert all(req.TaskId() == 11 for req in transport.requests)
    assert all(req.TaskScene() == task.scene.encode() for req in transport.requests)
    assert env.observation_space.contains(obs)
    assert obs["entities"].shape == env.observation_space["entities"].shape
    assert int(np.sum(obs["entity_mask"])) == 1
    assert info["lifecycle_state"] is protocol.LifecycleState.RUNNING
    assert info["episode_id"] == 123
    assert info["task_id"] == 11
    assert info["task_name"] == "sisters_of_battle"
    assert info["action_combination_catalog_version"] == 1
    assert info["action_combination_bits"] > 0
    assert info["action_combination_count"] > 0
    assert len(env.action_combination_catalog) == 18
    assert env.action_combination_catalog[4].name == "jump_up_slash"


def test_env_step_sends_action_repeat_and_composes_reward() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 12})
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                reward_kind=protocol.RewardEventKind.DAMAGE_DEALT,
                reward_amount=3.0,
                server_tick=102,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    obs, reward, terminated, truncated, info = env.step(
        {
            "movement_x": 2,
            "aim_y": 1,
            "buttons": {"attack": True},
            "duration": 0,
            "macro": 0,
        }
    )

    step_request = transport.requests[-1]
    assert protocol.Command(step_request.Command()) is protocol.Command.STEP
    assert step_request.ActionRepeat() == task.action.action_repeat
    assert step_request.TaskId() == 12
    assert step_request.TaskScene() == task.scene.encode()
    assert step_request.EnableMacroActions() is task.action.enable_macro_actions
    assert step_request.NMacroActions() == task.action.n_macro_actions
    assert step_request.Action().Buttons() == 1 << 3
    assert env.observation_space.contains(obs)
    assert reward == pytest.approx(
        3.0 * task.reward.boss_damage + task.reward.time_penalty * task.action.action_repeat
    )
    assert terminated is False
    assert truncated is False
    assert info["action_repeat"] == task.action.action_repeat
    assert info["elapsed_ticks"] == task.action.action_repeat
    assert info["reward_events"][0].kind is protocol.RewardEventKind.DAMAGE_DEALT


def test_env_step_extends_request_until_duration_finishes() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                # A missing/non-advancing diagnostic tick must fall back to the
                # per-decision request, not the shorter task minimum.
                server_tick=100,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    _, _, _, _, info = env.step(
        {
            "movement_x": 1,
            "aim_y": 1,
            "buttons": {"jump_hold": True},
            "duration": 3,
            "macro": 0,
        }
    )

    assert transport.requests[-1].ActionRepeat() == 8
    assert info["action_repeat"] == 8
    assert info["elapsed_ticks"] == 8


def test_env_reset_and_step_over_real_tcp_transport_with_auth() -> None:
    from hkrl.env import HKRLEnv
    from hkrl.transport.tcp import TcpTransport

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 13})
    server = TcpModStub(
        auth_token="secret",
        response_lifecycles=[
            protocol.LifecycleState.COUNTDOWN,
            protocol.LifecycleState.RUNNING,
            protocol.LifecycleState.RUNNING,
        ],
    )
    host, port = server.start()
    env = HKRLEnv(transport=TcpTransport(host, port, auth_token="secret"), task=task)

    try:
        obs, info = env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.5})
        _, reward, terminated, truncated, step_info = env.step(
            {
                "movement_x": 2,
                "aim_y": 1,
                "buttons": {"attack": True},
                "duration": 0,
                "macro": 1,
            }
        )
    finally:
        env.close()
        server.join(timeout_s=1.0)

    assert len(server.auth_payloads) == 2
    assert server.auth_payloads[0].startswith(AUTH_INIT_PREFIX)
    assert server.auth_payloads[1].startswith(AUTH_RESPONSE_PREFIX)
    assert [protocol.Command(req.Command()) for req in server.requests] == [
        protocol.Command.RESET,
        protocol.Command.STEP,
        protocol.Command.STEP,
    ]
    assert [req.TickId() for req in server.requests] == [0, 1, 2]
    assert all(req.TaskId() == 13 for req in server.requests)
    assert all(req.TaskScene() == task.scene.encode() for req in server.requests)
    assert all(
        req.EnableMacroActions() is task.action.enable_macro_actions for req in server.requests
    )
    assert all(req.NMacroActions() == task.action.n_macro_actions for req in server.requests)
    assert server.requests[-1].ActionRepeat() == 4
    assert server.requests[-1].Action().Buttons() == 1 << 3
    assert server.requests[-1].Action().MacroId() == 0
    assert env.observation_space.contains(obs)
    assert info["lifecycle_state"] is protocol.LifecycleState.RUNNING
    assert step_info["lifecycle_state"] is protocol.LifecycleState.RUNNING
    assert reward == pytest.approx(2.0 * task.reward.boss_damage + task.reward.time_penalty)
    assert terminated is False
    assert truncated is False
    assert server.error is None


def test_env_step_uses_server_tick_delta_for_reward_dt() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 12})
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                reward_kind=protocol.RewardEventKind.DAMAGE_DEALT,
                reward_amount=3.0,
                server_tick=101,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    _, reward, _, _, info = env.step(env.action_space.sample())

    assert info["elapsed_game_seconds"] == pytest.approx(info["elapsed_ticks"] * 0.02)
    assert task.action.action_repeat == 2
    assert reward == pytest.approx(3.0 * task.reward.boss_damage + task.reward.time_penalty)


def test_control_replies_preserve_elapsed_transition_ticks() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req, lifecycle=protocol.LifecycleState.RUNNING, server_tick=100
            ),
            lambda req: _build_response(
                req, lifecycle=protocol.LifecycleState.RUNNING, server_tick=101
            ),
            lambda req: _build_response(
                req, lifecycle=protocol.LifecycleState.RUNNING, server_tick=102
            ),
            lambda req: _build_response(
                req, lifecycle=protocol.LifecycleState.RUNNING, server_tick=104
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset()
    env.pause()
    env.resume()
    _, _, _, _, info = env.step(env.action_space.sample())
    assert info["elapsed_ticks"] == 4


def test_env_truncates_at_task_time_limit_and_marks_reason() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"time_limit_seconds": 1})
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                time_in_episode=0.0,
            ),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                time_in_episode=1.01,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    _, _, terminated, truncated, info = env.step(env.action_space.sample())

    assert terminated is False
    assert truncated is True
    assert info["time_limit_reached"] is True
    with pytest.raises(EnvProtocolError, match="reset must complete"):
        env.step(env.action_space.sample())


def test_env_set_task_sends_wire_id_and_rebuilds_spaces() -> None:
    from hkrl.env import HKRLEnv

    initial_task = load_task_config(SISTERS_TASK)
    next_task = initial_task.model_copy(
        update={
            "task_id": "sisters_of_battle_ascended",
            "wire_id": 2011,
            "scene": "GG_Mantis_Lords_V_Ascended",
            "observation": initial_task.observation.model_copy(update={"max_entities": 32}),
        }
    )
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.COUNTDOWN),
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
        ]
    )
    env = HKRLEnv(transport=transport, task=initial_task)

    obs, info = env.set_task(
        next_task,
        options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1},
    )

    assert [protocol.Command(req.Command()) for req in transport.requests] == [
        protocol.Command.SET_TASK,
        protocol.Command.STEP,
    ]
    assert all(req.TaskId() == next_task.wire_id for req in transport.requests)
    assert all(req.TaskScene() == next_task.scene.encode() for req in transport.requests)
    assert env.task.task_id == "sisters_of_battle_ascended"
    assert env.observation_space["entities"].shape[0] == next_task.observation.max_entities
    assert env.observation_space.contains(obs)
    assert info["task_id"] == next_task.wire_id
    assert info["task_name"] == next_task.task_id
    assert info["lifecycle_state"] is protocol.LifecycleState.RUNNING


def test_env_reward_overrides_survive_task_switch_and_can_reset() -> None:
    from hkrl.env import HKRLEnv

    initial_task = load_task_config(SISTERS_TASK)
    next_task = initial_task.model_copy(
        update={
            "task_id": "sisters_of_battle_ascended",
            "wire_id": 2011,
            "reward": initial_task.reward.model_copy(
                update={"boss_damage": 1.5, "player_death": -120.0}
            ),
        }
    )
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.COUNTDOWN,
            ),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=initial_task)

    env.set_reward_overrides({"boss_damage": 7.0})
    env.set_task(
        next_task,
        options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1},
    )

    assert env.reward_fn.w.boss_damage == 7.0
    assert env.reward_fn.w.player_death == next_task.reward.player_death
    env.set_reward_overrides({})
    assert env.reward_fn.w.boss_damage == next_task.reward.boss_damage


def test_env_step_requires_completed_reset() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    env = HKRLEnv(transport=DummyTransport(), task=task)

    with pytest.raises(EnvProtocolError, match="reset must complete"):
        env.step(env.action_space.sample())


def test_env_control_commands_send_pause_resume_and_timescale() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK).model_copy(update={"wire_id": 5})
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                include_observation=False,
            ),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                include_observation=False,
            ),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                include_observation=False,
            ),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                include_observation=False,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    pause_info = env.pause(timeout_s=0.1)
    env.resume(timeout_s=0.1)
    ping_info = env.ping(timeout_s=0.1)
    env.set_timescale(2.5, timeout_s=0.1)

    assert [protocol.Command(req.Command()) for req in transport.requests] == [
        protocol.Command.PAUSE,
        protocol.Command.RESUME,
        protocol.Command.PING,
        protocol.Command.SET_TIMESCALE,
    ]
    assert all(req.ActionRepeat() == 1 for req in transport.requests)
    assert all(req.TaskId() == 5 for req in transport.requests)
    assert transport.requests[0].TimeScale() == 0.0
    assert transport.requests[1].TimeScale() == 0.0
    assert transport.requests[2].TimeScale() == 0.0
    assert transport.requests[3].TimeScale() == pytest.approx(2.5)
    assert pause_info["task_id"] == 5
    assert ping_info["server_tick"] == 102


def test_env_set_timescale_rejects_non_positive_scale() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK)
    env = HKRLEnv(transport=DummyTransport(), task=task)

    with pytest.raises(ValueError, match="scale"):
        env.set_timescale(0.0)


def test_env_reset_surfaces_status_code() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.WAIT_BOSS_READY,
                error_code=protocol.StatusCode.BOSS_NOT_FOUND,
                include_observation=False,
                info="boss health manager was unavailable",
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(
        EnvProtocolError,
        match="BOSS_NOT_FOUND: boss health manager was unavailable",
    ):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


@pytest.mark.parametrize(
    ("failures", "retries", "succeeds", "expected_attempts"),
    [
        ([protocol.StatusCode.SCENE_LOAD_FAILED], 1, True, 2),
        ([protocol.StatusCode.SCENE_LOAD_FAILED] * 2, 1, False, 2),
        ([protocol.StatusCode.SCENE_LOAD_FAILED], 0, False, 1),
        ([protocol.StatusCode.BOSS_NOT_FOUND], 1, False, 1),
    ],
)
def test_reset_retries_only_rejected_scene_loads_before_episode_start(
    failures: list[protocol.StatusCode], retries: int, succeeds: bool, expected_attempts: int
) -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv
    from hkrl.training.local_session import ResetTimeout

    statuses = iter(failures)

    def rejected(req: Any) -> bytes:
        return _build_response(
            req,
            lifecycle=protocol.LifecycleState.WAIT_BOSS_READY,
            error_code=next(statuses),
            include_observation=False,
        )

    transport = ScriptedTransport(
        [rejected] * len(failures)
        + [lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING)]
    )
    task = load_task_config(SISTERS_TASK)
    env = ResetTimeout(HKRLEnv(transport=transport, task=task), 1, retries)
    if succeeds:
        _, info = env.reset(seed=171, options={"recv_timeout_s": 0.1})
        assert info["lifecycle_state"] == protocol.LifecycleState.RUNNING
    else:
        with pytest.raises(EnvProtocolError):
            env.reset(seed=171)
    assert env.retried_seeds == [171] * (expected_attempts - 1)
    assert [req.Command() for req in transport.requests] == [
        protocol.Command.RESET
    ] * expected_attempts


def test_env_rejects_mismatched_response_env_id() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                response_env_id=req.EnvId() + 1,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="env_id mismatch"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_mismatched_response_tick_id() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                response_tick_id=req.TickId() + 1,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="tick_id mismatch"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_surfaces_unbound_error_response_before_tick_mismatch() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                error_code=protocol.StatusCode.INTERNAL_ERROR,
                include_observation=False,
                response_env_id=0,
                response_tick_id=0,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    with pytest.raises(EnvProtocolError, match="step failed with INTERNAL_ERROR"):
        env.step(env.action_space.sample())


def test_env_rejects_non_running_step_lifecycle() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.WAIT_BOSS_READY,
            ),
        ]
    )
    env = HKRLEnv(transport=transport, task=task)
    env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})

    with pytest.raises(EnvProtocolError, match="WAIT_BOSS_READY"):
        env.step(env.action_space.sample())


def test_env_rejects_mismatched_entity_mask() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                include_entity_mask=False,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="entity_mask length"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_mismatched_action_mask() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                action_mask_len=1,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="action_mask length"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_empty_action_mask_groups() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    action_mask = [True] * 31
    action_mask[:3] = [False, False, False]
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                action_mask_values=action_mask,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="no valid movement_x"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_non_finite_observation_values() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                entity_pos_x=float("nan"),
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="non-finite"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_entity_hp_above_max_hp() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                entity_hp=31,
                entity_max_hp=30,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="hp exceeds max_hp"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_env_rejects_boss_task_without_boss_entity() -> None:
    from hkrl.env import EnvProtocolError, HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                entity_type=protocol.EntityType.PROJECTILE,
            )
        ]
    )
    env = HKRLEnv(transport=transport, task=task)

    with pytest.raises(EnvProtocolError, match="no boss entity"):
        env.reset(options={"reset_timeout_s": 1.0, "recv_timeout_s": 0.1})


def test_boss_can_leave_between_phases_after_a_valid_reset() -> None:
    from hkrl.env import HKRLEnv

    task = load_task_config(SISTERS_TASK)
    transport = ScriptedTransport(
        [
            lambda req: _build_response(req, lifecycle=protocol.LifecycleState.RUNNING),
            lambda req: _build_response(
                req,
                lifecycle=protocol.LifecycleState.RUNNING,
                entity_type=protocol.EntityType.PROJECTILE,
            ),
        ]
    )
    env = HKRLEnv(transport, task)
    env.reset()
    obs, _, terminated, truncated, _ = env.step(
        {"movement_x": 1, "aim_y": 1, "buttons": {}, "duration": 0, "macro": 0}
    )
    assert not terminated and not truncated
    assert obs["entities"][0, 1] == protocol.EntityType.PROJECTILE


def _build_response(
    request: Any,
    *,
    lifecycle: protocol.LifecycleState,
    error_code: protocol.StatusCode = protocol.StatusCode.OK,
    include_observation: bool = True,
    include_entity_mask: bool = True,
    reward_kind: protocol.RewardEventKind | None = None,
    reward_amount: float = 0.0,
    entity_type: protocol.EntityType = protocol.EntityType.BOSS,
    entity_hp: int = 20,
    entity_max_hp: int = 30,
    entity_pos_x: float = 0.0,
    time_in_episode: float = 0.0,
    server_tick: int | None = None,
    action_mask_len: int = 31,
    action_mask_values: list[bool] | None = None,
    response_env_id: int | None = None,
    response_tick_id: int | None = None,
    info: str | None = None,
) -> bytes:
    builder = flatbuffers.Builder(512)
    action_mask = _build_bool_vector(
        builder,
        FbStepResponse.StepResponseStartActionMaskVector,
        [True] * action_mask_len if action_mask_values is None else action_mask_values,
    )
    observation = _build_observation(
        builder,
        include_entity_mask=include_entity_mask,
        entity_type=entity_type,
        entity_hp=entity_hp,
        entity_max_hp=entity_max_hp,
        entity_pos_x=entity_pos_x,
        time_in_episode=time_in_episode,
    )
    reward_events = 0
    info_offset = builder.CreateString(info) if info is not None else 0
    if reward_kind is not None:
        reward_event = _build_reward_event(builder, reward_kind, reward_amount)
        reward_events = _build_offset_vector(
            builder, FbStepResponse.StepResponseStartRewardEventsVector, [reward_event]
        )

    FbStepResponse.StepResponseStart(builder)
    FbStepResponse.StepResponseAddSchemaVersion(builder, protocol.SCHEMA_VERSION)
    FbStepResponse.StepResponseAddEnvId(
        builder, request.EnvId() if response_env_id is None else response_env_id
    )
    FbStepResponse.StepResponseAddTickId(
        builder, request.TickId() if response_tick_id is None else response_tick_id
    )
    FbStepResponse.StepResponseAddServerTick(
        builder, request.TickId() + 100 if server_tick is None else server_tick
    )
    if include_observation:
        FbStepResponse.StepResponseAddObservation(builder, observation)
    if reward_events:
        FbStepResponse.StepResponseAddRewardEvents(builder, reward_events)
    FbStepResponse.StepResponseAddActionMask(builder, action_mask)
    FbStepResponse.StepResponseAddLifecycleState(builder, lifecycle)
    FbStepResponse.StepResponseAddErrorCode(builder, error_code)
    if info_offset:
        FbStepResponse.StepResponseAddInfo(builder, info_offset)
    root = FbStepResponse.StepResponseEnd(builder)
    builder.Finish(root, file_identifier=protocol.FILE_IDENTIFIER)
    return bytes(builder.Output())


def _build_observation(
    builder: flatbuffers.Builder,
    *,
    include_entity_mask: bool,
    entity_type: protocol.EntityType,
    entity_hp: int,
    entity_max_hp: int,
    entity_pos_x: float,
    time_in_episode: float,
) -> int:
    global_state = _build_global_state(builder, time_in_episode=time_in_episode)
    player_state = _build_player_state(builder)
    entity_state = _build_entity_state(
        builder,
        entity_type=entity_type,
        entity_hp=entity_hp,
        entity_max_hp=entity_max_hp,
        entity_pos_x=entity_pos_x,
    )
    entities = _build_offset_vector(
        builder, FbObservation.ObservationStartEntitiesVector, [entity_state]
    )
    entity_mask = _build_bool_vector(
        builder, FbObservation.ObservationStartEntityMaskVector, [True]
    )

    FbObservation.ObservationStart(builder)
    FbObservation.ObservationAddGlobal(builder, global_state)
    FbObservation.ObservationAddPlayer(builder, player_state)
    FbObservation.ObservationAddEntities(builder, entities)
    if include_entity_mask:
        FbObservation.ObservationAddEntityMask(builder, entity_mask)
    return FbObservation.ObservationEnd(builder)


def _build_global_state(
    builder: flatbuffers.Builder,
    *,
    time_in_episode: float,
) -> int:
    FbGlobalState.GlobalStateStart(builder)
    FbGlobalState.GlobalStateAddEpisodeId(builder, 123)
    FbGlobalState.GlobalStateAddTimeInEpisode(builder, time_in_episode)
    FbGlobalState.GlobalStateAddFixedDeltaTime(builder, 0.02)
    return FbGlobalState.GlobalStateEnd(builder)


def _build_player_state(builder: flatbuffers.Builder) -> int:
    FbPlayerState.PlayerStateStart(builder)
    FbPlayerState.PlayerStateAddHp(builder, 8)
    FbPlayerState.PlayerStateAddMaxHp(builder, 9)
    FbPlayerState.PlayerStateAddSoul(builder, 33)
    FbPlayerState.PlayerStateAddMaxSoul(builder, 99)
    FbPlayerState.PlayerStateAddOnGround(builder, True)
    FbPlayerState.PlayerStateAddCanAttack(builder, True)
    return FbPlayerState.PlayerStateEnd(builder)


def _build_entity_state(
    builder: flatbuffers.Builder,
    *,
    entity_type: protocol.EntityType,
    entity_hp: int,
    entity_max_hp: int,
    entity_pos_x: float,
) -> int:
    FbEntityState.EntityStateStart(builder)
    FbEntityState.EntityStateAddEntityId(builder, 1)
    FbEntityState.EntityStateAddEntityType(builder, entity_type)
    FbEntityState.EntityStateAddPosX(builder, entity_pos_x)
    FbEntityState.EntityStateAddHp(builder, entity_hp)
    FbEntityState.EntityStateAddMaxHp(builder, entity_max_hp)
    return FbEntityState.EntityStateEnd(builder)


def _build_reward_event(
    builder: flatbuffers.Builder,
    kind: protocol.RewardEventKind,
    amount: float,
) -> int:
    FbRewardEvent.RewardEventStart(builder)
    FbRewardEvent.RewardEventAddKind(builder, kind)
    FbRewardEvent.RewardEventAddEntityId(builder, 1)
    FbRewardEvent.RewardEventAddAmount(builder, amount)
    return FbRewardEvent.RewardEventEnd(builder)


def _build_offset_vector(
    builder: flatbuffers.Builder,
    start_vector: Callable[[flatbuffers.Builder, int], int],
    offsets: list[int],
) -> int:
    start_vector(builder, len(offsets))
    for offset in reversed(offsets):
        builder.PrependUOffsetTRelative(offset)
    return builder.EndVector()


def _build_bool_vector(
    builder: flatbuffers.Builder,
    start_vector: Callable[[flatbuffers.Builder, int], int],
    values: list[bool],
) -> int:
    start_vector(builder, len(values))
    for value in reversed(values):
        builder.PrependBool(value)
    return builder.EndVector()


def _recv_tcp_frame(conn: socket.socket) -> bytes:
    header = _recv_exact(conn, 4)
    (length,) = struct.unpack("<I", header)
    return _recv_exact(conn, length)


def _send_tcp_frame(conn: socket.socket, payload: bytes) -> None:
    conn.sendall(struct.pack("<I", len(payload)) + payload)


def _auth_proof(token: str, label: bytes, client_nonce: bytes, server_nonce: bytes) -> bytes:
    return hmac.digest(
        token.encode("utf-8"),
        label + client_nonce + server_nonce,
        "sha256",
    )


def _recv_exact(conn: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = conn.recv(remaining)
        if chunk == b"":
            raise ConnectionError("TCP peer closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _repo_root() -> Path:
    return Path(__file__).parents[2]
