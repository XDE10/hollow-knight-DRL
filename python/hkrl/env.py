"""Gymnasium environment wrapping one HKRLEnvMod instance.

Implements PRD §2.1 / Phase 2 and docs/architecture.md. Composes a Transport, the
reward function, and the spaces. ``reset()`` drives the clean-lifecycle handshake
(docs/episode_lifecycle.md); ``step()`` sends an action and returns the decoded
observation, reward, termination flags, and info (including the action mask).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np

from hkrl import protocol
from hkrl.action_combinations import (
    ACTION_COMBINATIONS,
    COMBINATION_CATALOG_VERSION,
    ActionCombination,
    startable_combination_bits,
)
from hkrl.reward import DefaultReward
from hkrl.spaces import (
    ENTITY_FEATURE_DIMS,
    GLOBAL_FEATURE_DIM,
    GLOBAL_FEATURE_INDEX,
    N_AIM_Y,
    N_BUTTONS,
    N_DURATION,
    N_MOVEMENT_X,
    PLAYER_FEATURE_DIMS,
    action_execution_ticks,
    action_mask_layout,
    make_action_space,
    make_observation_space,
)
from hkrl.transport.base import Transport
from hkrl.utils.config import RewardWeights, TaskConfig


class EnvProtocolError(RuntimeError):
    """Raised when the mod returns an invalid lifecycle/protocol response."""

    def __init__(self, message: str, *, status_code: protocol.StatusCode | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class HKRLEnv(gym.Env):
    """Single-env Gymnasium interface to the game.

    The real-time action loop is local (invariant #1): this env talks to the mod
    over a Transport, never to a remote learner. ``info["action_mask"]`` carries
    the per-step mask for masked policies. ``info["lifecycle_state"]`` and
    ``info["error_code"]`` surface reset health.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        transport: Transport,
        task: TaskConfig,
        reward_fn: DefaultReward | None = None,
        *,
        step_timeout_s: float = 5.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(step_timeout_s) or step_timeout_s <= 0:
            raise ValueError("step_timeout_s must be positive and finite")
        self.transport = transport
        self._custom_reward_fn = reward_fn is not None
        self._reward_overrides: dict[str, float] = {}
        self.reward_fn = reward_fn or DefaultReward(task.reward)
        self._configure_task(task)
        self._tick_id = 0
        self._episode_id = 0
        self._running = False
        self._env_id = 0
        self._step_timeout_s = float(step_timeout_s)
        self._last_server_tick: int | None = None

    # -- Gym API --------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        """Issue RESET and poll until LifecycleState.RUNNING (or an error code).

        Returns ``(obs, info)``. On a reset failure (non-OK StatusCode) raises /
        surfaces the code rather than returning a contaminated observation
        (docs/episode_lifecycle.md §4). Increments reset metrics.
        """
        super().reset(seed=seed)
        options = options or {}
        timeout_s = float(options.get("reset_timeout_s", options.get("timeout_s", 30.0)))
        recv_timeout_s = float(options.get("recv_timeout_s", self._step_timeout_s))

        if not self.transport.is_connected():
            self.transport.connect(timeout_s=timeout_s)

        self._running = False
        response = self._exchange(
            protocol.Command.RESET,
            action=None,
            action_repeat=1,
            timeout_s=recv_timeout_s,
        )
        self._raise_for_error(response, context="reset")

        if response.lifecycle_state != protocol.LifecycleState.RUNNING:
            response = self._await_running_response(
                timeout_s=timeout_s,
                recv_timeout_s=recv_timeout_s,
            )
            self._raise_for_error(response, context="reset")

        if response.lifecycle_state != protocol.LifecycleState.RUNNING:
            raise EnvProtocolError(f"reset did not reach RUNNING: {response.lifecycle_state.name}")
        if response.observation is None:
            raise EnvProtocolError("reset reached RUNNING without an observation")

        self._validate_action_mask(response.action_mask)
        self._validate_observation(response.observation, at_reset=True)
        self._running = True
        obs = self._to_gym_observation(response.observation)
        self._episode_id = self._episode_id_from(obs)
        self._last_server_tick = response.server_tick
        return obs, self._info_from_response(response, observation=obs)

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Send a STEP (with action_repeat), decode the response, compute reward.

        Returns ``(obs, reward, terminated, truncated, info)`` per Gymnasium.
        ``info`` includes ``action_mask``, ``reward_events``, ``lifecycle_state``,
        ``episode_id``, ``sps`` hints.
        """
        if not self._running:
            raise EnvProtocolError("reset must complete before step()")

        action_repeat = action_execution_ticks(
            action,
            minimum_ticks=self.task.action.action_repeat,
            enable_macro=self.task.action.enable_macro_actions,
            n_macros=self.task.action.n_macro_actions,
        )
        response = self._exchange(
            protocol.Command.STEP,
            action=action,
            action_repeat=action_repeat,
            timeout_s=self._step_timeout_s,
        )
        self._raise_for_error(response, context="step")
        self._validate_step_lifecycle(response.lifecycle_state)

        if response.observation is None:
            raise EnvProtocolError("step response did not include an observation")

        self._validate_action_mask(response.action_mask)
        self._validate_observation(response.observation)
        obs = self._to_gym_observation(response.observation)
        self._episode_id = self._episode_id_from(obs)
        elapsed_ticks = self._server_tick_delta(
            response,
            fallback_ticks=action_repeat,
        )
        reward = self.reward_fn(response.reward_events, dt=float(elapsed_ticks))
        self._last_server_tick = response.server_tick
        terminated = bool(response.terminated or self._is_terminal(response.lifecycle_state))
        time_limit_reached = not terminated and float(obs["global"][4]) >= float(
            self.task.time_limit_seconds
        )
        truncated = bool(response.truncated or time_limit_reached)
        self._running = not (terminated or truncated)
        info = self._info_from_response(response, observation=obs)
        info["action_repeat"] = action_repeat
        info["elapsed_ticks"] = elapsed_ticks
        fixed_delta = float(obs["global"][GLOBAL_FEATURE_INDEX["fixed_delta_time"]])
        if fixed_delta > 0:
            info["elapsed_game_seconds"] = elapsed_ticks * fixed_delta
        info["time_limit_reached"] = time_limit_reached
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Close the transport. Idempotent."""
        self.transport.close()

    @property
    def action_combination_catalog(self) -> tuple[ActionCombination, ...]:
        """Return the immutable semantic catalog paired with info's availability bits.

        The catalog is process-local metadata, not another action component or a
        per-step wire payload.  Entry ``combo_id`` maps directly to
        ``info["action_combination_bits"] & (1 << combo_id)``.
        """

        return ACTION_COMBINATIONS

    def set_task(
        self,
        task: TaskConfig,
        *,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Switch to a new task, trigger mod reset, and wait until RUNNING."""
        self._configure_task(task)
        options = options or {}
        timeout_s = float(options.get("reset_timeout_s", options.get("timeout_s", 30.0)))
        recv_timeout_s = float(options.get("recv_timeout_s", self._step_timeout_s))

        if not self.transport.is_connected():
            self.transport.connect(timeout_s=timeout_s)

        self._running = False
        response = self._exchange(
            protocol.Command.SET_TASK,
            action=None,
            action_repeat=1,
            timeout_s=recv_timeout_s,
        )
        self._raise_for_error(response, context="set_task")

        if response.lifecycle_state != protocol.LifecycleState.RUNNING:
            response = self._await_running_response(
                timeout_s=timeout_s,
                recv_timeout_s=recv_timeout_s,
            )
            self._raise_for_error(response, context="set_task")

        if response.lifecycle_state != protocol.LifecycleState.RUNNING:
            raise EnvProtocolError(
                f"set_task did not reach RUNNING: {response.lifecycle_state.name}"
            )
        if response.observation is None:
            raise EnvProtocolError("set_task reached RUNNING without an observation")

        self._validate_action_mask(response.action_mask)
        self._validate_observation(response.observation, at_reset=True)
        self._running = True
        obs = self._to_gym_observation(response.observation)
        self._episode_id = self._episode_id_from(obs)
        self._last_server_tick = response.server_tick
        return obs, self._info_from_response(response, observation=obs)

    def pause(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Pause the game simulation via the mod's SimControl."""
        return self._control(protocol.Command.PAUSE, timeout_s=timeout_s)

    def resume(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Resume the game simulation via the mod's SimControl."""
        return self._control(protocol.Command.RESUME, timeout_s=timeout_s)

    def ping(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Send a liveness probe and return the decoded response info."""
        return self._control(protocol.Command.PING, timeout_s=timeout_s)

    def set_timescale(self, scale: float, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Set the game-time multiplier while preserving the fixed physics step."""
        if scale <= 0.0:
            raise ValueError("scale must be positive")
        return self._control(
            protocol.Command.SET_TIMESCALE,
            timeout_s=timeout_s,
            time_scale=float(scale),
        )

    def set_reward_overrides(self, overrides: Mapping[str, float]) -> None:
        """Replace reward overrides at a worker-controlled safe boundary."""
        if self._custom_reward_fn:
            raise RuntimeError("live reward tuning is unavailable with a custom reward_fn")
        validated = RewardWeights.model_validate(
            {
                **self.task.reward.model_dump(),
                **dict(overrides),
            }
        )
        self._reward_overrides = {name: float(value) for name, value in overrides.items()}
        self.reward_fn = DefaultReward(validated)

    # -- helpers --------------------------------------------------------------
    def _configure_task(self, task: TaskConfig) -> None:
        self.task = task
        if not self._custom_reward_fn:
            weights = task.reward.model_copy(
                update=self._reward_overrides,
                deep=True,
            )
            self.reward_fn = DefaultReward(weights)
        self.observation_space = make_observation_space(
            max_entities=task.observation.max_entities,
            tier=task.observation.tier,
        )
        self.action_space = make_action_space(
            enable_macro=task.action.enable_macro_actions,
            n_macros=task.action.n_macro_actions,
        )

    def _await_running(self, timeout_s: float) -> protocol.StatusCode:
        """Poll the mod with no-op STEPs until RUNNING or error/timeout."""
        response = self._await_running_response(
            timeout_s=timeout_s,
            recv_timeout_s=self._step_timeout_s,
        )
        return response.error_code

    def _await_running_response(
        self,
        *,
        timeout_s: float,
        recv_timeout_s: float,
    ) -> protocol.DecodedStepResponse:
        deadline = time.monotonic() + timeout_s

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"reset did not reach RUNNING within {timeout_s:.1f}s")

            response = self._exchange(
                protocol.Command.STEP,
                action=None,
                action_repeat=1,
                timeout_s=min(recv_timeout_s, remaining),
            )
            if response.error_code != protocol.StatusCode.OK:
                return response
            if response.lifecycle_state == protocol.LifecycleState.RUNNING:
                return response
            if self._is_terminal(response.lifecycle_state):
                return response

    @staticmethod
    def _is_terminal(lifecycle: protocol.LifecycleState) -> bool:
        return lifecycle in (
            protocol.LifecycleState.TERMINATING,
            protocol.LifecycleState.REPORT_DONE,
        )

    def _exchange(
        self,
        command: protocol.Command,
        *,
        action: Any,
        action_repeat: int,
        timeout_s: float,
        time_scale: float = 0.0,
    ) -> protocol.DecodedStepResponse:
        tick_id = self._next_tick_id()
        request = protocol.encode_step_request(
            command=command,
            action=action,
            env_id=self._env_id,
            tick_id=tick_id,
            action_repeat=action_repeat,
            task_id=self.task.wire_id,
            time_scale=time_scale,
            enable_macro_actions=self.task.action.enable_macro_actions,
            n_macro_actions=self.task.action.n_macro_actions,
            task_scene=self.task.scene,
        )
        self.transport.send(request)
        frame = self.transport.recv(timeout_s=timeout_s)
        try:
            response = protocol.decode_step_response(
                frame,
                expected_action_mask_length=len(
                    action_mask_layout(
                        enable_macro=self.task.action.enable_macro_actions,
                        n_macros=self.task.action.n_macro_actions,
                    )
                ),
                # The mod caps wire observations at the protocol maximum; smaller
                # task spaces are intentionally truncated by _to_gym_observation.
                max_entities=protocol.MAX_ENTITIES,
            )
        except ValueError as exc:
            raise EnvProtocolError(str(exc)) from exc
        if self._is_unbound_error_response(response):
            return response
        if response.env_id != self._env_id:
            raise EnvProtocolError(
                f"env_id mismatch: sent={self._env_id}, received={response.env_id}"
            )
        if response.tick_id != tick_id:
            raise EnvProtocolError(f"tick_id mismatch: sent={tick_id}, received={response.tick_id}")
        return response

    def _control(
        self,
        command: protocol.Command,
        *,
        timeout_s: float | None,
        time_scale: float = 0.0,
    ) -> dict[str, Any]:
        timeout = self._step_timeout_s if timeout_s is None else float(timeout_s)
        if not self.transport.is_connected():
            self.transport.connect(timeout_s=timeout)
        response = self._exchange(
            command,
            action=None,
            action_repeat=1,
            timeout_s=timeout,
            time_scale=time_scale,
        )
        self._raise_for_error(response, context=command.name.lower())
        # Control replies are not transitions. Keep the preceding STEP's tick
        # so its full elapsed interval is attributed to the next transition.
        return self._info_from_response(response)

    def _validate_observation(
        self, observation: protocol.DecodedObservation, *, at_reset: bool = False
    ) -> None:
        arrays = (
            np.asarray(observation.global_state, dtype=np.float32),
            np.asarray(observation.player_state, dtype=np.float32),
            np.asarray(observation.entities, dtype=np.float32),
        )
        for name, array in zip(("global", "player", "entities"), arrays, strict=True):
            if not np.isfinite(array).all():
                raise EnvProtocolError(f"observation {name} contains non-finite values")

        entities = arrays[2]
        if entities.size == 0:
            entities = entities.reshape((0, 0))
        elif entities.ndim != 2:
            raise EnvProtocolError(f"entities must be rank-2, got shape {entities.shape}")

        mask = np.asarray(observation.entity_mask, dtype=bool).reshape(-1)
        if len(mask) != entities.shape[0]:
            raise EnvProtocolError(
                f"entity_mask length {len(mask)} != entities length {entities.shape[0]}"
            )
        if entities.shape[1] > 13:
            hp = entities[:, 12]
            max_hp = entities[:, 13]
            invalid_hp = (max_hp > 0.0) & (hp > max_hp)
            if bool(invalid_hp.any()):
                raise EnvProtocolError("entity hp exceeds max_hp")

        # Bosses may leave the scene between phases and on the final victory tick.
        if self._task_requires_boss() and (at_reset or self.task.task_id != "sisters_of_battle"):
            if entities.shape[1] <= 1:
                raise EnvProtocolError("boss task observation contains no boss entity")
            valid_entities = entities[mask]
            has_boss = bool((valid_entities[:, 1] == float(protocol.EntityType.BOSS)).any())
            if not has_boss:
                raise EnvProtocolError("boss task observation contains no boss entity")

    def _validate_action_mask(self, action_mask: np.ndarray) -> None:
        mask = np.asarray(action_mask, dtype=bool).reshape(-1)
        expected = len(
            action_mask_layout(
                enable_macro=self.task.action.enable_macro_actions,
                n_macros=self.task.action.n_macro_actions,
            )
        )
        if mask.shape != (expected,):
            raise EnvProtocolError(f"action_mask length {mask.size} != expected {expected}")
        offset = 0
        self._validate_mask_group(mask, offset, N_MOVEMENT_X, "movement_x")
        offset += N_MOVEMENT_X
        self._validate_mask_group(mask, offset, N_AIM_Y, "aim_y")
        offset += N_AIM_Y + N_BUTTONS
        self._validate_mask_group(mask, offset, N_DURATION, "duration")
        offset += N_DURATION
        if self.task.action.enable_macro_actions:
            self._validate_mask_group(
                mask,
                offset,
                self.task.action.n_macro_actions + 1,
                "macro",
            )

    @staticmethod
    def _validate_mask_group(mask: np.ndarray, offset: int, size: int, name: str) -> None:
        if not bool(mask[offset : offset + size].any()):
            raise EnvProtocolError(f"action_mask has no valid {name} action")

    @staticmethod
    def _validate_step_lifecycle(lifecycle: protocol.LifecycleState) -> None:
        if lifecycle not in (
            protocol.LifecycleState.RUNNING,
            protocol.LifecycleState.TERMINATING,
            protocol.LifecycleState.REPORT_DONE,
        ):
            raise EnvProtocolError(f"step returned non-running lifecycle {lifecycle.name}")

    def _next_tick_id(self) -> int:
        tick_id = self._tick_id
        self._tick_id += 1
        return tick_id

    def _server_tick_delta(
        self,
        response: protocol.DecodedStepResponse,
        *,
        fallback_ticks: int | None = None,
    ) -> int:
        fallback = (
            int(self.task.action.action_repeat) if fallback_ticks is None else int(fallback_ticks)
        )
        if fallback <= 0:
            raise ValueError("fallback_ticks must be positive")
        if self._last_server_tick is None:
            return fallback
        delta = int(response.server_tick) - int(self._last_server_tick)
        if delta <= 0:
            return fallback
        return delta

    @staticmethod
    def _raise_for_error(response: protocol.DecodedStepResponse, *, context: str) -> None:
        if response.error_code != protocol.StatusCode.OK:
            detail = f": {response.info}" if response.info else ""
            raise EnvProtocolError(
                f"{context} failed with {response.error_code.name}{detail}",
                status_code=response.error_code,
            )

    @staticmethod
    def _is_unbound_error_response(response: protocol.DecodedStepResponse) -> bool:
        return (
            response.error_code != protocol.StatusCode.OK
            and response.env_id == 0
            and response.tick_id == 0
        )

    def _to_gym_observation(
        self, observation: protocol.DecodedObservation
    ) -> dict[str, np.ndarray]:
        tier = self.task.observation.tier
        max_entities = self.task.observation.max_entities
        player_dim = PLAYER_FEATURE_DIMS[tier]
        entity_dim = ENTITY_FEATURE_DIMS[tier]

        global_state = np.zeros((GLOBAL_FEATURE_DIM,), dtype=np.float32)
        global_count = min(GLOBAL_FEATURE_DIM, len(observation.global_state))
        global_state[:global_count] = observation.global_state[:global_count]

        player_state = np.zeros((player_dim,), dtype=np.float32)
        player_count = min(player_dim, len(observation.player_state))
        player_state[:player_count] = observation.player_state[:player_count]

        raw_entities = np.asarray(observation.entities, dtype=np.float32)
        if raw_entities.size == 0:
            raw_entities = raw_entities.reshape((0, 0))
        elif raw_entities.ndim != 2:
            raise EnvProtocolError(f"entities must be rank-2, got shape {raw_entities.shape}")

        raw_mask = np.asarray(observation.entity_mask, dtype=bool).reshape(-1)
        if len(raw_mask) != raw_entities.shape[0]:
            raise EnvProtocolError(
                f"entity_mask length {len(raw_mask)} != entities length {raw_entities.shape[0]}"
            )

        entities = np.zeros((max_entities, entity_dim), dtype=np.float32)
        entity_count = min(max_entities, raw_entities.shape[0])
        feature_count = min(entity_dim, raw_entities.shape[1]) if entity_count > 0 else 0
        if entity_count > 0 and feature_count > 0:
            entities[:entity_count, :feature_count] = raw_entities[:entity_count, :feature_count]

        entity_mask = np.zeros((max_entities,), dtype=np.int8)
        entity_mask[:entity_count] = raw_mask[:entity_count].astype(np.int8, copy=False)

        return {
            "global": global_state,
            "player": player_state,
            "entities": entities,
            "entity_mask": entity_mask,
        }

    def _info_from_response(
        self,
        response: protocol.DecodedStepResponse,
        *,
        observation: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "schema_version": response.schema_version,
            "env_id": response.env_id,
            "tick_id": response.tick_id,
            "server_tick": response.server_tick,
            "action_mask": response.action_mask,
            "reward_events": response.reward_events,
            "lifecycle_state": response.lifecycle_state,
            "error_code": response.error_code,
            "episode_id": self._episode_id,
            "task_id": self.task.wire_id,
            "task_name": self.task.task_id,
        }
        if self.task.action.expose_action_combinations and observation is not None:
            combination_bits = startable_combination_bits(
                response.action_mask,
                enable_macro=self.task.action.enable_macro_actions,
                n_macros=self.task.action.n_macro_actions,
                player_state=observation["player"],
            )
            info["action_combination_catalog_version"] = COMBINATION_CATALOG_VERSION
            info["action_combination_bits"] = combination_bits
            info["action_combination_count"] = combination_bits.bit_count()
        if response.info is not None:
            info["raw_info"] = response.info
        return info

    @staticmethod
    def _episode_id_from(obs: dict[str, np.ndarray]) -> int:
        global_state = obs["global"]
        if len(global_state) <= 8:
            return 0
        return int(global_state[8])

    def _task_requires_boss(self) -> bool:
        return bool(self.task.task_id and self.task.task_id != "smoke")
