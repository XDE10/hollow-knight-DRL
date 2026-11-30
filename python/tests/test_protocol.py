"""Protocol-level invariants and FlatBuffers encode/decode helpers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import flatbuffers
import numpy as np
import pytest
from hkrl import protocol
from hkrl.schema.HKRL import (
    EntityState as FbEntityState,
)
from hkrl.schema.HKRL import (
    GlobalState as FbGlobalState,
)
from hkrl.schema.HKRL import (
    Observation as FbObservation,
)
from hkrl.schema.HKRL import (
    PlayerState as FbPlayerState,
)
from hkrl.schema.HKRL import (
    RewardEvent as FbRewardEvent,
)
from hkrl.schema.HKRL import (
    StepRequest as FbStepRequest,
)
from hkrl.schema.HKRL import (
    StepResponse as FbStepResponse,
)
from hkrl.spaces import BUTTON_BITS


def test_schema_version_matches_csharp_constant_and_schema_file() -> None:
    root = Path(__file__).parents[2]
    csharp_protocol = (root / "mod/HKRLEnvMod/Transport/Protocol.cs").read_text(encoding="utf-8")
    schema = (root / "schema/hkrl.fbs").read_text(encoding="utf-8")

    assert f"SchemaVersion = {protocol.SCHEMA_VERSION}" in csharp_protocol
    assert "NotRunning = 7" in schema
    assert "enable_macro_actions:bool = true" in schema
    assert "n_macro_actions:int = 11" in schema
    assert "task_scene:string" in schema


def test_flatc_toolchain_matches_csharp_runtime() -> None:
    root = Path(__file__).parents[2]
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    env = (root / "environment.yml").read_text(encoding="utf-8")
    mod_env = (root / "environment-mod-build.yml").read_text(encoding="utf-8")
    pyproject = (root / "python/pyproject.toml").read_text(encoding="utf-8")
    csproj = (root / "mod/HKRLEnvMod/HKRLEnvMod.csproj").read_text(encoding="utf-8")
    build_script = (root / "scripts/build_mod_ci.sh").read_text(encoding="utf-8")

    assert 'Google.FlatBuffers" Version="23.5.26"' in csproj
    assert "CSHARP_FLATC_VERSION ?= 23.5.26" in makefile
    assert "CONDA_MOD_FLATC :=" in makefile
    assert "conda run -n hkrl-mod-build which flatc" in makefile
    assert "FLATC_CS  ?= $(if $(CONDA_MOD_FLATC),$(CONDA_MOD_FLATC),$(FLATC))" in makefile
    assert '"flatbuffers>=24.3.25"' in env
    assert "flatbuffers=23.5.26" in mod_env
    assert '"flatbuffers>=24.3.25"' in pyproject
    assert "HKRL_CSHARP_FLATC_VERSION:-23.5.26" in build_script
    assert "FLATC_CS=/path/to/flatc-$(CSHARP_FLATC_VERSION)" in makefile
    assert "rm -rf $(CS_SCHEMA)/HKRL" in makefile


def test_enum_mirrors_have_expected_members() -> None:
    assert protocol.Command.STEP == 0
    assert protocol.LifecycleState.RUNNING.name == "RUNNING"
    assert protocol.StatusCode.OK == 0
    assert protocol.StatusCode.NOT_RUNNING == 7
    assert protocol.EntityType.BOSS == 1
    assert protocol.Team.NEUTRAL == 0
    assert protocol.Team.ENEMY == 1
    assert protocol.Team.PLAYER_CREATED == 2


def test_encode_step_request_builds_schema_payload() -> None:
    frame = protocol.encode_step_request(
        command=protocol.Command.SET_TASK,
        action={
            "movement_x": 2,
            "aim_y": 0,
            "buttons": {"attack": True, "dash": True},
            "duration": 3,
            "macro": 2,
        },
        env_id=3,
        tick_id=42,
        action_repeat=4,
        policy_version=7,
        client_time=12.5,
        task_id=11,
        time_scale=2.0,
        enable_macro_actions=True,
        n_macro_actions=4,
        task_scene="GG_Custom_Boss",
    )

    assert FbStepRequest.StepRequest.StepRequestBufferHasIdentifier(frame, 0)
    request = FbStepRequest.StepRequest.GetRootAs(frame, 0)

    assert request.SchemaVersion() == protocol.SCHEMA_VERSION
    assert request.EnvId() == 3
    assert request.TickId() == 42
    assert request.Command() == protocol.Command.SET_TASK
    assert request.ActionRepeat() == 4
    assert request.PolicyVersion() == 7
    assert request.ClientTime() == 12.5
    assert request.TaskId() == 11
    assert request.TimeScale() == 2.0
    assert request.EnableMacroActions() is True
    assert request.NMacroActions() == 4
    assert request.TaskScene() == b"GG_Custom_Boss"

    action = request.Action()
    assert action is not None
    assert action.MovementX() == 2
    assert action.AimY() == 0
    assert action.Buttons() == (1 << BUTTON_BITS["attack"]) | (1 << BUTTON_BITS["dash"])
    assert action.DurationIdx() == 3
    assert action.MacroId() == 1


def test_encode_step_request_rejects_invalid_action_layout() -> None:
    with pytest.raises(ValueError, match="enable_macro_actions"):
        protocol.encode_step_request(enable_macro_actions=1)
    with pytest.raises(ValueError, match="n_macro_actions"):
        protocol.encode_step_request(n_macro_actions=True)
    with pytest.raises(ValueError, match="n_macro_actions"):
        protocol.encode_step_request(n_macro_actions=-1)
    with pytest.raises(ValueError, match="task_scene"):
        protocol.encode_step_request(task_scene=123)  # type: ignore[arg-type]


def test_encode_step_request_default_action_is_lifecycle_poll_noop() -> None:
    frame = protocol.encode_step_request(
        command=protocol.Command.STEP,
        action=None,
        action_repeat=1,
    )

    request = FbStepRequest.StepRequest.GetRootAs(frame, 0)
    action = request.Action()
    assert action is not None
    assert action.MovementX() == 1
    assert action.AimY() == 1
    assert action.Buttons() == 0
    assert action.DurationIdx() == 0
    assert action.MacroId() == -1
    assert request.ActionRepeat() == 1
    assert request.EnableMacroActions() is True
    assert request.NMacroActions() == 11
    assert request.TaskScene() is None


def test_encode_step_request_rejects_non_binary_buttons() -> None:
    with pytest.raises(ValueError, match="button mapping values"):
        protocol.encode_step_request(action={"buttons": {"attack": "yes"}})

    with pytest.raises(ValueError, match="buttons sequence values"):
        protocol.encode_step_request(action={"buttons": [0, 1, 2, 0, 0, 0, 0, 0, 0]})


def test_decode_step_response_decodes_observation_events_and_mask() -> None:
    frame = _build_step_response()

    decoded = protocol.decode_step_response(frame)

    assert decoded.schema_version == protocol.SCHEMA_VERSION
    assert decoded.env_id == 5
    assert decoded.tick_id == 42
    assert decoded.server_tick == 4242
    assert decoded.terminated is False
    assert decoded.truncated is False
    assert decoded.lifecycle_state is protocol.LifecycleState.RUNNING
    assert decoded.error_code is protocol.StatusCode.OK
    assert decoded.info == '{"debug": true}'
    np.testing.assert_array_equal(decoded.action_mask, np.array([True, False, True]))

    assert decoded.reward_events == [
        protocol.RewardEvent(
            kind=protocol.RewardEventKind.DAMAGE_DEALT,
            entity_id=99,
            amount=2.5,
            aux_int=1,
            aux_int2=2,
        )
    ]

    assert decoded.observation is not None
    np.testing.assert_allclose(
        decoded.observation.global_state, [123, 7, 11, 2, 1.5, 2.0, 0.02, 1, 77]
    )
    np.testing.assert_allclose(
        decoded.observation.player_state[:8],
        [10.0, 20.0, 1.0, -1.0, 8.0, 9.0, 33.0, 99.0],
    )
    assert decoded.observation.player_state[9] == 1.0  # on_ground
    assert decoded.observation.player_state[22] == 1.0  # can_attack
    np.testing.assert_allclose(
        decoded.observation.player_state[25:],
        [101.0, 7.0, 202.0, 303.0, 404.0, 0.6, 511.0],
    )
    assert decoded.observation.entities.shape == (1, 24)
    np.testing.assert_allclose(
        decoded.observation.entities[0, :14],
        [99, protocol.EntityType.BOSS, 1, 1001, 2002, 3003, 15, 25, 5, 5, -1, 0.5, 20, 30],
    )
    np.testing.assert_array_equal(decoded.observation.entity_mask, np.array([True]))


def test_decode_step_response_rejects_schema_mismatch() -> None:
    frame = _build_step_response(
        schema_version=protocol.SCHEMA_VERSION + 1,
        error_code=protocol.StatusCode.SCHEMA_MISMATCH,
    )

    with pytest.raises(ValueError, match="schema mismatch"):
        protocol.decode_step_response(frame)


@pytest.mark.parametrize(
    ("response_kwargs", "decode_kwargs", "message"),
    [
        (
            {"reward_event_count": protocol.MAX_REWARD_EVENTS + 1},
            {},
            "reward_events length",
        ),
        (
            {"action_mask_values": [True, False, True, False]},
            {"expected_action_mask_length": 3},
            "action_mask length",
        ),
        (
            {"entity_count": protocol.MAX_ENTITIES + 1},
            {},
            "entities length",
        ),
        (
            {"entity_mask_count": 2},
            {},
            "entity_mask length",
        ),
        (
            {"info_text": "x" * (protocol.MAX_INFO_BYTES + 1)},
            {},
            "info length",
        ),
    ],
)
def test_decode_step_response_rejects_oversized_collections_before_materializing(
    response_kwargs: dict[str, object],
    decode_kwargs: dict[str, int],
    message: str,
) -> None:
    frame = _build_step_response(**response_kwargs)

    with pytest.raises(ValueError, match=message):
        protocol.decode_step_response(frame, **decode_kwargs)


def test_decode_step_response_accepts_protocol_cardinality_limits() -> None:
    from hkrl.transport.tcp import MAX_FRAME_BYTES

    frame = _build_step_response(
        reward_event_count=protocol.MAX_REWARD_EVENTS,
        action_mask_values=[True] * protocol.MAX_ACTION_MASK_LENGTH,
        entity_count=protocol.MAX_ENTITIES,
        entity_mask_count=protocol.MAX_ENTITIES,
        info_text="x" * protocol.MAX_INFO_BYTES,
    )

    assert len(frame) <= MAX_FRAME_BYTES
    decoded = protocol.decode_step_response(
        frame,
        expected_action_mask_length=protocol.MAX_ACTION_MASK_LENGTH,
        max_entities=protocol.MAX_ENTITIES,
    )

    assert len(decoded.reward_events) == protocol.MAX_REWARD_EVENTS
    assert len(decoded.action_mask) == protocol.MAX_ACTION_MASK_LENGTH
    assert decoded.observation is not None
    assert len(decoded.observation.entities) == protocol.MAX_ENTITIES
    assert len(decoded.observation.entity_mask) == protocol.MAX_ENTITIES
    assert decoded.info == "x" * protocol.MAX_INFO_BYTES


def test_decode_step_response_preserves_unbound_error_without_action_mask() -> None:
    frame = _build_step_response(
        error_code=protocol.StatusCode.INTERNAL_ERROR,
        action_mask_values=[],
    )

    decoded = protocol.decode_step_response(frame, expected_action_mask_length=3)

    assert decoded.error_code is protocol.StatusCode.INTERNAL_ERROR
    assert decoded.action_mask.size == 0


def test_ping_does_not_inherit_a_stale_reset_error() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    method = controller[controller.index("private static bool ShouldReportLifecycleError") :]
    assert "ShouldReportLifecycleError(request)" in controller
    assert "request.Command == HKRL.Command.Ping" not in method


def test_mod_enforces_policy_capability_boundary() -> None:
    root = Path(__file__).parents[2]
    policy = (root / "mod/HKRLEnvMod/Action/TrainingCapabilityPolicy.cs").read_text(
        encoding="utf-8"
    )
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "AllowedButtonMask" in policy
    assert "action.MovementX > 2" in policy
    assert "action.DurationIdx >= ActionMasker.DurationCount" in policy
    assert "_actions.Apply(DecodedAction.Noop)" in controller


def test_tcp_frame_limits_match_directional_needs() -> None:
    from hkrl.transport.tcp import MAX_FRAME_BYTES

    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    assert MAX_FRAME_BYTES == 1 * 1024 * 1024
    assert "MaxResponseFrameBytes = 1 * 1024 * 1024" in server
    assert "MaxRequestFrameBytes = 64 * 1024" in server


def test_mod_tcp_server_drains_outbound_only_after_auth() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    assert "if (authenticated)" in server
    assert "DrainOutbound(stream, sessionId);" in server
    assert server.index("if (authenticated)") < server.index("DrainOutbound(stream, sessionId);")


def test_mod_tcp_server_uses_mutual_nonce_authentication() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    assert "RandomNumberGenerator.Create()" in server
    assert "new HMACSHA256(key)" in server
    assert "ServerProofLabel" in server
    assert "ClientProofLabel" in server
    assert "AuthChallengePrefix" in server
    assert "AuthResponsePrefix" in server
    assert "FixedTimeEquals(suppliedProof, expectedProof)" in server
    assert r'GetBytes("HKRL_AUTH\0")' not in server


def test_mod_tcp_server_accepts_reconnect_after_half_closed_client() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    assert "IsClientDisconnected(client)" in server
    assert "socket.Poll(0, SelectMode.SelectRead)" in server
    assert "socket.Available == 0" in server
    assert server.index("IsClientDisconnected(client)") < server.index("stream.DataAvailable")


def test_mod_tcp_server_clears_connection_queues_between_clients() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    assert "ClearConnectionQueues();" in server
    assert "_inboundRequests.Clear();" in server
    assert "_outboundResponses.Clear();" in server
    assert "_pendingInboundBytes = 0;" in server
    assert "_pendingOutboundBytes = 0;" in server
    assert server.index("ConfigureClient(client);") < server.index("ClearConnectionQueues();")
    assert server.index("ClearConnectionQueues();") < server.index("_client = client;")


def test_mod_tcp_server_bounds_queued_protocol_work() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "MaxPendingInboundFrames = 8" in server
    assert "MaxPendingInboundBytes = MaxPendingInboundFrames * MaxRequestFrameBytes" in server
    assert "MaxPendingOutboundFrames = 8" in server
    assert "MaxPendingOutboundBytes = MaxResponseFrameBytes + sizeof(int)" in server
    assert "if (!TryEnqueueInbound" in server
    assert "if (!TryEnqueueOutbound" in server
    assert "DisconnectClient(sessionId);" in server
    assert "MaxRequestsPerTick = 4" in controller
    assert "processed < MaxRequestsPerTick" in controller
    assert "_server.DisconnectSession(frame.SessionId);" in controller


def test_mod_tcp_server_rejects_reauthentication_queue_bypass() -> None:
    root = Path(__file__).parents[2]
    server = (root / "mod/HKRLEnvMod/Transport/TcpServer.cs").read_text(encoding="utf-8")

    auth_branch = server.split("if (IsAuthFrame(payload))", 1)[1]
    assert "if (authenticated)" in auth_branch
    assert auth_branch.index("if (authenticated)") < auth_branch.index("return;")
    assert "TryEnqueueInbound" not in auth_branch.split("return;", 1)[0]


def test_mod_step_controller_cancels_repeated_steps_after_reconnect() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "_repeatSessionId = sessionId" in controller
    assert "var sessionId = _repeatSessionId" in controller
    assert "_server.IsCurrentSession(sessionId)" in controller
    assert "_repeatSessionId = 0;" in controller
    assert controller.index("var sessionId = _repeatSessionId") < controller.index(
        "commandError = ApplyRepeatedStep(request)"
    )


def test_mod_step_controller_clears_input_on_connection_state_change() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "RefreshConnectionControlState();" in controller
    assert "_server.CurrentSessionId" in controller
    assert "_server.HasClient" in controller
    assert "_observedSessionId = currentSessionId" in controller
    assert "_observedHasClient = hasClient" in controller
    assert "ClearControlState();" in controller
    assert "private void ClearControlState()" in controller
    assert "_actions.DisableInput();" in controller


def test_mod_step_controller_honors_action_repeat_contract() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "_repeatRequest" in controller
    assert "_repeatTicksRemaining = request.ActionRepeat - 1" in controller
    assert "ApplyRepeatedStep" in controller
    assert "BufferedTerminalEvent" in controller


def test_mod_multi_boss_terminal_requires_no_living_boss() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "bossKilled && !HasLivingBoss(observation)" in controller
    assert "entity.EntityType == HKRL.EntityType.Boss && entity.Hp > 0" in controller


def test_mod_step_controller_rejects_non_poll_step_before_running() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "HKRL.StatusCode.NotRunning" in controller
    assert "IsNoopPollStep(request)" in controller
    assert "DecodedAction.Noop" in controller
    step = controller.split("case HKRL.Command.Step:", 1)[1].split("case HKRL.Command.Pause:", 1)[0]
    assert step.index("HKRL.StatusCode.NotRunning") < step.index("_actions.Apply(")
    local = controller.split("FixedTickCore();", 1)[1].split("_actions.ApplyLocalInput(", 1)[0]
    assert "_lifecycle.IsRunning" in local


def test_mod_control_commands_do_not_advance_episode_lifecycle() -> None:
    root = Path(__file__).parents[2]
    controller = (root / "mod/HKRLEnvMod/Env/StepController.cs").read_text(encoding="utf-8")

    assert "private static bool ShouldAdvanceLifecycle(DecodedStepRequest request)" in controller
    assert "state = ShouldAdvanceLifecycle(request)" in controller
    assert "request.Command == HKRL.Command.Reset" in controller
    assert "request.Command == HKRL.Command.SetTask" in controller
    assert "request.Command == HKRL.Command.Step" in controller

    start = controller.index("private static bool ShouldAdvanceLifecycle")
    helper = controller[start : controller.index("private bool ShouldContinueRepeat", start)]
    assert "HKRL.Command.Ping" not in helper
    assert "HKRL.Command.Pause" not in helper
    assert "HKRL.Command.Resume" not in helper
    assert "HKRL.Command.SetTimescale" not in helper


def test_mod_player_observation_carries_markov_timer_fields() -> None:
    root = Path(__file__).parents[2]
    observer = (root / "mod/HKRLEnvMod/Observation/PlayerObserver.cs").read_text(encoding="utf-8")
    codec = (root / "mod/HKRLEnvMod/Transport/MessageCodec.cs").read_text(encoding="utf-8")

    property_types = {
        "WallSliding": "bool",
        "Jumping": "bool",
        "Falling": "bool",
        "Dashing": "bool",
        "ShadowDashing": "bool",
        "Invulnerable": "bool",
        "InvulnTimer": "float",
        "AttackLockTimer": "float",
        "CastLockTimer": "float",
        "FocusState": "byte",
        "DashCooldown": "float",
    }
    for prop, csharp_type in property_types.items():
        assert f"public {csharp_type} {prop}" in observer

    for field in (
        "wall_sliding: player.WallSliding",
        "jumping: player.Jumping",
        "falling: player.Falling",
        "dashing: player.Dashing",
        "shadow_dashing: player.ShadowDashing",
        "invulnerable: player.Invulnerable",
        "invuln_timer: player.InvulnTimer",
        "attack_lock_timer: player.AttackLockTimer",
        "cast_lock_timer: player.CastLockTimer",
        "focus_state: player.FocusState",
        "dash_cooldown: player.DashCooldown",
    ):
        assert field in codec


def _build_step_response(
    *,
    schema_version: int = protocol.SCHEMA_VERSION,
    error_code: protocol.StatusCode = protocol.StatusCode.OK,
    reward_event_count: int = 1,
    action_mask_values: list[bool] | None = None,
    entity_count: int = 1,
    entity_mask_count: int | None = None,
    info_text: str = '{"debug": true}',
) -> bytes:
    builder = flatbuffers.Builder(512)

    info = builder.CreateString(info_text)
    reward_event_offsets = [_build_reward_event(builder) for _ in range(reward_event_count)]
    reward_events = _build_offset_vector(
        builder,
        FbStepResponse.StepResponseStartRewardEventsVector,
        reward_event_offsets,
    )

    action_mask = _build_bool_vector(
        builder,
        FbStepResponse.StepResponseStartActionMaskVector,
        [True, False, True] if action_mask_values is None else action_mask_values,
    )
    observation = _build_observation(
        builder,
        entity_count=entity_count,
        entity_mask_count=entity_mask_count,
    )

    FbStepResponse.StepResponseStart(builder)
    FbStepResponse.StepResponseAddSchemaVersion(builder, schema_version)
    FbStepResponse.StepResponseAddEnvId(builder, 5)
    FbStepResponse.StepResponseAddTickId(builder, 42)
    FbStepResponse.StepResponseAddServerTick(builder, 4242)
    FbStepResponse.StepResponseAddObservation(builder, observation)
    FbStepResponse.StepResponseAddRewardEvents(builder, reward_events)
    FbStepResponse.StepResponseAddActionMask(builder, action_mask)
    FbStepResponse.StepResponseAddTerminated(builder, False)
    FbStepResponse.StepResponseAddTruncated(builder, False)
    FbStepResponse.StepResponseAddLifecycleState(builder, protocol.LifecycleState.RUNNING)
    FbStepResponse.StepResponseAddErrorCode(builder, error_code)
    FbStepResponse.StepResponseAddInfo(builder, info)
    root = FbStepResponse.StepResponseEnd(builder)
    builder.Finish(root, file_identifier=protocol.FILE_IDENTIFIER)
    return bytes(builder.Output())


def _build_reward_event(builder: flatbuffers.Builder) -> int:
    FbRewardEvent.RewardEventStart(builder)
    FbRewardEvent.RewardEventAddKind(builder, protocol.RewardEventKind.DAMAGE_DEALT)
    FbRewardEvent.RewardEventAddEntityId(builder, 99)
    FbRewardEvent.RewardEventAddAmount(builder, 2.5)
    FbRewardEvent.RewardEventAddAuxInt(builder, 1)
    FbRewardEvent.RewardEventAddAuxInt2(builder, 2)
    return FbRewardEvent.RewardEventEnd(builder)


def _build_observation(
    builder: flatbuffers.Builder,
    *,
    entity_count: int = 1,
    entity_mask_count: int | None = None,
) -> int:
    global_state = _build_global_state(builder)
    player_state = _build_player_state(builder)
    entity_offsets = [_build_entity_state(builder) for _ in range(entity_count)]
    entities = _build_offset_vector(
        builder,
        FbObservation.ObservationStartEntitiesVector,
        entity_offsets,
    )
    mask_count = entity_count if entity_mask_count is None else entity_mask_count
    entity_mask = _build_bool_vector(
        builder,
        FbObservation.ObservationStartEntityMaskVector,
        [True] * mask_count,
    )

    FbObservation.ObservationStart(builder)
    FbObservation.ObservationAddGlobal(builder, global_state)
    FbObservation.ObservationAddPlayer(builder, player_state)
    FbObservation.ObservationAddEntities(builder, entities)
    FbObservation.ObservationAddEntityMask(builder, entity_mask)
    return FbObservation.ObservationEnd(builder)


def _build_global_state(builder: flatbuffers.Builder) -> int:
    FbGlobalState.GlobalStateStart(builder)
    FbGlobalState.GlobalStateAddSceneHash(builder, 123)
    FbGlobalState.GlobalStateAddArenaId(builder, 7)
    FbGlobalState.GlobalStateAddTaskId(builder, 11)
    FbGlobalState.GlobalStateAddDifficulty(builder, 2)
    FbGlobalState.GlobalStateAddTimeInEpisode(builder, 1.5)
    FbGlobalState.GlobalStateAddTimeScale(builder, 2.0)
    FbGlobalState.GlobalStateAddFixedDeltaTime(builder, 0.02)
    FbGlobalState.GlobalStateAddStageIndex(builder, 1)
    FbGlobalState.GlobalStateAddEpisodeId(builder, 77)
    return FbGlobalState.GlobalStateEnd(builder)


def _build_player_state(builder: flatbuffers.Builder) -> int:
    FbPlayerState.PlayerStateStart(builder)
    FbPlayerState.PlayerStateAddPosX(builder, 10.0)
    FbPlayerState.PlayerStateAddPosY(builder, 20.0)
    FbPlayerState.PlayerStateAddVelX(builder, 1.0)
    FbPlayerState.PlayerStateAddVelY(builder, -1.0)
    FbPlayerState.PlayerStateAddHp(builder, 8)
    FbPlayerState.PlayerStateAddMaxHp(builder, 9)
    FbPlayerState.PlayerStateAddSoul(builder, 33)
    FbPlayerState.PlayerStateAddMaxSoul(builder, 99)
    FbPlayerState.PlayerStateAddFacing(builder, 1)
    FbPlayerState.PlayerStateAddOnGround(builder, True)
    FbPlayerState.PlayerStateAddInvulnTimer(builder, 0.25)
    FbPlayerState.PlayerStateAddAttackLockTimer(builder, 0.5)
    FbPlayerState.PlayerStateAddCastLockTimer(builder, 0.75)
    FbPlayerState.PlayerStateAddFocusState(builder, 1)
    FbPlayerState.PlayerStateAddDashCooldown(builder, 0.1)
    FbPlayerState.PlayerStateAddDoubleJumpAvailable(builder, True)
    FbPlayerState.PlayerStateAddCanAttack(builder, True)
    FbPlayerState.PlayerStateAddCanCast(builder, True)
    FbPlayerState.PlayerStateAddCanFocus(builder, False)
    FbPlayerState.PlayerStateAddActorStateHash(builder, 101)
    FbPlayerState.PlayerStateAddActionFlags(builder, 7)
    FbPlayerState.PlayerStateAddSpellFsmStateHash(builder, 202)
    FbPlayerState.PlayerStateAddDreamNailFsmStateHash(builder, 303)
    FbPlayerState.PlayerStateAddNailArtsFsmStateHash(builder, 404)
    FbPlayerState.PlayerStateAddNailChargeTimer(builder, 0.6)
    FbPlayerState.PlayerStateAddAppliedInputButtons(builder, 511)
    return FbPlayerState.PlayerStateEnd(builder)


def _build_entity_state(builder: flatbuffers.Builder) -> int:
    FbEntityState.EntityStateStart(builder)
    FbEntityState.EntityStateAddEntityId(builder, 99)
    FbEntityState.EntityStateAddEntityType(builder, protocol.EntityType.BOSS)
    FbEntityState.EntityStateAddTeam(builder, 1)
    FbEntityState.EntityStateAddPrefabHash(builder, 1001)
    FbEntityState.EntityStateAddFsmNameHash(builder, 2002)
    FbEntityState.EntityStateAddFsmStateHash(builder, 3003)
    FbEntityState.EntityStateAddPosX(builder, 15.0)
    FbEntityState.EntityStateAddPosY(builder, 25.0)
    FbEntityState.EntityStateAddRelX(builder, 5.0)
    FbEntityState.EntityStateAddRelY(builder, 5.0)
    FbEntityState.EntityStateAddVelX(builder, -1.0)
    FbEntityState.EntityStateAddVelY(builder, 0.5)
    FbEntityState.EntityStateAddHp(builder, 20)
    FbEntityState.EntityStateAddMaxHp(builder, 30)
    FbEntityState.EntityStateAddHurtboxCenterX(builder, 15.0)
    FbEntityState.EntityStateAddHurtboxCenterY(builder, 25.0)
    FbEntityState.EntityStateAddHurtboxSizeX(builder, 2.0)
    FbEntityState.EntityStateAddHurtboxSizeY(builder, 4.0)
    FbEntityState.EntityStateAddHitboxActive(builder, True)
    FbEntityState.EntityStateAddDamage(builder, 2)
    FbEntityState.EntityStateAddTtl(builder, 0.5)
    FbEntityState.EntityStateAddPhase(builder, 1)
    FbEntityState.EntityStateAddThreatScore(builder, 0.75)
    FbEntityState.EntityStateAddFlags(builder, 3)
    return FbEntityState.EntityStateEnd(builder)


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
