"""Integrity, portability, and architecture tests for Sisters of Battle champion."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts/sisters"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_save_slot_auto_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preflight requires an existing save and an explicit choice when slots are ambiguous."""
    scripts_root = str(REPO_ROOT / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    from install_mod import discover_save_slot, resolve_port  # type: ignore[import-not-found]

    monkeypatch.delenv("HKRL_SAVE_SLOT", raising=False)
    monkeypatch.delenv("HKRL_PORT", raising=False)

    with pytest.raises(FileNotFoundError, match="No Hollow Knight save files"):
        discover_save_slot(save_dir=tmp_path)

    # Single existing save slot (e.g. slot 2) is auto-detected
    (tmp_path / "user2.dat").write_bytes(b"save2")
    assert discover_save_slot(save_dir=tmp_path) == (2, [2])

    (tmp_path / "user1.dat").write_bytes(b"save1")
    (tmp_path / "user2.modded.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple Hollow Knight saves"):
        discover_save_slot(save_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="Save slot 4 is missing"):
        discover_save_slot(explicit=4, save_dir=tmp_path)

    # Explicit / env / runtime_conf overrides always take priority
    assert discover_save_slot(explicit=1, save_dir=tmp_path) == (1, [1, 2])
    conf = {"HKRL_SAVE_SLOT": "2"}
    assert discover_save_slot(runtime_conf=conf, save_dir=tmp_path) == (2, [1, 2])
    monkeypatch.setenv("HKRL_SAVE_SLOT", "1")
    assert discover_save_slot(runtime_conf=conf, save_dir=tmp_path) == (1, [1, 2])
    assert discover_save_slot(explicit=2, runtime_conf=conf, save_dir=tmp_path) == (2, [1, 2])

    # Port resolution honors explicit -> env -> runtime_conf -> default
    assert resolve_port(None, {"HKRL_PORT": "5601"}, default=5555) == 5601
    monkeypatch.setenv("HKRL_PORT", "5602")
    assert resolve_port(None, {"HKRL_PORT": "5601"}, default=5555) == 5602
    assert resolve_port(5603, {"HKRL_PORT": "5601"}, default=5555) == 5603


def test_installer_repairs_missing_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing mod and a fresh directory both need the verified sidecar."""
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import install_mod

    managed = tmp_path / "hollow_knight_Data/Managed"
    managed.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="Modding API is missing"):
        install_mod.install_mod(tmp_path)
    (managed / "MMHOOK_Assembly-CSharp.dll").touch()

    source = tmp_path / "local"
    source.mkdir()
    mod = source / "HKRLEnvMod.dll"
    mod.write_bytes(b"test assembly")
    runtime = source / install_mod.FLATBUFFERS_DLL
    runtime.write_bytes(b"test runtime")
    monkeypatch.setattr(install_mod, "FLATBUFFERS_DLL_SHA256", _sha256(runtime))
    installed = install_mod.install_mod(tmp_path, local_dll=mod)
    assert install_mod.require_installed_mod(tmp_path) == installed
    installed_runtime = installed.with_name(runtime.name)
    installed_runtime.unlink()
    assert install_mod.install_mod(tmp_path, local_dll=mod) == installed
    assert installed_runtime.read_bytes() == runtime.read_bytes()
    assert installed.read_bytes() == mod.read_bytes()


def test_default_model_verifies_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import play

    model = tmp_path / "champion.bin"
    model.write_bytes(b"corrupt cache")
    source = tmp_path / "release.bin"
    source.write_bytes(b"correct release")
    monkeypatch.setattr(play, "DEFAULT_MODEL", model)
    monkeypatch.setattr(play, "DEFAULT_MODEL_URL", source.as_uri())
    monkeypatch.setattr(play, "DEFAULT_MODEL_SHA256", _sha256(source))
    assert play.ensure_default_model(model) == model
    assert model.read_bytes() == source.read_bytes()

    receipt = tmp_path / "unity-seed.txt"
    receipt.write_text("2\n1234\n", encoding="utf-8")
    assert play.verify_unity_seed(receipt, 2, 1234) == 1234
    with pytest.raises(RuntimeError, match="Unity seed receipt"):
        play.verify_unity_seed(receipt, 2, 1235)


def test_play_records_seed_from_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    import play

    model = tmp_path / "custom.bin"
    model.write_bytes(b"model")
    mod = tmp_path / "HKRLEnvMod.dll"
    mod.write_bytes(b"mod")
    monkeypatch.setattr(play, "find_game_exe", lambda _: tmp_path / "game")
    monkeypatch.setattr(play, "require_installed_mod", lambda _: mod)
    monkeypatch.setenv("HKRL_SAVE_DIR", str(tmp_path / "different-directory"))
    monkeypatch.setenv("HKRL_AUTH_TOKEN", "local-game-token")
    save_checks = []
    game_auth_tokens: list[str | None] = []

    def select_save(slot, runtime_conf, *, use_save_dir_override):
        save_checks.append(use_save_dir_override)
        return slot, [1, 2]

    monkeypatch.setattr(play, "discover_save_slot", select_save)
    monkeypatch.setattr(play, "wait_for_port", lambda *a, **k: True)
    monkeypatch.setattr(play.tempfile, "tempdir", str(tmp_path))

    game_env: dict[str, str] = {}

    def launch(*args: object, env: dict[str, str], **kwargs: object) -> SimpleNamespace:
        game_env.update(env)
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(play.subprocess, "Popen", launch)

    class FixtureGame:
        def __init__(self, *args: object, **kwargs: object) -> None:
            game_auth_tokens.append(getattr(args[0], "auth_token", None))
            self.episode = 0
            self.obs = {"player": np.array([0, 0, 0, 0, 9, 9, 0]), "global": np.zeros(5)}

        def reset(self, **kwargs: object) -> tuple[dict[str, np.ndarray], dict[str, int]]:
            self.episode += 1
            actual_seed = int(game_env["HKRL_ARENA_BASE_SEED"]) + self.episode - 1
            receipt = Path(game_env["HKRL_ARENA_SEED_RECEIPT"])
            receipt.write_text(f"{self.episode}\n{actual_seed}\n", encoding="utf-8")
            return self.obs, {"episode_id": self.episode}

        def step(self, action: object) -> tuple[dict[str, np.ndarray], float, bool, bool, dict]:
            event = SimpleNamespace(kind=play.K.BOSS_KILLED, entity_id=0)
            return self.obs, 0.0, True, False, {"reward_events": [event]}

        def close(self) -> None:
            pass

    monkeypatch.setattr(play, "HKRLEnv", FixtureGame)
    launch_args = dict(
        game_root=tmp_path,
        model_bin=model,
        episodes=2,
        first_seed=42,
        port=12345,
        save_slot=2,
        headless=True,
        width=1280,
        height=720,
    )
    assert play.run_episodes(**launch_args, preflight=True) == []
    assert not game_env
    output = play.run_episodes(**launch_args)
    assert save_checks == [False, False]
    assert game_env["HKRL_SAVE_SLOT"] == "2"
    assert game_auth_tokens == ["local-game-token"]
    assert [row["unity_reset_seed"] for row in output] == [42, 43]
    assert all(row["win"] and row["no_hit_win"] for row in output)
    assert all(row["mod_sha256"] == _sha256(mod) for row in output)


def test_parallel_lane_stages_its_own_unity_boot_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    import eval_parallel

    game = tmp_path / "original"
    data = game / "hollow_knight_Data"
    data.mkdir(parents=True)
    (game / "hollow_knight.x86_64").write_bytes(b"game")
    source_config = data / "boot.config"
    source_config.write_text("single-instance=\nother-setting=1\n", encoding="utf-8")
    (data / "Managed").mkdir()
    links = {}

    def record_link(path, target, target_is_directory=False):
        links[path] = target

    monkeypatch.setattr(Path, "symlink_to", record_link)
    for lane_name in ("one", "two"):
        staged = eval_parallel.stage_lane_game(game, tmp_path / lane_name)
        staged_data = staged / "hollow_knight_Data"
        assert (staged_data / "boot.config").read_text(encoding="utf-8") == "other-setting=1\n"
        assert links[staged_data / "Managed"] == data / "Managed"
    assert source_config.read_text(encoding="utf-8") == "single-instance=\nother-setting=1\n"


def test_steam_vdf_parser_discovers_cross_drive_libraries(tmp_path: Path) -> None:
    """Verify Steam libraryfolders.vdf parsing discovers games on arbitrary drives."""
    scripts_root = str(REPO_ROOT / "scripts")
    if scripts_root not in sys.path:
        sys.path.insert(0, scripts_root)
    from install_mod import parse_steam_library_paths  # type: ignore[import-not-found]

    vdf = tmp_path / "libraryfolders.vdf"
    vdf.write_text(
        '"libraryfolders"\n{\n  "0"\n  {\n    "path"\t\t"C:\\\\Program Files (x86)\\\\Steam"\n'
        '  }\n  "1"\n  {\n    "path"\t\t"E:\\\\SteamLibrary"\n  }\n}\n',
        encoding="utf-8",
    )
    roots = parse_steam_library_paths(vdf)
    assert len(roots) == 2
    assert any("SteamLibrary" in str(r) for r in roots)


def test_attn_recurrent_actor_forward_and_binary_export(tmp_path: Path) -> None:
    """Verify V2 AttnRecurrentActor forward pass and dual-phase .bin serialization."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    from models import (  # type: ignore[import-not-found]
        ATTN_MAGIC,
        PHASE_MAGIC,
        AttnRecurrentActor,
        export_two_phase_attn,
    )

    torch.manual_seed(42)
    catalogue = torch.zeros((16, 3), dtype=torch.int64)
    actor = AttnRecurrentActor(
        catalogue,
        d_boss=16,
        d_disc=8,
        d_past=16,
        d_tok=32,
        n_heads=2,
        d_model=64,
        d_ffn=128,
        n_blocks=1,
        n_gru_layers=2,
        dropout=0.0,
    ).eval()

    x = torch.randn(1, 5, 964)
    with torch.no_grad():
        logits = actor(x)
    assert logits.shape == (1, 5, 16)
    assert torch.isfinite(logits).all()

    out_bin = tmp_path / "test_champion.bin"
    info = export_two_phase_attn(
        actor, np.zeros((16, 3), dtype=np.int32), out_bin, opening_actor=actor
    )
    assert out_bin.is_file() and info["bytes"] == out_bin.stat().st_size
    with out_bin.open("rb") as f:
        pmagic, fsz, tsz, amagic = struct.unpack("<4I", f.read(16))
    assert pmagic == PHASE_MAGIC and amagic == ATTN_MAGIC and fsz > 0 and tsz > 0


@pytest.mark.parametrize(
    ("continuous", "incomplete"),
    [
        (False, {"champion.bin": None}),
        (False, {"champion.pt": None}),
        (False, {"champion.pt": None, "champion.bin": None}),
        (True, {"latest.pt": None, "latest.bin": None}),
        (True, {"latest.bin": b""}),
    ],
)
def test_online_resume_preserves_incomplete_checkpoint(
    tmp_path: Path, continuous: bool, incomplete: dict[str, bytes | None]
) -> None:
    files: dict[str, bytes | None] = {
        "champion.pt": b"trained weights",
        "champion.bin": b"trained native policy",
        "rl-history.json": b'[{"round": 12}]',
    }
    if continuous:
        files.update({"latest.pt": b"working weights", "latest.bin": b"working native policy"})
    files.update(incomplete)
    existing = {name: content for name, content in files.items() if content is not None}
    for name, content in existing.items():
        (tmp_path / name).write_bytes(content)

    input_path = str(tmp_path / "unused-input")
    command = [
        sys.executable,
        str(SCRIPTS_DIR / "train_online_ppo.py"),
        "--resume",
        "--work-dir",
        str(tmp_path),
    ]
    for flag in ("--init-learner", "--init-native", "--world", "--world-val", "--game-root"):
        command.extend((flag, input_path))
    if continuous:
        command.append("--continuous")
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)

    assert result.returncode == 2
    assert "Cannot resume; missing or empty checkpoint files:" in result.stderr
    for name in incomplete:
        assert name in result.stderr
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == existing


def _write_elite_candidate(folder: Path, payload: bytes = b"verified rollout") -> str:
    folder.mkdir(parents=True)
    digest = hashlib.sha256(payload).hexdigest()
    (folder / "dev-000.npz").write_bytes(payload)
    (folder / "episode-000.json").write_text(
        json.dumps({"win": True, "truncated": False, "tape_sha256": digest}),
        encoding="utf-8",
    )
    (folder / "manifest.json").write_text(
        json.dumps([{"file": "dev-000.npz", "tape_sha256": digest}]),
        encoding="utf-8",
    )
    return digest


def test_elite_pool_imports_verified_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    from train_online_ppo import update_elite_pool

    rollouts = tmp_path / "rollouts"
    folder = rollouts / "games/7-policy/attempt-1/game"
    digest = _write_elite_candidate(folder)
    elite = tmp_path / "elite-pool"
    row = {"win": True, "seed": 7, "folder": folder.relative_to(rollouts).as_posix()}

    assert update_elite_pool(elite, [row], rollouts, 1) == (1, 1)
    imported = elite / "r01_s7"
    assert (imported / "rollout.npz").read_bytes() == b"verified rollout"
    manifest = json.loads((imported / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == [{"file": "rollout.npz", "tape_sha256": digest}]

    (folder / "dev-000.npz").write_bytes(b"changed after receipt")
    with pytest.raises(ValueError, match="tape hash mismatch"):
        update_elite_pool(elite, [row], rollouts, 1)
    assert (imported / "rollout.npz").read_bytes() == b"verified rollout"


def test_elite_pool_rejects_artifact_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    from train_online_ppo import update_elite_pool

    rollouts = tmp_path / "rollouts"
    rollouts.mkdir()
    outside = tmp_path / "outside"
    _write_elite_candidate(outside)
    elite = tmp_path / "elite-pool"
    base_row = {"win": True, "seed": 7}

    for folder in ("../outside", str(outside.resolve())):
        with pytest.raises(ValueError, match=r"relative path|unsafe path component"):
            update_elite_pool(elite, [{**base_row, "folder": folder}], rollouts, 1)

    source = rollouts / "games/7-policy/attempt-1/game"
    _write_elite_candidate(source)
    row = {**base_row, "folder": source.relative_to(rollouts).as_posix()}
    external_tape = tmp_path / "outside.npz"
    external_tape.write_bytes(b"outside tape")
    external_hash = hashlib.sha256(external_tape.read_bytes()).hexdigest()
    for tape_name in ("../outside.npz", str(external_tape.resolve()), "nested/tape.npz"):
        (source / "manifest.json").write_text(
            json.dumps([{"file": tape_name, "tape_sha256": external_hash}]),
            encoding="utf-8",
        )
        with pytest.raises(
            ValueError, match=r"relative path|unsafe path component|without separators"
        ):
            update_elite_pool(elite, [row], rollouts, 1)
    assert external_tape.read_bytes() == b"outside tape"
    assert not (elite / "r01_s7").exists()


def test_elite_pool_rejects_symlink_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    from train_online_ppo import update_elite_pool

    rollouts = tmp_path / "rollouts"
    outside_source = tmp_path / "outside-source"
    _write_elite_candidate(outside_source)
    linked_source = rollouts / "games/linked"
    linked_source.parent.mkdir(parents=True)
    try:
        linked_source.symlink_to(outside_source, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink creation requires developer mode or privilege")
        raise
    row = {"win": True, "seed": 7, "folder": "games/linked"}
    elite = tmp_path / "elite-pool"
    with pytest.raises(ValueError, match="escapes its artifact root"):
        update_elite_pool(elite, [row], rollouts, 1)

    source = rollouts / "games/7-policy/attempt-1/game"
    _write_elite_candidate(source)
    row["folder"] = source.relative_to(rollouts).as_posix()
    outside_destination = tmp_path / "outside-destination"
    outside_destination.mkdir()
    marker = outside_destination / "marker.txt"
    marker.write_text("unchanged", encoding="utf-8")
    (elite / "r01_s7").symlink_to(outside_destination, target_is_directory=True)
    with pytest.raises(ValueError, match="must not be a symlink"):
        update_elite_pool(elite, [row], rollouts, 1)
    assert marker.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("interrupted_at", ["champion.pt", "champion.bin", "rl-history.json"])
def test_resume_completes_interrupted_checkpoint_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted_at: str
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR / "_lib"))
    from checkpoint_update import commit_checkpoint, pending_checkpoint, recover_checkpoint

    work_dir = tmp_path / "run"
    work_dir.mkdir()
    files = {}
    for name in ("champion.pt", "champion.bin", "latest.pt", "latest.bin"):
        (work_dir / name).write_text(f"old {name}", encoding="utf-8")
        files[name] = tmp_path / name
        files[name].write_text(f"new {name}", encoding="utf-8")
    history_path = work_dir / "rl-history.json"
    history_path.write_text('[{"round": 1}]', encoding="utf-8")
    history = [{"round": 1}, {"round": 2}]
    replace = Path.replace

    def interrupt(source: Path, target: Path) -> Path:
        if target.name == interrupted_at:
            raise OSError("simulated process interruption")
        return replace(source, target)

    with monkeypatch.context() as interruption:
        interruption.setattr(Path, "replace", interrupt)
        with pytest.raises(OSError, match="simulated process interruption"):
            commit_checkpoint(work_dir, files, history)
    assert pending_checkpoint(work_dir).is_file()
    assert json.loads(history_path.read_text(encoding="utf-8")) == [{"round": 1}]

    recover_checkpoint(work_dir)
    recover_checkpoint(work_dir)
    assert not pending_checkpoint(work_dir).exists()
    assert all((work_dir / name).read_bytes() == path.read_bytes() for name, path in files.items())
    assert json.loads(history_path.read_text(encoding="utf-8")) == history


def test_online_resume_rejects_legacy_pair_from_different_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS_DIR))
    from train_online_ppo import main
    from wp22_attn_model import AttnRecurrentActor, export_two_phase_attn

    catalogue = torch.zeros((16, 3), dtype=torch.int32)
    actor = AttnRecurrentActor(
        catalogue,
        d_boss=16,
        d_disc=8,
        d_past=8,
        d_tok=32,
        n_heads=2,
        d_model=32,
        d_ffn=64,
        n_blocks=1,
        n_gru_layers=1,
        dropout=0.0,
    ).eval()
    original_bin = tmp_path / "champion.bin"
    export_two_phase_attn(actor, catalogue.numpy(), original_bin, opening_actor=actor)
    with torch.no_grad():
        next(actor.parameters()).add_(1)
    weights = tmp_path / "champion.pt"
    torch.save(
        {
            "state": actor.state_dict(),
            "catalogue": catalogue,
            "provenance": {"scaled_cfg": actor.cfg},
        },
        weights,
    )
    original = {path: path.read_bytes() for path in (weights, original_bin)}
    argv = ["train_online_ppo.py", "--resume", "--work-dir", str(tmp_path)]
    for flag in ("--init-learner", "--init-native", "--world", "--world-val", "--game-root"):
        argv.extend((flag, str(tmp_path / "unused-input")))
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit, match="2"):
        main()
    assert "Mismatched checkpoint pair champion.pt / champion.bin" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in original} == original
