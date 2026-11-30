"""Integrity, portability, and architecture tests for Sisters of Battle champion."""

from __future__ import annotations

import hashlib
import json
import py_compile
import re
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hkrl.utils.config import load_task_config, load_train_config, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "models/sisters_champion"
SCRIPTS_DIR = REPO_ROOT / "scripts/sisters"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_all_repo_yaml_configs_load_cleanly() -> None:
    """Every YAML under configs/ must resolve with zero missing default parents."""
    yaml_files = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(yaml_files) >= 2
    for yf in yaml_files:
        raw = load_yaml(yf)
        assert isinstance(raw, dict) and raw
    train_cfg = load_train_config(REPO_ROOT / "configs/sisters_train.yaml")
    task_cfg = load_task_config(REPO_ROOT / "configs/sisters_task.yaml")
    assert train_cfg.transport.port == 5555
    assert task_cfg.task_id == "sisters_of_battle"


def test_zero_hardcoded_personal_or_machine_paths() -> None:
    """Guard against machine-specific, personal, Colab, or hardcoded-save paths leaking."""
    forbidden = re.compile(
        r"Mr\.Z|CodexArtifacts|HKRL-Handoff|/content/hk|/mnt/[a-z]/|D:\\Steam|D:/Steam"
        r"|D:\\DevTools|C:\\ffmpeg|mydrive:|WP18-ScaledDRL|HKRL-wp18|user3\.dat",
        re.IGNORECASE,
    )
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    violations: list[str] = []
    for rel in tracked:
        if rel.endswith((".tar.gz", ".bin", ".pt", ".png", ".jpg")):
            continue
        if rel == "python/tests/test_sisters_champion.py":
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if forbidden.search(txt):
            violations.append(rel)
    assert not violations, f"Found hardcoded personal/machine paths in: {violations}"


def test_public_docs_contain_no_internal_team_wording() -> None:
    """Ensure public-facing README and docs remain suitable for a general open-source audience."""
    forbidden = re.compile(r"组员|小组成员|本小组|答辩|评委")
    for rel in ("README.md", "docs/setup_guide.md", "docs/project_guide.md"):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing doc: {rel}"
        txt = p.read_text(encoding="utf-8")
        assert not forbidden.search(txt), f"Found internal team wording in {rel}"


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
    save_checks = []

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


def test_champion_receipts_and_optional_binary() -> None:
    """Verify Formal-100 receipts and local champion binary header/SHA-256 if present."""
    summary_path = MODEL_DIR / "summary.json"
    formal_path = MODEL_DIR / "formal100_summary.json"
    receipts_tar = MODEL_DIR / "formal100_receipts.tar.gz"
    wm_val = MODEL_DIR / "world_model/validation.json"

    for p in (summary_path, formal_path, receipts_tar, wm_val):
        assert p.is_file() and p.stat().st_size > 0, f"Missing champion artifact: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["selected_winner"] == "r06_best_holdout"

    formal = json.loads(formal_path.read_text(encoding="utf-8"))
    assert formal["episodes_done"] == 100
    assert formal["wins"] == 100
    assert formal["no_hit_wins"] == 65

    champ_bin = MODEL_DIR / "sisters_champion.bin"
    if champ_bin.is_file():
        assert _sha256(champ_bin) == summary["winner_bin_sha256"]
        with champ_bin.open("rb") as f:
            magic, first_size, trio_size = struct.unpack("<3I", f.read(12))
            (first_magic,) = struct.unpack("<I", f.read(4))
            f.seek(12 + first_size)
            (trio_magic,) = struct.unpack("<I", f.read(4))
        assert magic == 0x334C5149  # PHASE_MAGIC
        assert first_size > 0 and trio_size > 0
        assert first_magic == 0x3F4C5149  # ATTN_MAGIC (Phase-1 opener)
        assert trio_magic == 0x3F4C5149  # ATTN_MAGIC (Phase-2 Trio actor)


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
    "rel_path",
    [
        "scripts/install_mod.py",
        "scripts/sisters/play.py",
        "scripts/sisters/models.py",
        "scripts/sisters/collect_episode.py",
        "scripts/sisters/eval_parallel.py",
        "scripts/sisters/train_offline_wm_iql.py",
        "scripts/sisters/train_online_ppo.py",
    ],
)
def test_all_user_scripts_compile(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing script: {path}"
    py_compile.compile(str(path), doraise=True)


def test_assess_sisters_goals_and_play_imports() -> None:
    """Verify key helper scripts resolve configs and cross-script imports cleanly."""
    lib_dir = str(REPO_ROOT / "scripts/sisters/_lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    import assess_sisters_goals  # type: ignore[import-not-found]
    import play  # type: ignore[import-not-found]

    assert assess_sisters_goals.SPEC.is_file()
    assert play.DEFAULT_TRAIN_CFG.is_file()
    assert play.DEFAULT_TASK_CFG.is_file()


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
