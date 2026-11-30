#!/usr/bin/env python3
"""One-command playback & evaluation runner for the frozen Sisters of Battle champion.

Examples:
    python scripts/sisters/play.py
    python scripts/sisters/play.py --episodes 5 --seed 19900001
    python scripts/sisters/play.py --game-root "/path/to/Hollow Knight" --auto-install-mod
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "python", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hkrl.env import HKRLEnv
from hkrl.protocol import Command, encode_step_request
from hkrl.protocol import RewardEventKind as K
from hkrl.transport.factory import make_transport
from hkrl.utils.config import load_task_config, load_train_config
from install_mod import (
    discover_hollow_knight,
    discover_save_slot,
    download_verified,
    install_mod,
    require_installed_mod,
    resolve_port,
    sha256_file as _sha256,
)

discover_game_root = discover_hollow_knight

DEFAULT_MODEL = REPO_ROOT / "models/sisters_champion/sisters_champion.bin"
DEFAULT_MODEL_URL = os.environ.get(
    "HKRL_MODEL_URL",
    "https://github.com/XDE10/hollow-knight-DRL/releases/download/"
    "v1.0.0-sisters-champion/sisters_champion.bin",
)
DEFAULT_MODEL_SHA256 = "f97d6aba7911a4983ce8a242edc8e8ef708743483ac7dcd1e57aef8132a43b08"
DEFAULT_TRAIN_CFG = REPO_ROOT / "configs/sisters_train.yaml"
DEFAULT_TASK_CFG = REPO_ROOT / "configs/sisters_task.yaml"


def ensure_default_model(model_path: Path) -> Path:
    """Resolve a custom model or verify the pinned champion, downloading it if needed."""
    model_path = Path(os.path.abspath(model_path.expanduser()))
    if model_path == DEFAULT_MODEL:
        if not model_path.is_file() or _sha256(model_path) != DEFAULT_MODEL_SHA256:
            print(f"[HKRL] Downloading verified champion -> {model_path}", flush=True)
            download_verified(DEFAULT_MODEL_URL, model_path, DEFAULT_MODEL_SHA256)
    elif not model_path.is_file() or not model_path.stat().st_size:
        raise FileNotFoundError(f"Champion model missing or empty: {model_path}")
    return model_path


def verify_unity_seed(receipt: Path, episode_id: int, seed: int) -> int:
    try:
        actual = [int(line) for line in receipt.read_text(encoding="utf-8-sig").splitlines()]
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Could not read the Unity seed receipt: {receipt}") from exc
    if actual != [episode_id, seed]:
        raise RuntimeError(f"Unity seed receipt {actual} differs from [{episode_id}, {seed}].")
    return actual[1]


def find_game_exe(game_root: Path) -> Path:
    name = "hollow_knight.exe" if os.name == "nt" else "hollow_knight.x86_64"
    exe = game_root / name
    if not exe.is_file():
        raise FileNotFoundError(f"Expected the native Hollow Knight executable: {exe}")
    return exe


def read_runtime_conf(game_root: Path) -> dict[str, str]:
    conf = game_root / "hollow_knight_Data/Managed/Mods/HKRLEnvMod/hkrl-runtime.conf"
    values: dict[str, str] = {}
    if not conf.is_file():
        return values
    for raw in conf.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip()
    return values


def wait_for_port(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


def run_episodes(
    *,
    game_root: Path,
    model_bin: Path,
    episodes: int,
    first_seed: int,
    port: int | None,
    save_slot: int | None,
    headless: bool,
    width: int,
    height: int,
    auto_install_mod: bool = False,
    preflight: bool = False,
) -> list[dict[str, Any]]:
    # Validate configs & files BEFORE spawning Hollow Knight so errors never leave orphan windows
    cfg = load_train_config(str(DEFAULT_TRAIN_CFG))
    task = load_task_config(str(DEFAULT_TASK_CFG))
    task.action.action_repeat = 16
    task.time_limit_seconds = 360
    noop: dict[str, Any] = {
        "movement_x": 1,
        "aim_y": 1,
        "buttons": np.zeros(9, dtype=np.int8),
        "duration": 3,
    }
    if task.action.enable_macro_actions:
        noop["macro"] = 0

    if episodes < 1 or not 0 <= first_seed <= 2**31 - episodes:
        raise ValueError("Use a positive episode count and seeds within Unity's nonnegative Int32 range.")
    encode_step_request(command=Command.RESET, task_id=task.wire_id, task_scene=task.scene)
    exe = find_game_exe(game_root)

    runtime_conf = read_runtime_conf(game_root)
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("--port must be within 1–65535.")
    eff_port = resolve_port(port, runtime_conf, default=cfg.transport.port)
    eff_slot, found_slots = discover_save_slot(
        save_slot, runtime_conf, use_save_dir_override=False
    )
    print(f"[HKRL] Save slot: {eff_slot} (found {found_slots})", flush=True)
    try:
        mod_dll = require_installed_mod(game_root)
    except FileNotFoundError:
        if not auto_install_mod:
            raise
        mod_dll = install_mod(game_root)
    model_bin = ensure_default_model(model_bin)
    model_sha = _sha256(model_bin)
    mod_sha = _sha256(mod_dll)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", eff_port)) == 0:
            raise RuntimeError(f"TCP port {eff_port} is already in use. Close the game or pass --port.")
    if preflight:
        print(f"[HKRL] Preflight passed: RESET encoding, Mod {mod_sha}, model {model_sha}", flush=True)
        return []

    env_vars = dict(os.environ)
    for k in list(env_vars):
        if k.startswith("HKRL_NATIVE_") or k in ("HKRL_TACTICS_POLICY", "HKRL_TCP_ACTOR_PORT"):
            env_vars.pop(k, None)

    ledger_dir = tempfile.TemporaryDirectory(prefix="hkrl_play_")
    ledger_path = Path(ledger_dir.name) / "actor-ledger.txt"
    seed_receipt = ledger_path.with_name("unity-seed.txt")

    env_vars.update(
        {
            "HKRL_HOST": "127.0.0.1",
            "HKRL_PORT": str(eff_port),
            "HKRL_SAVE_SLOT": str(eff_slot),
            "HKRL_NATIVE_ACTOR": str(model_bin.resolve()),
            "HKRL_NATIVE_ACTOR_LEDGER": str(ledger_path),
            "HKRL_ARENA_BASE_SEED": str(first_seed),
            "HKRL_ARENA_SEED_RECEIPT": str(seed_receipt),
            "HKRL_DEVELOPMENT_SPEED": "1",
            "HKRL_SISTERS_NAIL_MULTIPLIER": "1",
            "SteamAppId": "367520",
            "SteamGameId": "367520",
        }
    )
    if "HKRL_AUTH_TOKEN" in runtime_conf and "HKRL_AUTH_TOKEN" not in env_vars:
        env_vars["HKRL_AUTH_TOKEN"] = runtime_conf["HKRL_AUTH_TOKEN"]
    if env_vars.get("HKRL_AUTH_TOKEN"):
        cfg.security.require_token = True
    if headless:
        env_vars["HKRL_COMPACT_RENDER"] = "1"
        env_vars["SDL_AUDIODRIVER"] = "dummy"

    args = [
        str(exe),
        "-screen-fullscreen", "0",
        "-screen-width", str(width),
        "-screen-height", str(height),
    ]
    if headless:
        args.extend(["-batchmode", "-nographics"])

    print(
        f"[HKRL] Launching Sisters Champion ({model_bin.name}, sha256={model_sha[:12]}) "
        f"on port {eff_port}, save slot {eff_slot} ({'headless' if headless else f'{width}x{height} windowed'})...",
        flush=True,
    )
    proc = subprocess.Popen(args, cwd=str(game_root), env=env_vars)

    results: list[dict[str, Any]] = []
    game: HKRLEnv | None = None
    try:
        if not wait_for_port(eff_port, proc, timeout_s=90.0):
            raise RuntimeError(
                f"Hollow Knight did not listen on 127.0.0.1:{eff_port} (exit={proc.poll()}). "
                "Verify HK Modding API + HKRLEnvMod.dll are installed (see README.md)."
            )

        game = HKRLEnv(make_transport(cfg, port=eff_port, environ=env_vars), task, step_timeout_s=20.0)
        dmg_names = {1: "BOSS_BODY", 2: "ENEMY_PROJECTILE", 3: "SPIKES", 4: "OTHER"}

        for ep_i in range(episodes):
            seed = first_seed + ep_i
            t0 = time.monotonic()
            obs, reset_info = game.reset(seed=seed, options={"reset_timeout_s": 90.0})
            unity_seed = verify_unity_seed(seed_receipt, reset_info["episode_id"], seed)
            hp0, max_hp0, soul0 = (int(round(float(x))) for x in obs["player"][4:7])
            dmg_counts: dict[str, int] = {}
            win = False
            game_sec = 0.0

            while True:
                obs, _, term, trunc, info = game.step(noop)
                game_sec = float(obs["global"][4])
                arena_won = False
                for ev in info.get("reward_events", ()):
                    if ev.kind == K.DAMAGE_TAKEN:
                        amt = int(round(float(ev.amount)))
                        if amt > 0:
                            name = dmg_names.get(int(ev.aux_int2), "OTHER")
                            dmg_counts[name] = dmg_counts.get(name, 0) + amt
                    elif ev.kind == K.BOSS_KILLED and ev.entity_id == 0:
                        arena_won = True
                if term and arena_won:
                    win = True
                if term or trunc:
                    break

            total_dmg = sum(dmg_counts.values())
            no_hit = bool(win and total_dmg == 0 and hp0 == 9 and soul0 == 0)
            rec = {
                "episode": ep_i + 1,
                "seed": seed,
                "unity_reset_seed": unity_seed,
                "policy_sha256": model_sha,
                "mod_sha256": mod_sha,
                "initial_masks": hp0,
                "initial_max_masks": max_hp0,
                "initial_soul": soul0,
                "win": win,
                "no_hit_win": no_hit,
                "total_damage": total_dmg,
                "damage_taken": dmg_counts,
                "game_sec": round(game_sec, 2),
                "wall_sec": round(time.monotonic() - t0, 1),
            }
            results.append(rec)
            print(
                f"  [Episode {ep_i + 1}/{episodes}] seed={seed} win={win} no_hit={no_hit} "
                f"dmg={total_dmg} ({dmg_counts}) game_t={rec['game_sec']}s wall_t={rec['wall_sec']}s",
                flush=True,
            )
    finally:
        if game is not None:
            try:
                game.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        ledger_dir.cleanup()

    wins = sum(int(r["win"]) for r in results)
    no_hits = sum(int(r["no_hit_win"]) for r in results)
    avg_dmg = sum(int(r["total_damage"]) for r in results) / max(1, len(results))
    print(
        f"[SUMMARY] episodes={len(results)} wins={wins}/{len(results)} "
        f"no_hit={no_hits}/{len(results)} avg_dmg={avg_dmg:.3f}",
        flush=True,
    )
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Play or evaluate the frozen Sisters of Battle champion.")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to frozen native actor .bin")
    ap.add_argument("--game-root", type=Path, default=None, help="Path to Hollow Knight directory (auto-detected if omitted)")
    ap.add_argument("--episodes", type=int, default=1, help="Number of fights to run")
    ap.add_argument("--seed", type=int, default=19900001, help="First deterministic evaluation seed")
    ap.add_argument("--port", type=int, default=None, help="Local TCP port for HKRLEnvMod (default: HKRL_PORT or 5555)")
    ap.add_argument("--save-slot", type=int, default=None, choices=(1, 2, 3, 4), help="Godhome save slot 1-4 (auto-detected if omitted)")
    ap.add_argument("--headless", action="store_true", help="Run headless (-batchmode -nographics)")
    ap.add_argument("--width", type=int, default=1280, help="Window width when not headless")
    ap.add_argument("--height", type=int, default=720, help="Window height when not headless")
    ap.add_argument("--auto-install-mod", action="store_true", help="Auto-download HKRLEnvMod.dll if missing")
    ap.add_argument("--download-model", action="store_true", help="Verify or download the model and exit")
    ap.add_argument("--preflight", action="store_true", help="Check files and protocol without starting the game")
    ap.add_argument("--output", type=Path, default=None, help="Optional JSON path to save episode results")
    args = ap.parse_args()

    if args.download_model:
        print(ensure_default_model(args.model))
        return
    game_root = discover_hollow_knight(args.game_root)
    results = run_episodes(
        game_root=game_root,
        model_bin=args.model,
        episodes=args.episodes,
        first_seed=args.seed,
        port=args.port,
        save_slot=args.save_slot,
        headless=args.headless,
        width=args.width,
        height=args.height,
        auto_install_mod=args.auto_install_mod,
        preflight=args.preflight,
    )
    if args.output is not None and not args.preflight:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[SAVED] {args.output}", flush=True)


if __name__ == "__main__":
    main()
