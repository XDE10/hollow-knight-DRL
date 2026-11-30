#!/usr/bin/env python3
"""One-command HKRLEnvMod installer for Hollow Knight (Windows & Linux).

Auto-discovers Steam's Hollow Knight installation across any drive via the
Windows Registry + Steam libraryfolders.vdf (or Linux Steam paths), downloads
the prebuilt HKRLEnvMod.dll from GitHub Releases with SHA-256 verification,
and installs it into hollow_knight_Data/Managed/Mods/HKRLEnvMod/.

Usage:
    python scripts/install_mod.py
    python scripts/install_mod.py --game-root "/path/to/Hollow Knight"
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import urllib.request
import zipfile

MOD_RELEASE_URL = os.environ.get(
    "HKRL_MOD_URL",
    "https://github.com/XDE10/hollow-knight-DRL/releases/download/"
    "v1.0.0-sisters-champion/HKRLEnvMod-0.8.1.dll",
)
MOD_RELEASE_SHA256 = "cc7591e8e63d9f446c5033fe79e4cac21875805484752d434d1488550de4456e"
FLATBUFFERS_VERSION = "23.5.26"
FLATBUFFERS_DLL = "Google.FlatBuffers.dll"
FLATBUFFERS_PACKAGE_URL = (
    "https://api.nuget.org/v3-flatcontainer/google.flatbuffers/"
    f"{FLATBUFFERS_VERSION}/google.flatbuffers.{FLATBUFFERS_VERSION}.nupkg"
)
FLATBUFFERS_PACKAGE_SHA256 = "2a94bdd6dd8e865ccaeb27e162d5be9cb76b32438a1f33dc80fe72ace4329efa"
FLATBUFFERS_DLL_SHA256 = "3ea40d2a8b0e6fbc442656d9b573c57854ae5029889987c249e3e29610b281fe"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(url: str, dest: Path, expected_sha256: str) -> None:
    """Download into a private file and publish only after verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 180
    with tempfile.TemporaryDirectory(prefix=".hkrl-download-", dir=dest.parent) as work:
        tmp = Path(work) / dest.name
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=15) as response, tmp.open("wb") as handle:
            while chunk := response.read1(1024 * 1024):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Download exceeded its time limit: {url}")
                digest.update(chunk)
                handle.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {url}: {digest.hexdigest()} != {expected_sha256}"
            )
        tmp.replace(dest)


def parse_steam_library_paths(vdf_path: Path) -> list[Path]:
    """Parse Steam's libraryfolders.vdf and return all Steam library root directories."""
    if not vdf_path.is_file():
        return []
    text = vdf_path.read_text(encoding="utf-8", errors="ignore")
    roots: list[Path] = []
    for match in re.finditer(r'"path"\s+"([^"]+)"', text):
        raw = match.group(1).replace("\\\\", "\\")
        p = Path(raw)
        if p not in roots:
            roots.append(p)
    return roots


def _windows_steam_roots() -> list[Path]:
    roots: list[Path] = []
    if os.name != "nt":
        return roots
    try:
        import winreg  # type: ignore[import-not-found]

        queries = [
            (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
        ]
        for hive, subkey, value_name in queries:
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, value_name)
                    if isinstance(val, str) and val.strip():
                        p = Path(val.strip())
                        if p not in roots:
                            roots.append(p)
            except OSError:
                continue
    except Exception:
        pass
    return roots


def _has_game_exe(path: Path) -> bool:
    return (path / "hollow_knight.exe").is_file() or (path / "hollow_knight.x86_64").is_file()


def discover_hollow_knight(explicit: Path | None = None) -> Path:
    """Locate Hollow Knight installation across any drive without hardcoded paths."""
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not _has_game_exe(resolved):
            raise FileNotFoundError(f"Hollow Knight executable not found in: {resolved}")
        return resolved

    env_root = os.environ.get("HKRL_GAME_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).expanduser().resolve()
        if _has_game_exe(cand):
            return cand

    steam_roots: list[Path] = []
    steam_roots.extend(_windows_steam_roots())
    steam_roots.extend(
        [
            Path.home() / ".local/share/Steam",
            Path.home() / ".steam/steam",
            Path.home() / "Library/Application Support/Steam",
        ]
    )

    library_roots: list[Path] = []
    for sr in steam_roots:
        if sr.is_dir():
            if sr not in library_roots:
                library_roots.append(sr)
            for lib in parse_steam_library_paths(sr / "steamapps/libraryfolders.vdf"):
                if lib not in library_roots:
                    library_roots.append(lib)

    for lib in library_roots:
        game = lib / "steamapps/common/Hollow Knight"
        if _has_game_exe(game):
            return game.resolve()

    raise FileNotFoundError(
        "Could not auto-detect Hollow Knight via Steam. "
        "Please pass --game-root \"/path/to/Hollow Knight\" or set HKRL_GAME_ROOT."
    )


def find_save_dir(explicit: Path | None = None, *, use_override: bool = True) -> Path | None:
    """Locate Hollow Knight's OS-standard save directory without hardcoded user paths."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_dir = os.environ.get("HKRL_SAVE_DIR", "").strip()
    if use_override and env_dir:
        return Path(env_dir).expanduser().resolve()

    candidates: list[Path] = []
    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE", "").strip()
        base = Path(userprofile) if userprofile else Path.home()
        candidates.append(base / "AppData/LocalLow/Team Cherry/Hollow Knight")
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg:
            candidates.append(Path(xdg) / "unity3d/Team Cherry/Hollow Knight")
        candidates.append(Path.home() / ".config/unity3d/Team Cherry/Hollow Knight")
        candidates.append(
            Path.home() / "Library/Application Support/unity.Team Cherry.Hollow Knight"
        )

    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _parse_slot(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        val = int(raw.strip())
    except ValueError:
        return None
    return val if 1 <= val <= 4 else None


def discover_save_slot(
    explicit: int | None = None,
    runtime_conf: dict[str, str] | None = None,
    save_dir: Path | None = None,
    *,
    use_save_dir_override: bool = True,
) -> tuple[int, list[int]]:
    """Use a configured slot or the single nonempty save found on disk."""
    sdir = find_save_dir(save_dir, use_override=use_save_dir_override)
    existing = [] if sdir is None else [
        slot for slot in range(1, 5)
        if (path := sdir / f"user{slot}.dat").is_file() and path.stat().st_size > 0
    ]
    selected = explicit
    if selected is None:
        raw = os.environ.get("HKRL_SAVE_SLOT") or (runtime_conf or {}).get("HKRL_SAVE_SLOT")
        selected = _parse_slot(raw)
        if raw and selected is None:
            raise ValueError("HKRL_SAVE_SLOT must be an integer from 1 to 4.")
    if not existing:
        raise FileNotFoundError(
            f"No Hollow Knight save files found in {sdir or 'the standard save directories'}. "
            "Open Hollow Knight and prepare a save with Sisters of Battle unlocked."
        )
    if selected is not None:
        if selected not in existing:
            raise FileNotFoundError(f"Save slot {selected} is missing in {sdir}. Existing: {existing}.")
        return selected, existing
    if len(existing) != 1:
        raise ValueError(
            f"Multiple Hollow Knight saves found in {sdir}: {existing}. "
            "Pass --save-slot N for the save that has Sisters of Battle unlocked."
        )
    return existing[0], existing


def resolve_port(
    explicit: int | None = None,
    runtime_conf: dict[str, str] | None = None,
    default: int = 5555,
) -> int:
    """Resolve HKRLEnvMod TCP port: explicit CLI -> HKRL_PORT env -> runtime.conf -> default."""
    if explicit is not None and 1 <= explicit <= 65535:
        return int(explicit)
    for raw in (
        os.environ.get("HKRL_PORT"),
        runtime_conf.get("HKRL_PORT") if runtime_conf else None,
    ):
        if raw:
            try:
                val = int(raw.strip())
                if 1 <= val <= 65535:
                    return val
            except ValueError:
                pass
    return default


def mod_install_path(game_root: Path) -> Path:
    managed = game_root / "hollow_knight_Data/Managed"
    if not (managed / "MMHOOK_Assembly-CSharp.dll").is_file():
        raise FileNotFoundError(
            f"Modding API is missing in {managed}. Install it with Lumafly first "
            "(see docs/setup_guide.md)."
        )
    return managed / "Mods/HKRLEnvMod/HKRLEnvMod.dll"


def require_installed_mod(game_root: Path) -> Path:
    dll = mod_install_path(game_root)
    runtime = dll.with_name(FLATBUFFERS_DLL)
    if not dll.is_file() or not runtime.is_file() or sha256_file(runtime) != FLATBUFFERS_DLL_SHA256:
        raise FileNotFoundError(
            f"HKRL Mod or its FlatBuffers runtime is missing or incomplete in {dll.parent}. "
            "Run python scripts/install_mod.py first."
        )
    return dll


def install_mod(game_root: Path, *, local_dll: Path | None = None, force: bool = False) -> Path:
    dst = mod_install_path(game_root)
    runtime = dst.with_name(FLATBUFFERS_DLL)
    if local_dll is not None and not local_dll.is_file():
        raise FileNotFoundError(f"Local HKRLEnvMod.dll does not exist: {local_dll}")
    expected_mod = sha256_file(local_dll) if local_dll is not None else MOD_RELEASE_SHA256
    mod_ok = dst.is_file() and sha256_file(dst) == expected_mod
    runtime_ok = runtime.is_file() and sha256_file(runtime) == FLATBUFFERS_DLL_SHA256
    if not force and mod_ok and runtime_ok:
        print(f"[HKRL] HKRLEnvMod.dll is already up to date at {dst}", flush=True)
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hkrl-install-", dir=dst.parent) as work:
        staged_mod = Path(work) / dst.name
        staged_runtime = Path(work) / runtime.name
        if force or not mod_ok:
            if local_dll is None:
                download_verified(MOD_RELEASE_URL, staged_mod, expected_mod)
            else:
                shutil.copyfile(local_dll, staged_mod)
                if sha256_file(staged_mod) != expected_mod:
                    raise RuntimeError(f"Local Mod changed during installation: {local_dll}")
        if not runtime_ok:
            sidecar = local_dll.with_name(FLATBUFFERS_DLL) if local_dll is not None else None
            if sidecar is not None and sidecar.is_file():
                shutil.copyfile(sidecar, staged_runtime)
            else:
                package = Path(work) / "flatbuffers.nupkg"
                download_verified(FLATBUFFERS_PACKAGE_URL, package, FLATBUFFERS_PACKAGE_SHA256)
                with zipfile.ZipFile(package) as archive:
                    staged_runtime.write_bytes(archive.read(f"lib/net46/{FLATBUFFERS_DLL}"))
            if sha256_file(staged_runtime) != FLATBUFFERS_DLL_SHA256:
                raise RuntimeError("SHA-256 mismatch for Google.FlatBuffers.dll")
            staged_runtime.replace(runtime)
        if staged_mod.is_file():
            staged_mod.replace(dst)
    print(f"[HKRL] Installed HKRLEnvMod and FlatBuffers -> {dst.parent}", flush=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Install prebuilt HKRLEnvMod.dll into Hollow Knight.")
    ap.add_argument("--game-root", type=Path, default=None, help="Path to Hollow Knight directory (auto-detected if omitted)")
    ap.add_argument("--dll", type=Path, default=None, help="Optional local HKRLEnvMod.dll path instead of downloading")
    ap.add_argument("--force", action="store_true", help="Overwrite existing HKRLEnvMod.dll even if hash matches")
    args = ap.parse_args()

    game_root = discover_hollow_knight(args.game_root)
    print(f"[HKRL] Detected Hollow Knight at: {game_root}", flush=True)
    install_mod(game_root, local_dll=args.dll, force=args.force)


if __name__ == "__main__":
    main()
