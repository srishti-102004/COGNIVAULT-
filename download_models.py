#!/usr/bin/env python3
"""Install Cognivault's local models. This is the ONLY Cognivault code that may use the internet.

    python scripts/download_models.py                       # download the embedding model (needs internet once)
    python scripts/download_models.py --from-folder PATH    # install a model folder you copied (NO internet needed)
    python scripts/download_models.py --check               # prove the model loads with the network blocked

Models are saved under <vault_data>/models/<name with / replaced by __>.
The language model is managed by Ollama:  ollama pull llama3.2:3b
"""
from __future__ import annotations

import argparse
import shutil
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cognivault.core.config import AppPaths  # noqa: E402

DEFAULT_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
HF_URL = "https://huggingface.co/" + DEFAULT_EMBEDDING + "/tree/main"


def target_dir(paths: AppPaths, repo: str) -> Path:
    """Folder where the app looks for a model (must match SentenceTransformerEmbedder._resolve)."""
    return paths.models_dir / repo.replace("/", "__")


def is_online(host: str = "huggingface.co", port: int = 443, timeout: float = 4.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def missing_files(folder: Path) -> list[str]:
    """What a usable model folder must contain (kept deliberately small and checkable)."""
    missing: list[str] = []
    if not (folder / "config.json").is_file():
        missing.append("config.json")
    if not any((folder / n).is_file() for n in ("model.safetensors", "pytorch_model.bin")):
        missing.append("model.safetensors (or pytorch_model.bin)")
    if not any((folder / n).is_file() for n in ("tokenizer.json", "vocab.txt")):
        missing.append("tokenizer.json (or vocab.txt)")
    return missing


def offline_help(repo: str, paths: AppPaths) -> str:
    name = repo.split("/")[-1]
    return f"""
No internet connection, so the model was not downloaded.
Downloading the model is the one step that needs internet, and only once. Choose one:

  A) Connect to any network (Wi-Fi or a phone hotspot) and run this command again.

  B) No internet on this computer? Get the model folder on another device, copy it over, then install it:
       1. On a device with internet, open  {HF_URL}
          and download every file (or run: python scripts/download_models.py on that device and copy
          the folder  vault_data/models/{repo.replace('/', '__')} ).
       2. Copy the folder to this computer (USB drive, etc.), for example  D:\\{name}
       3. Run:  python scripts/download_models.py --from-folder D:\\{name}

  Then confirm it works offline:  python scripts/download_models.py --check
  (Until a model is installed, keyword search still works; set the backend in Settings if needed.)
"""


def install_from_folder(src: Path, repo: str, paths: AppPaths) -> int:
    src = src.expanduser()
    if not src.is_dir():
        print(f"Folder not found: {src}")
        return 1
    miss = missing_files(src)
    if miss:
        print(f"Cannot install from {src}.\nMissing: " + ", ".join(miss))
        print("Make sure you downloaded ALL files of the model, including the sub-folders (for example 1_Pooling).")
        return 1
    dest = target_dir(paths, repo)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    note = ""
    if not (dest / "modules.json").is_file():
        note = "\nNote: modules.json is missing; a sentence-transformers model normally includes it. If --check fails, copy the complete folder."
    print(f"Installed {repo} -> {dest}{note}\nNext: python scripts/download_models.py --check")
    return 0


def check(repo: str, paths: AppPaths) -> int:
    """Load the model strictly from disk with the network blocked, and embed one sentence."""
    dest = target_dir(paths, repo)
    if not dest.is_dir() or missing_files(dest):
        print(f"NOT INSTALLED: no usable model at {dest}")
        print("Install it with:  python scripts/download_models.py   (needs internet once)")
        print("or:               python scripts/download_models.py --from-folder PATH")
        return 1
    from cognivault.core import netguard
    from cognivault.core.embeddings import SentenceTransformerEmbedder
    from cognivault.core.errors import ModelUnavailable

    was_on = netguard.is_enabled()
    netguard.enable()
    try:
        vec = SentenceTransformerEmbedder(repo, paths.models_dir).embed_query("offline check")
        attempts = netguard.blocked_attempts()
    except ModelUnavailable as exc:
        print(f"FAILED to load the model from disk: {exc}")
        return 1
    finally:
        if not was_on:
            netguard.disable()
    if attempts:
        print(f"FAILED: the model tried to use the network: {attempts}")
        return 1
    print(f"OK: {repo} loaded from disk with the network blocked (vector size {len(vec)}). Cognivault can run offline.")
    return 0


def download(repos: list[str], paths: AppPaths) -> int:
    if not is_online():
        print(offline_help(repos[0], paths))
        return 2
    import os
    os.environ["HF_HUB_OFFLINE"] = "0"  # this script is the one place downloading is allowed
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    from huggingface_hub import snapshot_download

    for repo in repos:
        target = target_dir(paths, repo)
        print(f"Downloading {repo} -> {target}")
        try:
            snapshot_download(repo_id=repo, local_dir=target)
        except Exception as exc:  # DNS, proxy, disk, hub errors
            first = (str(exc).splitlines() or [""])[0]
            print(f"\nDownload failed: {type(exc).__name__}: {first}")
            print(offline_help(repo, paths))
            return 1
    print("Done. Now run:  python scripts/download_models.py --check   (confirms it works offline)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", default=DEFAULT_EMBEDDING, help="embedding model id (default: %(default)s)")
    ap.add_argument("--reranker", default=None, help="optional cross-encoder reranker model id")
    ap.add_argument("--from-folder", metavar="PATH", help="install the embedding model from a folder you copied (no internet)")
    ap.add_argument("--check", action="store_true", help="verify the embedding model works offline; downloads nothing")
    args = ap.parse_args()
    paths = AppPaths.default().ensure()

    if args.check:
        return check(args.embedding, paths)
    if args.from_folder:
        return install_from_folder(Path(args.from_folder), args.embedding, paths)
    return download([r for r in (args.embedding, args.reranker) if r], paths)


if __name__ == "__main__":
    raise SystemExit(main())
