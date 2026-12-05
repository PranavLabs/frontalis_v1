"""Download resident base GGUF and prepare LoRA cartridges for Cartridge LLM."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
CACHE_ROOT = ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(CACHE_ROOT / "hf" / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download, snapshot_download  # noqa: E402

MODELS_DIR = ROOT / "models"
ADAPTERS_DIR = ROOT / "adapters"
CARTRIDGES_DIR = ROOT / "cartridges"
CONVERTER_SCRIPT = ROOT / "llama.cpp" / "convert_lora_to_gguf.py"

BASE_MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
BASE_MODEL_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
EXPECTED_PEFT_BASE = "Qwen/Qwen2.5-3B-Instruct"

GGUF_ADAPTERS: Dict[str, str] = {
    "raw": "ggml-org/LoRA-Qwen2.5-3B-Instruct-abliterated-F16-GGUF",
}

PEFT_ADAPTERS: Dict[str, str] = {
    "hinglish": "DSMJ910/qwen2.5-3b-hinglish-lora",
    "code": "banty1614/codeforge-qwen-lora",
    "reasoning": "namanadep/qwen2.5-3b-instruct-reasoning-lora-bf16",
    "math": "nomadicsynth/Qwen2.5-3B-Instruct-Reasoning-gsm8k-lora-v1",
    "science": "sumanthota/qwen2.5-3b-mcq-arc-lora",
    "philosophy": "closestfriend/brie-v2-3b",
    "law": "GSMS-B/Indian-Legal-Qwen2.5-3B-Adapter",
    "creative": "ludocomito/qwen2.5-3b-tribe-dpo-lora",
    "agent": "mrehmanbee22/agenttune-qwen2.5-3b-react-lora",
}

STARTER_DOMAINS = ["raw", "hinglish", "code", "reasoning", "math"]
OBSOLETE_CARTRIDGES = ["indic.gguf"]


def ensure_dirs() -> None:
    for d in (MODELS_DIR, ADAPTERS_DIR, CARTRIDGES_DIR, CACHE_ROOT / "hf" / "hub"):
        d.mkdir(parents=True, exist_ok=True)


def cleanup_obsolete_cartridges() -> None:
    for filename in OBSOLETE_CARTRIDGES:
        path = CARTRIDGES_DIR / filename
        if path.exists():
            path.unlink()
            print(f"[cleanup] Removed obsolete cartridge: {path}")


def download_base_model(force: bool = False) -> Path:
    dest = MODELS_DIR / BASE_MODEL_FILE
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[base] Already present: {dest} ({dest.stat().st_size / (1024**3):.2f} GiB)")
        return dest

    print(f"[base] Downloading {BASE_MODEL_REPO}/{BASE_MODEL_FILE} -> {MODELS_DIR} ...")
    downloaded = Path(
        hf_hub_download(
            repo_id=BASE_MODEL_REPO,
            filename=BASE_MODEL_FILE,
            local_dir=str(MODELS_DIR),
        )
    )
    if downloaded.resolve() != dest.resolve():
        shutil.copy2(downloaded, dest)
    print(f"[base] Ready: {dest} ({dest.stat().st_size / (1024**3):.2f} GiB)")
    return dest


def pick_gguf_file(repo_id: str) -> str:
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id)
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    if not ggufs:
        raise FileNotFoundError(f"No .gguf file found in {repo_id}")
    f16s = [f for f in ggufs if "f16" in f.lower()]
    return f16s[0] if f16s else ggufs[0]


def fetch_gguf_cartridge(domain: str, repo_id: str, force: bool = False) -> bool:
    out_path = CARTRIDGES_DIR / f"{domain}.gguf"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        print(f"[{domain}] Cartridge already present: {out_path}")
        return True

    try:
        filename = pick_gguf_file(repo_id)
        print(f"[{domain}] Downloading prebuilt GGUF {repo_id}/{filename} ...")
        cached_path = Path(hf_hub_download(repo_id=repo_id, filename=filename))
        shutil.copy2(cached_path, out_path)
        print(f"[{domain}] Saved cartridge: {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB)")
        return True
    except Exception as exc:
        print(f"[{domain}] SKIP (GGUF download failed): {exc}")
        return False


def validate_peft_config_data(cfg: dict) -> Tuple[bool, str]:
    base_id = (cfg.get("base_model_name_or_path") or "").strip().rstrip("/")
    allowed_bases = {
        EXPECTED_PEFT_BASE.lower(),
        "unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit",
        "unsloth/qwen2.5-3b-instruct-bnb-4bit",
    }
    if base_id.lower() not in allowed_bases:
        return (
            False,
            f"base_model_name_or_path={base_id!r} != {EXPECTED_PEFT_BASE!r}",
        )

    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save:
        return False, f"modules_to_save is non-empty: {modules_to_save!r}"

    return True, "ok"


def validate_peft_config(adapter_dir: Path) -> Tuple[bool, str]:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        return False, f"missing {cfg_path.name}"

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid adapter_config.json: {exc}"

    ok, reason = validate_peft_config_data(cfg)
    if not ok:
        return False, reason

    has_weights = (adapter_dir / "adapter_model.safetensors").exists() or (
        adapter_dir / "adapter_model.bin"
    ).exists()
    if not has_weights:
        return False, "missing adapter_model.safetensors / adapter_model.bin"

    return True, "ok"


def fetch_and_convert_peft(domain: str, repo_id: str, force: bool = False) -> bool:
    out_path = CARTRIDGES_DIR / f"{domain}.gguf"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        print(f"[{domain}] Cartridge already present: {out_path}")
        return True

    if not CONVERTER_SCRIPT.exists():
        print(f"[{domain}] SKIP: converter script missing at {CONVERTER_SCRIPT}")
        return False

    try:
        api = HfApi()
        repo_files = api.list_repo_files(repo_id=repo_id)
        if "adapter_config.json" not in repo_files:
            print(f"[{domain}] SKIP (validation failed): missing adapter_config.json in {repo_id}")
            return False
        has_weights = "adapter_model.safetensors" in repo_files or "adapter_model.bin" in repo_files
        if not has_weights:
            print(f"[{domain}] SKIP (validation failed): missing adapter_model weights in {repo_id}")
            return False
        cfg_file = Path(hf_hub_download(repo_id=repo_id, filename="adapter_config.json"))
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        ok, reason = validate_peft_config_data(cfg)
        if not ok:
            print(f"[{domain}] SKIP (validation failed): {reason}")
            return False
    except Exception as exc:
        print(f"[{domain}] SKIP (pre-flight check failed): {exc}")
        return False

    adapter_dir = ADAPTERS_DIR / domain
    try:
        print(f"[{domain}] Downloading PEFT repo {repo_id} -> {adapter_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(adapter_dir),
            allow_patterns=[
                "adapter_config.json",
                "adapter_model.*",
                "tokenizer*",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
                "chat_template.jinja",
            ],
        )
    except Exception as exc:
        print(f"[{domain}] SKIP (PEFT download failed): {exc}")
        return False

    valid, reason = validate_peft_config(adapter_dir)
    if not valid:
        print(f"[{domain}] SKIP (validation failed): {reason}")
        return False

    tmp_out = CARTRIDGES_DIR / f".{domain}.gguf.tmp"
    if tmp_out.exists():
        tmp_out.unlink()

    cmd = [
        sys.executable,
        str(CONVERTER_SCRIPT),
        str(adapter_dir),
        "--outfile",
        str(tmp_out),
        "--outtype",
        "f16",
        "--base-model-id",
        EXPECTED_PEFT_BASE,
    ]
    print(f"[{domain}] Converting PEFT -> GGUF (f16) ...")
    try:
        proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
        if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            print(f"[{domain}] SKIP (conversion failed, rc={proc.returncode}):\n{err_tail}")
            if tmp_out.exists():
                tmp_out.unlink()
            return False
        tmp_out.replace(out_path)
        print(f"[{domain}] Saved cartridge: {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB)")
        return True
    except Exception as exc:
        if tmp_out.exists():
            tmp_out.unlink()
        print(f"[{domain}] SKIP (conversion error): {exc}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup Cartridge LLM base model and LoRA cartridges.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--starter",
        action="store_true",
        help="Download base model + starter subset (raw, hinglish, code, reasoning, math).",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Download base model + all configured domain cartridges (default).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download and re-convert existing files.")
    args = parser.parse_args()

    ensure_dirs()
    cleanup_obsolete_cartridges()
    download_base_model(force=args.force)

    if args.starter:
        domains: List[str] = list(STARTER_DOMAINS)
    else:
        domains = list(GGUF_ADAPTERS.keys()) + list(PEFT_ADAPTERS.keys())

    results: Dict[str, str] = {}
    for domain in domains:
        if domain in GGUF_ADAPTERS:
            ok = fetch_gguf_cartridge(domain, GGUF_ADAPTERS[domain], force=args.force)
        elif domain in PEFT_ADAPTERS:
            ok = fetch_and_convert_peft(domain, PEFT_ADAPTERS[domain], force=args.force)
        else:
            print(f"[{domain}] Unknown domain, skipping.")
            ok = False
        results[domain] = "READY" if ok else "SKIPPED"

    print("\n=== Cartridge Setup Summary ===")
    for domain, status in results.items():
        print(f"  {domain:12s} : {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
