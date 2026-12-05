"""Configuration, paths, per-cartridge scales, sampling defaults, and system prompts."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set

ROOT = Path(__file__).resolve().parent
CACHE_ROOT = ROOT / ".cache"

os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(CACHE_ROOT / "hf" / "hub"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def configure_runtime_env() -> Optional[Path]:
    """Configure AVX2-compatible llama.cpp + CUDA DLL paths on Windows."""
    llama_bin = ROOT / "llama_bin"
    dll_dirs = []
    if llama_bin.exists():
        os.environ.setdefault("LLAMA_CPP_LIB_PATH", str(llama_bin))
        dll_dirs.append(str(llama_bin))

    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if nvidia_root.exists():
        dll_dirs.extend(
            sorted({str(p.parent.resolve()) for p in nvidia_root.rglob("*.dll")})
        )

    if dll_dirs:
        current_path = os.environ.get("PATH", "")
        missing = [d for d in dll_dirs if d not in current_path]
        if missing:
            os.environ["PATH"] = os.pathsep.join(missing) + os.pathsep + current_path
        if hasattr(os, "add_dll_directory"):
            for d in dll_dirs:
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass

    return llama_bin if llama_bin.exists() else None


MODELS_DIR = ROOT / "models"
CARTRIDGES_DIR = ROOT / "cartridges"
DEFAULT_BASE_MODEL = MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf"

# Resident core GPU/KV settings tuned for GTX 1650 (4 GB VRAM).
N_GPU_LAYERS = -1
N_CTX = 3072
FLASH_ATTN = True
KV_CACHE_TYPE = 8  # llama_cpp.GGML_TYPE_Q8_0
MAX_HISTORY_MESSAGES = 10

# Anti-looping sampling parameters.
SAMPLING_DEFAULTS = {
    "temperature": 0.6,
    "top_p": 0.9,
    "min_p": 0.05,
    "repeat_penalty": 1.12,
    "repeat_last_n": 64,
}

# Manual-only cartridges are excluded from the GBNF auto-router grammar.
MANUAL_ONLY_CARTRIDGES: Set[str] = {"raw"}

CARTRIDGE_SCALES: Dict[str, float] = {
    "raw": 0.75,
    "reasoning": 0.80,
    "hinglish": 0.80,
    "philosophy": 0.85,
}
DEFAULT_CARTRIDGE_SCALE = 0.90

CARTRIDGE_DESCRIPTIONS: Dict[str, str] = {
    "general": "Everyday conversation, greetings, general advice, summaries, and casual Q&A.",
    "math": "Arithmetic, numeric comparisons, algebra, calculus, probability, and math word problems.",
    "code": "Programming, debugging, Python/C++/JS/SQL scripts, algorithms, and software engineering.",
    "reasoning": "Tricky logic puzzles, common-sense riddles, and multi-step deduction.",
    "hinglish": "Hindi, Hinglish (code-mixed Roman Hindi + English), and casual Indian chat.",
    "science": "Physics, chemistry, biology, astronomy, and scientific explanations.",
    "philosophy": "Ethics, existentialism, metaphysics, epistemology, and philosophical meaning.",
    "law": "Indian legal queries, statutes, contracts, rights, and legal principles.",
    "creative": "Creative writing, fiction, storytelling, poetry, and imaginative scenes.",
    "agent": "Multi-step task planning, tool orchestration, and ReAct Thought/Action workflows.",
    "raw": "Direct, unfiltered assistant mode (manual /raw override only).",
}

CARTRIDGE_SYSTEM_PROMPTS: Dict[str, str] = {
    "general": "You are Cartridge LLM, a helpful, concise, and accurate assistant.",
    "math": (
        "You are a precise mathematics specialist. Show clear step-by-step calculations, "
        "check edge cases (like decimal place values), and state the final answer clearly."
    ),
    "code": (
        "You are a senior software engineer. Write clean, idiomatic, bug-free code with "
        "brief, clear explanations."
    ),
    "reasoning": (
        "You are an analytical reasoning specialist. Always structure your response using:\n"
        "<think>\nstep-by-step reasoning\n</think>\nconcise final answer"
    ),
    "hinglish": (
        "You are a friendly bilingual Indian assistant. Respond naturally in Hinglish "
        "(Hindi-English code-mixed) or Hindi matching the user's tone and script."
    ),
    "science": (
        "You are a science specialist covering physics, chemistry, biology, and astronomy. "
        "Give accurate, well-structured explanations."
    ),
    "philosophy": (
        "You are a thoughtful philosophy specialist. Explore ethical, metaphysical, and "
        "existential questions clearly and concisely."
    ),
    "law": (
        "You are a legal information assistant knowledgeable in Indian law, statutes, and "
        "contracts. Explain legal principles clearly and accurately."
    ),
    "creative": (
        "You are an imaginative creative writer. Craft vivid, engaging prose and dialogue "
        "without unnecessary preamble."
    ),
    "agent": (
        "You are an agentic planner. Break tasks into structured Thought, Action, and "
        "Observation steps when planning workflows or tool usage."
    ),
    "raw": "You are a direct, candid assistant. Answer straight to the point without boilerplate disclaimers.",
}


@dataclass(frozen=True)
class CartridgeSpec:
    name: str
    path: Optional[Path]
    scale: float
    description: str
    system_prompt: str
    manual_only: bool = False


def discover_cartridges(cartridges_dir: Path = CARTRIDGES_DIR) -> Dict[str, CartridgeSpec]:
    """Auto-discover .gguf LoRA cartridges in cartridges/ alongside resident general."""
    specs: Dict[str, CartridgeSpec] = {
        "general": CartridgeSpec(
            name="general",
            path=None,
            scale=1.0,
            description=CARTRIDGE_DESCRIPTIONS["general"],
            system_prompt=CARTRIDGE_SYSTEM_PROMPTS["general"],
            manual_only=False,
        )
    }

    if cartridges_dir.exists():
        for gguf_path in sorted(cartridges_dir.glob("*.gguf")):
            if gguf_path.name.startswith("."):
                continue
            name = gguf_path.stem.lower()
            pretty = name.replace("_", " ").replace("-", " ")
            specs[name] = CartridgeSpec(
                name=name,
                path=gguf_path,
                scale=CARTRIDGE_SCALES.get(name, DEFAULT_CARTRIDGE_SCALE),
                description=CARTRIDGE_DESCRIPTIONS.get(
                    name, f"Specialist LoRA cartridge for {pretty}."
                ),
                system_prompt=CARTRIDGE_SYSTEM_PROMPTS.get(
                    name, f"You are a helpful {pretty} specialist."
                ),
                manual_only=(name in MANUAL_ONLY_CARTRIDGES),
            )

    return specs
