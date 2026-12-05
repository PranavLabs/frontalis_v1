"""Automated 12-prompt benchmark runner for Cartridge LLM (saves after every turn)."""

from __future__ import annotations

import platform
import subprocess
import threading
import time
from typing import Any, Dict, List, Tuple

from config import N_CTX, ROOT
from engine import DynamicCartridgeEngine, format_telemetry

REPORT_PATH = ROOT / "benchmark_report.md"

BENCHMARK_PROMPTS: List[str] = [
    "What is the latest news about Scale AI layoffs and Meta's investment? Give full details with sources.",
    "What is the current spot price of Bitcoin (BTC) in USD right now?",
    "What is the current weather in Jalandhar, Punjab?",
    "Compare its current temperature with Chemnitz, Germany right now.",
    "Read https://wandlify.com/ and summarize its main features and supported file formats.",
    "Which is greater: 14.095 or 14.12? Also, if a train covers 240 km at 60 km/h and returns the same distance at 40 km/h, what is its exact average speed for the entire round trip?",
    "Write a complete, clean C++17 implementation of an LRU Cache supporting O(1) get and put operations using std::list and std::unordered_map.",
    "Bhai ab is LRU Cache ke logic ko simple Hinglish mein samjha de ki doubly linked list aur hash map saath mein kyun use karte hain.",
    "A bat and a ball cost ₹110 in total. The bat costs ₹100 more than the ball. How much does the ball cost? Explain why people get tricked.",
    "You react 8 grams of hydrogen gas (H2) with 32 grams of oxygen gas (O2) to form water (H2O). Which reactant is limiting, how many grams of water are produced, and how many grams of excess reactant remain?",
    "Compare the concept of Nishkama Karma in the Shrimad Bhagavad Gita with Stoic dichotomy of control (Epictetus) in 4 concise points.",
    "Under India's Bharatiya Nyaya Sanhita (BNS) 2023, what is the difference between culpable homicide and murder, and which sections define them?",
]


def query_nvidia_smi() -> Tuple[int, int]:
    """Return (memory_used_mib, gpu_util_pct) from nvidia-smi."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    first_line = out.strip().splitlines()[0]
    mem_str, util_str = [p.strip() for p in first_line.split(",")[:2]]
    return int(mem_str), int(util_str)


class GPUMonitor:
    """Background nvidia-smi poller for peak VRAM and GPU utilization."""

    def __init__(self, interval_sec: float = 0.5) -> None:
        self.interval_sec = interval_sec
        self.samples: List[Tuple[int, int]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(query_nvidia_smi())
            except Exception:
                pass
            self._stop.wait(self.interval_sec)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)


def write_report(
    records: List[Dict[str, Any]],
    validated: List[str],
    quarantined: Dict[str, str],
    baseline_vram: int,
    after_init_vram: int,
    init_ms: float,
    samples: List[Tuple[int, int]],
) -> Tuple[int, int]:
    all_vrams = [s[0] for s in samples] or [after_init_vram]
    all_utils = [s[1] for s in samples]
    peak_vram = max(all_vrams)
    peak_util = max(all_utils) if all_utils else 0
    avg_util = (sum(all_utils) / len(all_utils)) if all_utils else 0.0

    lines: List[str] = [
        "# Cartridge LLM — 12-Prompt End-to-End Benchmark Report",
        "",
        "## System & Runtime Summary",
        f"- **OS:** {platform.platform()}",
        "- **Base Model:** `Qwen/Qwen2.5-3B-Instruct` (`qwen2.5-3b-instruct-q4_k_m.gguf`)",
        f"- **Context Budget (`n_ctx`):** `{N_CTX}` (`flash_attn=True`, `q8_0` KV cache)",
        f"- **Engine Startup & Cartridge Validation Time:** `{init_ms:.1f} ms`",
        f"- **Validated Cartridges ({len(validated)}):** {', '.join(f'`{c}`' for c in validated)}",
        f"- **Quarantined Cartridges ({len(quarantined)}):** "
        + (", ".join(f"`{k}` ({v})" for k, v in quarantined.items()) if quarantined else "None"),
        f"- **Progress:** `{len(records)} / {len(BENCHMARK_PROMPTS)}` prompts completed",
        f"- **Baseline VRAM:** `{baseline_vram} MiB` | **After Init VRAM:** `{after_init_vram} MiB` | **Peak VRAM:** `{peak_vram} MiB`",
        f"- **GPU Utilization (`nvidia-smi`):** Peak `{peak_util}%`, Mean `{avg_util:.1f}%` ({len(samples)} samples)",
        "",
        "## Latency & Routing Summary",
        "",
        "| Turn | Cartridge | Route (ms) | Search Mode | Articles | Chars (raw->used) | Search (ms) | SSD Swap (ms) | Total (ms) | VRAM (MiB) |",
        "|---:|---|---:|---|---:|---|---:|---:|---:|---:|",
    ]

    for rec in records:
        t = rec["telemetry"]
        lines.append(
            f"| {rec['turn']} | `{t.cartridge}` | {t.route_ms:.1f} | `{t.search_mode}` | "
            f"{t.articles_read} | {t.raw_chars}->{t.used_chars} | {t.search_ms:.1f} | "
            f"{t.swap_ms:.1f} | {rec['total_ms']:.1f} | {rec['vram_mib']} |"
        )

    lines.extend(["", "## Detailed Turn-by-Turn Transcript", ""])
    for rec in records:
        t = rec["telemetry"]
        lines.append(f"### Turn {rec['turn']} — `{t.cartridge}`")
        lines.append(f"- **Prompt:** {rec['prompt']}")
        if t.resolved_query:
            lines.append(f"- **Resolved Search Query:** `{t.resolved_query}`")
        lines.append(
            f"- **Telemetry:** `{rec['telemetry_line']}` "
            f"(reason: `{t.reason}`, total: `{rec['total_ms']:.1f} ms`, VRAM: `{rec['vram_mib']} MiB`)"
        )
        lines.append("")
        lines.append("**Response:**")
        lines.append("")
        lines.append(rec["reply"])
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return peak_vram, peak_util


def main() -> int:
    baseline_vram, _ = query_nvidia_smi()
    monitor = GPUMonitor(interval_sec=0.5)
    monitor.start()

    t_init0 = time.perf_counter()
    engine = DynamicCartridgeEngine(verbose=False, validate_cartridges=True)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    after_init_vram, _ = query_nvidia_smi()

    validated = list(engine.specs.keys())
    quarantined = dict(engine.quarantined)
    records: List[Dict[str, Any]] = []

    try:
        for idx, prompt in enumerate(BENCHMARK_PROMPTS, 1):
            t0 = time.perf_counter()
            telemetry, stream = engine.stream_turn(prompt, max_tokens=512)
            reply = "".join(stream).strip()
            total_ms = (time.perf_counter() - t0) * 1000.0
            turn_vram, turn_util = query_nvidia_smi()
            telem_line = format_telemetry(telemetry)

            print(
                f"[{idx:02d}/12] {telem_line} | total={total_ms:.1f} ms | VRAM={turn_vram} MiB",
                flush=True,
            )
            records.append(
                {
                    "turn": idx,
                    "prompt": prompt,
                    "telemetry": telemetry,
                    "telemetry_line": telem_line,
                    "reply": reply,
                    "total_ms": total_ms,
                    "vram_mib": turn_vram,
                    "gpu_util": turn_util,
                }
            )
            write_report(
                records=records,
                validated=validated,
                quarantined=quarantined,
                baseline_vram=baseline_vram,
                after_init_vram=after_init_vram,
                init_ms=init_ms,
                samples=list(monitor.samples),
            )
    finally:
        engine.close()
        monitor.stop()

    peak_vram, peak_util = write_report(
        records=records,
        validated=validated,
        quarantined=quarantined,
        baseline_vram=baseline_vram,
        after_init_vram=after_init_vram,
        init_ms=init_ms,
        samples=list(monitor.samples),
    )
    print(f"\nSaved benchmark report to: {REPORT_PATH}")
    print(f"Peak VRAM: {peak_vram} MiB | Peak GPU Util: {peak_util}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
