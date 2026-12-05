"""Pure domain GBNF router, query rewriter, sufficiency judge, and slash-command parser."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import llama_cpp

from config import CartridgeSpec


@dataclass(frozen=True)
class RouteResult:
    target: str
    route_ms: float
    reason: str


def parse_slash_override(
    raw_text: str,
    available_domains: Set[str],
) -> Tuple[Optional[str], str]:
    """Find a standalone /domain tag anywhere in the prompt and strip it."""
    text = raw_text.strip()
    if not text or not available_domains:
        return None, text

    domain_alt = "|".join(
        re.escape(d) for d in sorted(available_domains, key=len, reverse=True)
    )
    pattern = re.compile(rf"(?<!\S)/({domain_alt})(?!\S)", re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if not matches:
        return None, text

    forced = matches[-1].group(1).lower()
    cleaned = pattern.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return forced, cleaned


class LLMRouter:
    """Zero-shot GBNF grammar-constrained pure domain router + search helpers."""

    def __init__(self, llm: llama_cpp.Llama, specs: Dict[str, CartridgeSpec]) -> None:
        self.llm = llm
        self.specs = specs
        # Pure physical cartridge domains only (never includes "search"; excludes manual-only "raw").
        self.auto_domains: List[str] = ["general"] + sorted(
            name
            for name, spec in specs.items()
            if name != "general" and not spec.manual_only
        )
        grammar_expr = " | ".join(f'"{name}"' for name in self.auto_domains)
        self.grammar = llama_cpp.LlamaGrammar.from_string(
            f"root ::= {grammar_expr}", verbose=False
        )
        self.sufficiency_grammar = llama_cpp.LlamaGrammar.from_string(
            'root ::= "sufficient" | "deep_research"', verbose=False
        )

        choices = ", ".join(self.auto_domains)
        self.system_prompt = (
            f"Classify the user's message into ONE domain from: {choices}.\n"
            "Evaluate the message independently on its true subject:\n"
            "- code: programming, C++, Python, algorithms, data structures.\n"
            "- hinglish: Hindi, Hinglish ('hindi me samjhao', 'hinglish mein'), Devanagari.\n"
            "- math: pure arithmetic, decimals, algebra, speed/distance word problems.\n"
            "- science: physics, chemistry, biology, stoichiometry, thermodynamics.\n"
            "- law: Indian law, BNS, IPC, legal definitions, contracts.\n"
            "- philosophy: philosophy, Bhagavad Gita, Stoicism, ethics.\n"
            "- reasoning: logic riddles or cognitive trick puzzles.\n"
            "- general: general knowledge, news, weather, prices, URLs, open questions.\n"
            "Keep Active ONLY for vague continuations ('explain deeply', 'more details', 'try again')."
        )

    def _format_recent_history(self, history: List[Dict[str, str]]) -> str:
        recent = history[-4:]  # Last 2 conversation turns.
        if not recent:
            return "(none)"
        lines = []
        for msg in recent:
            role = msg.get("role", "user")
            content = " ".join(msg.get("content", "").split())
            if len(content) > 120:
                content = content[:117] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def route(
        self,
        user_prompt: str,
        active_domain: str,
        history: List[Dict[str, str]],
    ) -> RouteResult:
        """Classify intent strictly into a physical cartridge domain."""
        t0 = time.perf_counter()
        active_label = active_domain if active_domain in self.auto_domains else "general"
        history_block = self._format_recent_history(history)
        router_user = (
            f"Active: {active_label}\n"
            f"Recent:\n{history_block}\n"
            f"Message: {user_prompt}\n"
            "Domain:"
        )

        try:
            resp = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": router_user},
                ],
                temperature=0.0,
                max_tokens=4,
                grammar=self.grammar,
                stream=False,
            )
            raw_choice = (resp["choices"][0]["message"].get("content") or "").strip().lower()
            route_ms = (time.perf_counter() - t0) * 1000.0
            if raw_choice in self.auto_domains:
                reason = (
                    f"keep ({active_label})"
                    if raw_choice == active_domain
                    else f"llm-routed -> {raw_choice}"
                )
                return RouteResult(target=raw_choice, route_ms=route_ms, reason=reason)
            return RouteResult(
                target="general",
                route_ms=route_ms,
                reason=f"fallback (invalid choice {raw_choice!r})",
            )
        except Exception as exc:
            route_ms = (time.perf_counter() - t0) * 1000.0
            return RouteResult(
                target="general",
                route_ms=route_ms,
                reason=f"fallback (router error: {exc})",
            )

    def rewrite_search_query(
        self,
        user_prompt: str,
        history: List[Dict[str, str]],
    ) -> str:
        """Rewrite a follow-up or pronoun-containing query into a standalone search query."""
        history_block = self._format_recent_history(history)
        try:
            resp = self.llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the follow-up into a concise standalone web search query "
                            "using the recent conversation. Output ONLY the search query."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Recent:\n{history_block}\nFollow-up: {user_prompt}\nQuery:",
                    },
                ],
                temperature=0.0,
                max_tokens=24,
                stream=False,
            )
            rewritten = (resp["choices"][0]["message"].get("content") or "").strip().strip('"\'')
            rewritten = " ".join(rewritten.split())
            if rewritten and len(rewritten) >= 3:
                return rewritten
        except Exception:
            pass
        return user_prompt

    def check_search_sufficiency(self, query: str, tier1_snippets: str) -> str:
        """1-token GBNF check deciding whether Tier-1 snippets suffice or deep_research is needed."""
        snippet_preview = tier1_snippets[:1200]
        try:
            resp = self.llm.create_chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Decide if the search snippets already contain enough concrete facts "
                            "to completely answer the user's question ('sufficient'), or if full "
                            "articles must be read ('deep_research'). Output ONLY one label."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {query}\n\nSnippets:\n{snippet_preview}\n\nVerdict:",
                    },
                ],
                temperature=0.0,
                max_tokens=3,
                grammar=self.sufficiency_grammar,
                stream=False,
            )
            verdict = (resp["choices"][0]["message"].get("content") or "").strip().lower()
            if verdict in ("sufficient", "deep_research"):
                return verdict
        except Exception:
            pass
        return "sufficient"
