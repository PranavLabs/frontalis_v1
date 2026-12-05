"""Cartridge LLM Engine: Validated LoRA swapping, Stage-1 domain routing, Stage-2 tiered search."""

import argparse
import ctypes
import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from config import (
    CARTRIDGES_DIR,
    DEFAULT_BASE_MODEL,
    FLASH_ATTN,
    KV_CACHE_TYPE,
    MAX_HISTORY_MESSAGES,
    N_CTX,
    N_GPU_LAYERS,
    SAMPLING_DEFAULTS,
    CartridgeSpec,
    configure_runtime_env,
    discover_cartridges,
)

_LLAMA_BIN_DIR = configure_runtime_env()

import llama_cpp  # noqa: E402

if _LLAMA_BIN_DIR is not None:
    _ggml_dll = _LLAMA_BIN_DIR / "ggml.dll"
    if _ggml_dll.exists():
        _ggml = ctypes.CDLL(str(_ggml_dll))
        _ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        _ggml.ggml_backend_load_all_from_path(str(_LLAMA_BIN_DIR).encode("utf-8"))

from router import LLMRouter, parse_slash_override  # noqa: E402
from tools import (  # noqa: E402
    extract_urls_from_last_assistant,
    is_followup_url_request,
    needs_query_rewrite,
    run_tier1_search,
    run_tier2_deep_research,
    select_followup_urls,
    should_skip_search,
)


@dataclass(frozen=True)
class TurnTelemetry:
    cartridge: str
    route_ms: float
    search_mode: str
    articles_read: int
    raw_chars: int
    used_chars: int
    search_ms: float
    swap_ms: float
    swapped: bool
    reason: str
    resolved_query: Optional[str] = None


def format_telemetry(t: TurnTelemetry) -> str:
    return (
        f"[{t.cartridge} | Route {t.route_ms:.1f} ms | "
        f"Search {t.search_mode} ({t.articles_read} articles, {t.raw_chars}->{t.used_chars} chars, {t.search_ms:.1f} ms) | "
        f"SSD Swap {t.swap_ms:.1f} ms]"
    )


class DynamicCartridgeEngine:
    """Resident Qwen2.5-3B core with validated LoRA swapping and 2-stage routing + retrieval."""

    def __init__(
        self,
        model_path: Path = DEFAULT_BASE_MODEL,
        cartridges_dir: Path = CARTRIDGES_DIR,
        verbose: bool = False,
        validate_cartridges: bool = True,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Base model not found at {model_path}. Run setup_cartridges.py first."
            )
        if not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("llama_cpp reports GPU offload is unavailable.")

        self.llm = llama_cpp.Llama(
            model_path=str(model_path),
            n_gpu_layers=N_GPU_LAYERS,
            n_ctx=N_CTX,
            flash_attn=FLASH_ATTN,
            type_k=KV_CACHE_TYPE,
            type_v=KV_CACHE_TYPE,
            last_n_tokens_size=SAMPLING_DEFAULTS["repeat_last_n"],
            verbose=verbose,
        )

        discovered = discover_cartridges(cartridges_dir)
        self.quarantined: Dict[str, str] = {}
        if validate_cartridges:
            self.specs = self._validate_cartridges(discovered)
        else:
            self.specs = discovered

        self.router = LLMRouter(self.llm, self.specs)
        # Warm up GBNF domain router once so Turn 1 stays fast.
        _ = self.router.route("hello", "general", [])
        self._clear_kv_cache()

        self.active_domain: str = "general"
        self.active_adapter: Any = None
        self.history: List[Dict[str, str]] = []
        self.manual_lock: bool = False
        self._lock = threading.Lock()

    def _clear_kv_cache(self) -> None:
        self.llm.reset()
        ctx = self.llm._ctx.ctx
        mem = getattr(self.llm._ctx, "memory", None) or llama_cpp.llama_get_memory(ctx)
        if mem:
            llama_cpp.llama_memory_clear(mem, True)

    def _detach_adapters(self) -> None:
        ctx = self.llm._ctx.ctx
        empty_adapters = ctypes.cast(
            None, ctypes.POINTER(llama_cpp.llama_adapter_lora_p_ctypes)
        )
        empty_scales = ctypes.cast(None, ctypes.POINTER(ctypes.c_float))
        rc = llama_cpp.llama_set_adapters_lora(ctx, empty_adapters, 0, empty_scales)
        if rc != 0:
            raise RuntimeError(f"Failed to detach LoRA adapters (rc={rc})")

    def _attach_adapter(self, adapter: Any, scale: float) -> None:
        ctx = self.llm._ctx.ctx
        adapters_arr = (llama_cpp.llama_adapter_lora_p_ctypes * 1)(adapter)
        scales_arr = (ctypes.c_float * 1)(ctypes.c_float(scale))
        rc = llama_cpp.llama_set_adapters_lora(ctx, adapters_arr, 1, scales_arr)
        if rc != 0:
            raise RuntimeError(f"llama_set_adapters_lora failed (rc={rc})")

    def _free_active_adapter(self) -> None:
        if self.active_adapter is not None:
            llama_cpp.llama_adapter_lora_free(self.active_adapter)
            self.active_adapter = None

    def _validate_cartridges(
        self, discovered: Dict[str, CartridgeSpec]
    ) -> Dict[str, CartridgeSpec]:
        """Test-attach each .gguf cartridge + 3-token dummy eval; quarantine incompatible ones."""
        valid: Dict[str, CartridgeSpec] = {}
        model = self.llm._model.model
        dummy_tokens = self.llm.tokenize(b"Test LoRA compatibility.", add_bos=False)[:3]

        for name, spec in discovered.items():
            if spec.path is None:
                valid[name] = spec
                continue

            adapter = None
            try:
                adapter = llama_cpp.llama_adapter_lora_init(
                    model, str(spec.path).encode("utf-8")
                )
                if not adapter:
                    raise RuntimeError("llama_adapter_lora_init returned NULL")
                self._attach_adapter(adapter, spec.scale)
                self._clear_kv_cache()
                self.llm.eval(dummy_tokens)
                valid[name] = spec
            except Exception as exc:
                self.quarantined[name] = str(exc)
                print(
                    f"[WARNING] Quarantined incompatible cartridge '{name}' ({spec.path.name}): {exc}"
                )
            finally:
                try:
                    self._detach_adapters()
                except Exception:
                    pass
                if adapter is not None:
                    try:
                        llama_cpp.llama_adapter_lora_free(adapter)
                    except Exception:
                        pass
                self._clear_kv_cache()

        return valid

    def swap_cartridge(self, target_domain: str) -> Tuple[float, bool]:
        """Swap LoRA cartridge on disk -> VRAM with safe fallback to 'general' on error."""
        if target_domain not in self.specs:
            print(f"[WARNING] Unknown cartridge {target_domain!r}; falling back to 'general'.")
            target_domain = "general"

        if target_domain == self.active_domain:
            return 0.0, False

        t0 = time.perf_counter()
        try:
            self._detach_adapters()
            self._free_active_adapter()

            spec = self.specs[target_domain]
            if spec.path is not None:
                model = self.llm._model.model
                adapter = llama_cpp.llama_adapter_lora_init(
                    model, str(spec.path).encode("utf-8")
                )
                if not adapter:
                    raise RuntimeError(f"llama_adapter_lora_init failed for {spec.path}")
                try:
                    self._attach_adapter(adapter, spec.scale)
                except Exception:
                    llama_cpp.llama_adapter_lora_free(adapter)
                    raise
                self.active_adapter = adapter

            self._clear_kv_cache()
            self.active_domain = target_domain
            swap_ms = (time.perf_counter() - t0) * 1000.0
            return swap_ms, True
        except Exception as exc:
            print(
                f"[WARNING] Cartridge swap to '{target_domain}' failed ({exc}); "
                "falling back to 'general'."
            )
            try:
                self._detach_adapters()
            except Exception:
                pass
            try:
                self._free_active_adapter()
            except Exception:
                pass
            self._clear_kv_cache()
            self.active_domain = "general"
            swap_ms = (time.perf_counter() - t0) * 1000.0
            return swap_ms, True

    def _run_base_helper(self, fn, *args, **kwargs):
        """Temporarily detach active LoRA, run a base-model router/judge call, and restore."""
        was_attached = self.active_adapter is not None
        if was_attached:
            self._detach_adapters()
        self._clear_kv_cache()

        try:
            return fn(*args, **kwargs)
        finally:
            self._clear_kv_cache()
            if was_attached and self.active_adapter is not None:
                self._attach_adapter(
                    self.active_adapter, self.specs[self.active_domain].scale
                )

    def _count_messages_tokens(self, messages: List[Dict[str, str]]) -> int:
        total = 16  # Generation prompt + safety buffer.
        for msg in messages:
            text = f"{msg.get('role', '')}\n{msg.get('content', '')}"
            total += len(self.llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False)) + 8
        return total

    def _fit_messages_to_budget(
        self,
        system_msg: str,
        bounded_history: List[Dict[str, str]],
        user_content: str,
        max_tokens: int,
    ) -> List[Dict[str, str]]:
        prompt_budget = max(512, N_CTX - max_tokens - 96)
        hist = list(bounded_history)

        def _build(h: List[Dict[str, str]], u: str) -> List[Dict[str, str]]:
            return [{"role": "system", "content": system_msg}] + h + [{"role": "user", "content": u}]

        msgs = _build(hist, user_content)
        while hist and self._count_messages_tokens(msgs) > prompt_budget:
            drop = 2 if len(hist) >= 2 else 1
            hist = hist[drop:]
            msgs = _build(hist, user_content)

        # Guard against an oversized single user_content exceeding N_CTX on its own.
        while self._count_messages_tokens(msgs) > prompt_budget and len(user_content) > 600:
            shrink_to = max(400, int(len(user_content) * 0.75))
            user_content = user_content[:shrink_to].rstrip() + "\n...[truncated to fit context budget]"
            msgs = _build(hist, user_content)

        return msgs

    def _prepare_turn(
        self,
        raw_prompt: str,
        forced_domain: Optional[str] = None,
        history_override: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 512,
    ) -> Tuple[str, TurnTelemetry, List[Dict[str, str]]]:
        inline_domain, clean_prompt = parse_slash_override(
            raw_prompt, set(self.specs.keys())
        )
        if forced_domain is None and inline_domain is not None:
            forced_domain = inline_domain

        if not clean_prompt:
            raise ValueError("Empty prompt after stripping slash command.")

        active_history = self.history if history_override is None else history_override

        # Stage 1: Pure Domain GBNF Routing (independent of web search).
        if forced_domain is not None:
            target_domain = forced_domain
            route_ms = 0.0
            reason = "manual slash override"
        elif self.manual_lock:
            target_domain = self.active_domain
            route_ms = 0.0
            reason = "manual lock (/auto to unlock)"
        else:
            decision = self._run_base_helper(
                self.router.route,
                clean_prompt,
                self.active_domain,
                active_history,
            )
            target_domain = decision.target
            route_ms = decision.route_ms
            reason = decision.reason

        # Stage 2: Default-On Tiered Retrieval + Autonomous Escalation to Deep Research.
        search_mode = "none"
        articles_read = 0
        raw_chars = 0
        used_chars = 0
        search_ms = 0.0
        resolved_query: Optional[str] = None
        retrieved_context: Optional[str] = None

        if not should_skip_search(clean_prompt, target_domain, active_history):
            followup_urls: List[str] = []
            if is_followup_url_request(clean_prompt):
                prev_urls = extract_urls_from_last_assistant(active_history)
                followup_urls = select_followup_urls(clean_prompt, prev_urls)

            if followup_urls:
                resolved_query = f"read {len(followup_urls)} link(s) from previous turn"
            else:
                resolved_query = clean_prompt
                if needs_query_rewrite(clean_prompt, active_history):
                    resolved_query = self._run_base_helper(
                        self.router.rewrite_search_query,
                        clean_prompt,
                        active_history,
                    )

            tier1 = run_tier1_search(resolved_query, explicit_urls=followup_urls)
            search_ms = tier1.fetch_ms

            if tier1.direct_sufficient:
                search_mode = "tier1"
                retrieved_context = tier1.context
                articles_read = tier1.articles_count
                raw_chars = tier1.raw_chars
                used_chars = len(tier1.context)
            elif tier1.candidates:
                escalate = tier1.force_deep
                if not escalate:
                    verdict = self._run_base_helper(
                        self.router.check_search_sufficiency,
                        resolved_query,
                        tier1.context,
                    )
                    escalate = verdict == "deep_research"

                if escalate:
                    tier2 = run_tier2_deep_research(
                        resolved_query,
                        tier1.candidates,
                        is_live_news=tier1.is_live_news,
                    )
                    search_ms += tier2.fetch_ms
                    if tier2.context:
                        search_mode = "deep_research"
                        retrieved_context = tier2.context
                        articles_read = tier2.articles_read
                        raw_chars = tier2.raw_chars
                        used_chars = tier2.used_chars
                    else:
                        search_mode = "tier1"
                        retrieved_context = tier1.context
                        articles_read = tier1.articles_count
                        raw_chars = tier1.raw_chars
                        used_chars = len(tier1.context)
                else:
                    search_mode = "tier1"
                    retrieved_context = tier1.context
                    articles_read = tier1.articles_count
                    raw_chars = tier1.raw_chars
                    used_chars = len(tier1.context)

        swap_ms, swapped = self.swap_cartridge(target_domain)
        telemetry = TurnTelemetry(
            cartridge=self.active_domain,
            route_ms=route_ms,
            search_mode=search_mode,
            articles_read=articles_read,
            raw_chars=raw_chars,
            used_chars=used_chars,
            search_ms=search_ms,
            swap_ms=swap_ms,
            swapped=swapped,
            reason=reason,
            resolved_query=resolved_query,
        )

        spec = self.specs[self.active_domain]
        bounded_history = active_history[-MAX_HISTORY_MESSAGES:]
        if retrieved_context:
            system_msg = (
                f"{spec.system_prompt}\n\n"
                "Ground your answer strictly in the retrieved live sources below whenever relevant. "
                "Synthesize concrete facts, figures, and dates accurately, and cite the exact source URL(s)."
            )
            user_content = (
                f"Resolved Search Query: {resolved_query}\n\n"
                f"Retrieved Live Context:\n{retrieved_context}\n\n"
                f"User Question: {clean_prompt}"
            )
        else:
            system_msg = spec.system_prompt
            user_content = clean_prompt

        messages = self._fit_messages_to_budget(
            system_msg, bounded_history, user_content, max_tokens=max_tokens
        )
        return clean_prompt, telemetry, messages

    def stream_turn(
        self,
        user_prompt: str,
        forced_domain: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = SAMPLING_DEFAULTS["temperature"],
    ) -> Tuple[TurnTelemetry, Iterator[str]]:
        """Route/retrieve/swap for an interactive turn and stream assistant tokens."""
        self._lock.acquire()
        try:
            clean_prompt, telemetry, messages = self._prepare_turn(
                user_prompt, forced_domain=forced_domain, max_tokens=max_tokens
            )
        except Exception:
            self._lock.release()
            raise

        def _token_generator() -> Iterator[str]:
            chunks: List[str] = []
            try:
                stream = self.llm.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=SAMPLING_DEFAULTS["top_p"],
                    min_p=SAMPLING_DEFAULTS["min_p"],
                    repeat_penalty=SAMPLING_DEFAULTS["repeat_penalty"],
                    stream=True,
                )
                for item in stream:
                    delta = item["choices"][0].get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        chunks.append(piece)
                        yield piece
                assistant_text = "".join(chunks).strip()
                self.history.append({"role": "user", "content": clean_prompt})
                self.history.append({"role": "assistant", "content": assistant_text})
                if len(self.history) > MAX_HISTORY_MESSAGES:
                    self.history = self.history[-MAX_HISTORY_MESSAGES:]
            finally:
                self._lock.release()

        return telemetry, _token_generator()

    def clear_history(self) -> None:
        with self._lock:
            self.history.clear()
            self._clear_kv_cache()

    def close(self) -> None:
        try:
            self._detach_adapters()
        except Exception:
            pass
        try:
            self._free_active_adapter()
        except Exception:
            pass
        try:
            self.llm.close()
        except Exception:
            pass


CartridgeEngine = DynamicCartridgeEngine


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def build_openai_app(engine: DynamicCartridgeEngine) -> Any:
    """Create an OpenAI-compatible FastAPI app backed by DynamicCartridgeEngine."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, ConfigDict, ValidationError
    from starlette.concurrency import run_in_threadpool

    class ChatMessage(BaseModel):
        model_config = ConfigDict(extra="ignore")
        role: str
        content: Any = ""

    class ChatCompletionRequest(BaseModel):
        model_config = ConfigDict(extra="ignore")
        model: str = "cartridge-llm"
        messages: List[ChatMessage]
        temperature: Optional[float] = None
        max_tokens: Optional[int] = 512
        stream: bool = False

    ChatMessage.model_rebuild(_types_namespace={"Any": Any})
    ChatCompletionRequest.model_rebuild(
        _types_namespace={
            "ChatMessage": ChatMessage,
            "List": List,
            "Optional": Optional,
        }
    )

    app = FastAPI(title="Cartridge LLM OpenAI Server")

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        now = int(time.time())
        model_ids = ["cartridge-llm"] + [
            f"cartridge-{name}" for name in engine.specs.keys()
        ]
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "created": now, "owned_by": "cartridge-llm"}
                for mid in model_ids
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        try:
            payload = await request.json()
            req = ChatCompletionRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        user_msgs = [m for m in req.messages if m.role != "system"]
        if not user_msgs or user_msgs[-1].role != "user":
            raise HTTPException(status_code=400, detail="Last message must have role='user'.")

        raw_prompt = _extract_text_content(user_msgs[-1].content)
        history = [
            {"role": m.role, "content": _extract_text_content(m.content)}
            for m in user_msgs[:-1][-MAX_HISTORY_MESSAGES:]
        ]

        forced_domain: Optional[str] = None
        if req.model.startswith("cartridge-"):
            cand = req.model[len("cartridge-") :].lower()
            if cand in engine.specs:
                forced_domain = cand
        elif req.model.lower() in engine.specs:
            forced_domain = req.model.lower()

        temp = (
            req.temperature
            if req.temperature is not None
            else SAMPLING_DEFAULTS["temperature"]
        )
        max_tok = req.max_tokens or 512
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if req.stream:
            engine._lock.acquire()
            try:
                _, telemetry, llm_messages = engine._prepare_turn(
                    raw_prompt,
                    forced_domain=forced_domain,
                    history_override=history,
                    max_tokens=max_tok,
                )
                print(format_telemetry(telemetry), flush=True)
            except Exception as exc:
                engine._lock.release()
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            def sse_stream() -> Iterator[str]:
                try:
                    stream = engine.llm.create_chat_completion(
                        messages=llm_messages,
                        max_tokens=max_tok,
                        temperature=temp,
                        top_p=SAMPLING_DEFAULTS["top_p"],
                        min_p=SAMPLING_DEFAULTS["min_p"],
                        repeat_penalty=SAMPLING_DEFAULTS["repeat_penalty"],
                        stream=True,
                    )
                    for item in stream:
                        chunk_payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": item["choices"],
                        }
                        yield f"data: {json.dumps(chunk_payload)}\n\n"
                    yield "data: [DONE]\n\n"
                finally:
                    engine._lock.release()

            return StreamingResponse(sse_stream(), media_type="text/event-stream")

        def _run_sync() -> Dict[str, Any]:
            with engine._lock:
                _, telemetry, llm_messages = engine._prepare_turn(
                    raw_prompt,
                    forced_domain=forced_domain,
                    history_override=history,
                    max_tokens=max_tok,
                )
                print(format_telemetry(telemetry), flush=True)
                resp = engine.llm.create_chat_completion(
                    messages=llm_messages,
                    max_tokens=max_tok,
                    temperature=temp,
                    top_p=SAMPLING_DEFAULTS["top_p"],
                    min_p=SAMPLING_DEFAULTS["min_p"],
                    repeat_penalty=SAMPLING_DEFAULTS["repeat_penalty"],
                    stream=False,
                )
            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": resp["choices"],
                "usage": resp.get("usage", {}),
                "cartridge_telemetry": {
                    "cartridge": telemetry.cartridge,
                    "route_ms": round(telemetry.route_ms, 2),
                    "search_mode": telemetry.search_mode,
                    "articles_read": telemetry.articles_read,
                    "raw_chars": telemetry.raw_chars,
                    "used_chars": telemetry.used_chars,
                    "search_ms": round(telemetry.search_ms, 2),
                    "swap_ms": round(telemetry.swap_ms, 2),
                    "resolved_query": telemetry.resolved_query,
                    "reason": telemetry.reason,
                },
            }

        return await run_in_threadpool(_run_sync)

    return app


def print_help(engine: DynamicCartridgeEngine) -> None:
    avail = ", ".join(f"/{d}" for d in engine.specs)
    print("\nCommands:")
    print(f"  {avail}   Force domain (standalone, start, middle, or end of prompt)")
    print("  /auto     Re-enable automatic LLM GBNF routing")
    print("  /list     List discovered cartridges and LoRA scales")
    print("  /clear    Reset chat history and KV cache")
    print("  /help     Show this help")
    print("  /exit     Quit\n")


def run_cli(engine: DynamicCartridgeEngine) -> int:
    print(f"Ready. Validated cartridges: {', '.join(engine.specs.keys())}")
    if engine.quarantined:
        print(f"Quarantined cartridges: {', '.join(engine.quarantined.keys())}")
    print("Type a message, or /help for commands.\n")

    while True:
        try:
            raw = input(f"({engine.active_domain}) > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue

        forced_domain, cleaned = parse_slash_override(raw, set(engine.specs.keys()))
        prompt = cleaned

        if forced_domain is not None and not cleaned:
            with engine._lock:
                swap_ms, _ = engine.swap_cartridge(forced_domain)
                engine.manual_lock = True
            print(
                f"[{forced_domain} | Route 0.0 ms | Search none (0 articles, 0->0 chars, 0.0 ms) | "
                f"SSD Swap {swap_ms:.1f} ms] (locked; /auto to unlock)\n"
            )
            continue

        if forced_domain is None and raw.startswith("/"):
            parts = raw.split(maxsplit=1)
            cmd = parts[0][1:].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("exit", "quit", "q"):
                break
            if cmd == "help":
                print_help(engine)
                continue
            if cmd == "list":
                for name, spec in engine.specs.items():
                    marker = "*" if name == engine.active_domain else " "
                    loc = spec.path.name if spec.path else "resident base model"
                    mode = "manual-only" if spec.manual_only else "auto"
                    print(
                        f"  {marker} {name:12s} scale={spec.scale:.2f} [{mode:11s}] "
                        f"({loc}) - {spec.description}"
                    )
                print()
                continue
            if cmd == "clear":
                engine.clear_history()
                print("[History and KV cache cleared]\n")
                continue
            if cmd == "auto":
                engine.manual_lock = False
                print("[Automatic LLM GBNF routing enabled]\n")
                if not rest:
                    continue
                prompt = rest
            else:
                print(f"Unknown command '/{cmd}'. Type /help or /list.\n")
                continue

        telemetry, token_stream = engine.stream_turn(prompt, forced_domain=forced_domain)
        print(format_telemetry(telemetry))
        for chunk in token_stream:
            print(chunk, end="", flush=True)
        print("\n")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Cartridge LLM CLI and OpenAI server.")
    parser.add_argument("--serve", action="store_true", help="Run OpenAI-compatible HTTP server.")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080).")
    parser.add_argument("--verbose", action="store_true", help="Enable llama.cpp verbose logs.")
    args = parser.parse_args()

    print("Loading Cartridge LLM (Qwen2.5-3B-Instruct Q4_K_M + Pure Domain GBNF Router)...")
    engine = DynamicCartridgeEngine(verbose=args.verbose)
    try:
        if args.serve:
            import uvicorn

            app = build_openai_app(engine)
            print(
                f"Serving OpenAI-compatible API at http://{args.host}:{args.port}/v1 "
                f"(cartridges: {', '.join(engine.specs.keys())})"
            )
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
            return 0
        return run_cli(engine)
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
