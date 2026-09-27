"""
Hybrid Brain for FixO Native.

Handles:
1. Provider routing: OmniRoute / Groq (Fast) -> Gemini (Vision/Reasoning) -> Ollama (Local)
2. Speculative Intent Routing: Parses initial tokens for [ACTION:...] tags and emits them immediately
3. First-Chunk Fast Synthesis: Emits early sentence chunks for sub-300ms TTS response
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import AsyncIterator, Callable, Optional, Tuple

import litellm

from app.core.config import settings

log = logging.getLogger("fixo.brain")

# Punctuation regex for sentence chunking
_EARLY_PUNCT_RE = re.compile(r"([.!?,\n])")
_ACTION_TAG_RE = re.compile(r"\[ACTION:([A-Z_]+)(?::([^\]]*))?\]")


class HybridBrain:
    """Intelligent multi-tier LLM router with speculative action dispatching."""

    def __init__(self):
        self.primary_provider = "omniroute" if settings.use_omniroute else "groq"
        self.fast_model = os.getenv("FAST_BRAIN_MODEL", "groq/llama-3.3-70b-versatile")
        self.vision_model = os.getenv("VISION_BRAIN_MODEL", "gemini/gemini-2.0-flash")
        self.local_model = f"ollama/{settings.ollama_model}"

    def select_model(self, has_images: bool = False, complex_reasoning: bool = False) -> str:
        """Select the most optimal model based on input modalities and flags."""
        if has_images or complex_reasoning:
            if settings.gemini_api_key:
                return self.vision_model

        if settings.use_local_brain:
            return self.local_model

        if settings.use_omniroute:
            return settings.omniroute_model

        if settings.groq_api_key:
            return self.fast_model

        if settings.gemini_api_key:
            return self.vision_model

        return self.local_model

    async def stream_chat(
        self,
        messages: list[dict],
        on_token: Optional[Callable[[str], None]] = None,
        on_speculative_action: Optional[Callable[[str, str], None]] = None,
        on_sentence_chunk: Optional[Callable[[str], None]] = None,
        model_override: Optional[str] = None,
    ) -> str:
        """Stream chat completions from selected LLM with speculative intent and fast chunking."""
        model = model_override or self.select_model()
        full_response = []
        token_count = 0
        speculative_buffer = ""
        action_detected = False
        sentence_buffer = ""
        first_chunk_sent = False

        kwargs = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.5,
            "max_tokens": 1024,
        }

        if settings.use_omniroute and model == settings.omniroute_model:
            kwargs["api_base"] = settings.omniroute_base_url
            kwargs["api_key"] = settings.omniroute_api_key
        elif "groq" in model:
            kwargs["api_key"] = settings.groq_api_key
        elif "gemini" in model:
            kwargs["api_key"] = settings.gemini_api_key

        try:
            response = await litellm.acompletion(**kwargs)
            async for chunk in response:
                delta = chunk.choices[0].delta.content or ""
                if not delta:
                    continue

                full_response.append(delta)
                token_count += 1
                if on_token:
                    on_token(delta)

                # 1. Speculative Action Detection within the first 15 tokens
                if not action_detected and token_count <= 25:
                    speculative_buffer += delta
                    match = _ACTION_TAG_RE.search(speculative_buffer)
                    if match:
                        action_detected = True
                        action_type = match.group(1)
                        action_arg = match.group(2) or ""
                        log.info(f"⚡ Speculative intent detected: {action_type}({action_arg})")
                        if on_speculative_action:
                            on_speculative_action(action_type, action_arg)

                # 2. First-Chunk Fast Synthesis (sub-300ms budget)
                sentence_buffer += delta
                if not first_chunk_sent:
                    # Look for first punctuation mark after at least 3 words
                    words = sentence_buffer.split()
                    if len(words) >= 3 and _EARLY_PUNCT_RE.search(sentence_buffer):
                        parts = _EARLY_PUNCT_RE.split(sentence_buffer, maxsplit=1)
                        first_chunk = parts[0] + parts[1]
                        sentence_buffer = parts[2] if len(parts) > 2 else ""
                        first_chunk_sent = True
                        if on_sentence_chunk:
                            on_sentence_chunk(first_chunk.strip())
                else:
                    # Standard sentence end chunking
                    if re.search(r"[.!?\n]", sentence_buffer):
                        parts = re.split(r"([.!?\n])", sentence_buffer, maxsplit=1)
                        chunk_text = parts[0] + parts[1]
                        sentence_buffer = parts[2] if len(parts) > 2 else ""
                        if on_sentence_chunk and chunk_text.strip():
                            on_sentence_chunk(chunk_text.strip())

            # Flush any remaining sentence buffer
            if sentence_buffer.strip() and on_sentence_chunk:
                on_sentence_chunk(sentence_buffer.strip())

        except Exception as e:
            log.warning(f"Error in stream_chat with model {model}: {e}")
            # Fallback to local Ollama or Gemini if primary failed
            if model != self.local_model and not settings.use_local_brain:
                log.info("Attempting fallback to local Ollama...")
                return await self.stream_chat(
                    messages=messages,
                    on_token=on_token,
                    on_speculative_action=on_speculative_action,
                    on_sentence_chunk=on_sentence_chunk,
                    model_override=self.local_model,
                )
            raise

        return "".join(full_response)
