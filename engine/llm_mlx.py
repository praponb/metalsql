"""Local model serving via Apple's MLX LM runtime (Qwen3-30B-A3B-Instruct, 4-bit), optionally with a LoRA adapter."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import config
from engine.sql_guard import extract_sql, strip_reasoning

logger = logging.getLogger(__name__)


class MLXInferenceEngine:
    """Singleton wrapper around an ``mlx_lm`` model/tokenizer pair.

    Constructing the class twice with the same ``model_id`` and ``adapter_path`` returns the same
    instance, so the ~17 GB of weights are only loaded once per process.

    ``adapter_path`` (default ``config.ADAPTER``, empty for none) loads a LoRA adapter on top of the
    base weights without fusing them: fusing re-quantizes 4-bit weights and lost the adapter's gains
    in testing (eval/results_macmini/qwen3_4b_ft/).
    """

    _instances: dict[tuple[str, str], "MLXInferenceEngine"] = {}
    _lock = threading.Lock()

    def __new__(cls, model_id: str = config.MODEL_ID, adapter_path: str | None = None) -> "MLXInferenceEngine":
        key = (model_id, cls._adapter(adapter_path))
        with cls._lock:
            instance = cls._instances.get(key)
            if instance is None:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instances[key] = instance
            return instance

    def __init__(self, model_id: str = config.MODEL_ID, adapter_path: str | None = None):
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self.model_id = model_id
            self.adapter_path = self._adapter(adapter_path)
            self._generate_lock = threading.Lock()
            self._apply_memory_limit()

            from mlx_lm import load  # imported lazily: heavy, and Apple Silicon only

            logger.info("Loading %s%s ...", model_id, f" + adapter {self.adapter_path}" if self.adapter_path else "")
            self.model, self.tokenizer = load(model_id, adapter_path=self.adapter_path or None)
            self._initialized = True
            logger.info("Model loaded.")

    @staticmethod
    def _adapter(adapter_path: str | None) -> str:
        """The adapter directory to load ('' for none); ``None`` means ``config.ADAPTER``."""
        return (config.ADAPTER if adapter_path is None else adapter_path).strip()

    @property
    def label(self) -> str:
        """Model id, plus the adapter's folder name when one is loaded."""
        return f"{self.model_id} + {Path(self.adapter_path).name}" if self.adapter_path else self.model_id

    @staticmethod
    def _apply_memory_limit() -> None:
        import mlx.core as mx

        limit = int(config.MLX_MEMORY_LIMIT_GB * 1024**3)
        # mlx >= 0.25 exposes these at top level; older releases under mx.metal.
        set_limit = getattr(mx, "set_memory_limit", None) or mx.metal.set_memory_limit
        set_limit(limit)

    # ------------------------------------------------------------------ prompts
    def _format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            # Hybrid Qwen3 checkpoints honour this; Instruct-only templates ignore it.
            return self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    # --------------------------------------------------------------- generation
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        *,
        temperature: float | None = None,
    ) -> str:
        """Run a chat completion and return the text with any ``<think>`` blocks removed.

        ``temperature`` overrides ``config.TEMPERATURE`` (used for sampled retries).
        """
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        temp = config.TEMPERATURE if temperature is None else temperature
        # Nucleus sampling keeps non-greedy retries from drifting into low-probability junk.
        sampler = make_sampler(temp=temp, top_p=0.9 if temp > 0 else 0.0)

        prompt = self._format_prompt(system_prompt, user_prompt)
        prompt_tokens = self.count_tokens(prompt)
        budget = config.MAX_CONTEXT_TOKENS - prompt_tokens
        if budget <= 0:
            raise ValueError(
                f"Prompt is {prompt_tokens} tokens, exceeding the {config.MAX_CONTEXT_TOKENS}-token context. "
                "Load fewer tables or lower METALSQL_MAX_SCHEMA_CHARS."
            )
        max_tokens = min(max_tokens, budget)

        with self._generate_lock:  # MLX generation is not re-entrant
            text = generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
        return strip_reasoning(text)

    def generate_sql(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        *,
        temperature: float | None = None,
    ) -> str:
        """Generate a completion and return only the SQL statement it contains."""
        text = self.generate(system_prompt, user_prompt, max_tokens, temperature=temperature)
        return extract_sql(text)
