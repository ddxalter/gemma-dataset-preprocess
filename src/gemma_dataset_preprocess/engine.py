"""MLX inference engine for Gemma 4 with lazy imports and batch generation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from gemma_dataset_preprocess.models import GenerationConfig


class InferenceEngine(Protocol):
    """Protocol for text generation engines (MLX or mock for tests)."""

    @property
    def model_id(self) -> str: ...

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> list[str]: ...

    def clear_cache(self) -> None: ...

    def peak_memory_gb(self) -> float: ...


class MLXInferenceEngine:
    """Gemma 4 inference engine backed by mlx-lm (text-only, skips vision/audio towers)."""

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self._model_id = config.resolved_model
        self._model: Any = None
        self._tokenizer: Any = None
        self._mx: Any = None

    @property
    def model_id(self) -> str:
        return self._model_id

    def load(self) -> None:
        """Load the MLX model and tokenizer into unified memory."""
        if self._model is not None:
            return
        import mlx.core as mx
        from mlx_lm import load as mlx_load

        self._mx = mx
        if self.config.seed is not None:
            mx.random.seed(self.config.seed)
        self._model, self._tokenizer = mlx_load(self._model_id)

    def _format_prompt(self, messages: list[dict[str, str]]) -> str:
        assert self._tokenizer is not None
        try:
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.config.enable_thinking,
            )
        except TypeError:
            # Fallback for tokenizers whose chat template doesn't accept enable_thinking
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def _build_sampler_and_processors(self, temperature: float) -> tuple[Any, list[Any]]:
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        sampler = make_sampler(
            temp=temperature,
            top_p=self.config.top_p,
            min_p=self.config.min_p,
        )
        processors: list[Any] = []
        if self.config.repetition_penalty > 1.0:
            processors = make_logits_processors(
                repetition_penalty=self.config.repetition_penalty,
            )
        return sampler, processors

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> list[str]:
        """Generate responses for one or more chat message lists."""
        if not messages_list:
            return []

        self.load()
        assert self._model is not None and self._tokenizer is not None

        temp = self.config.temperature if temperature is None else temperature
        tok_limit = self.config.max_tokens if max_tokens is None else max_tokens
        sampler, logits_processors = self._build_sampler_and_processors(temp)

        formatted_prompts = [self._format_prompt(msgs) for msgs in messages_list]

        if len(formatted_prompts) == 1 or self.config.batch_size <= 1:
            from mlx_lm import generate as mlx_generate

            outputs: list[str] = []
            for prompt in formatted_prompts:
                text = mlx_generate(
                    self._model,
                    self._tokenizer,
                    prompt=prompt,
                    max_tokens=tok_limit,
                    sampler=sampler,
                    logits_processors=logits_processors or None,
                    verbose=False,
                )
                outputs.append(text)
            return outputs

        from mlx_lm.generate import batch_generate

        tokenized_prompts = [
            self._tokenizer.encode(p, add_special_tokens=False) for p in formatted_prompts
        ]
        n = len(tokenized_prompts)
        prefill_bs = min(self.config.prefill_batch_size, n)
        completion_bs = max(min(self.config.batch_size, n), prefill_bs)

        response = batch_generate(
            self._model,
            self._tokenizer,
            prompts=tokenized_prompts,
            max_tokens=tok_limit,
            sampler=sampler,
            logits_processors=logits_processors or None,
            completion_batch_size=completion_bs,
            prefill_batch_size=prefill_bs,
            prefill_step_size=self.config.prefill_step_size,
            verbose=False,
        )
        return list(response.texts)

    def clear_cache(self) -> None:
        if self._mx is not None:
            self._mx.clear_cache()

    def peak_memory_gb(self) -> float:
        if self._mx is None:
            return 0.0
        return float(self._mx.get_peak_memory()) / 1e9


class MockInferenceEngine:
    """Deterministic in-memory engine for unit tests and dry runs."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], int], str],
        model_id: str = "mock-gemma-4",
    ) -> None:
        self._responder = responder
        self._model_id = model_id
        self.call_counts: dict[int, int] = {}
        self.total_calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> list[str]:
        results: list[str] = []
        for msgs in messages_list:
            self.total_calls += 1
            key = hash(msgs[-1]["content"])
            attempt = self.call_counts.get(key, 0) + 1
            self.call_counts[key] = attempt
            results.append(self._responder(msgs, attempt))
        return results

    def clear_cache(self) -> None:
        return None

    def peak_memory_gb(self) -> float:
        return 0.0
