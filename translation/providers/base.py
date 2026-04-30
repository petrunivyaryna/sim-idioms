"""Abstract interface for all translation providers.

A provider hides model-specific details (API client, prompt format, batching,
device handling) behind a uniform `translate(prompt) -> str` call. The main
pipeline reads a few capability flags to decide how to dispatch work.
"""

from abc import ABC, abstractmethod


class TranslationProvider(ABC):
    # True for seq2seq Hugging Face models (Marian, NLLB, M2M-100, mBART, ...).
    # When True, the pipeline feeds the raw text to the model — no chat-style
    # prompt template is applied.
    is_seq2seq: bool = False

    # True for models with a built-in translation chat template that takes
    # source/target language codes (e.g. translategemma). When True, the pipeline
    # calls `translate_direct(text, src, tgt)` instead of formatting a prompt.
    is_translate_model: bool = False

    # True for providers that implement `translate_batch` (and, for translate-
    # native models, `translate_direct_batch`). Batched providers process all
    # prompts together for much higher throughput on local GPUs / vLLM servers.
    # Sequential providers are dispatched one prompt at a time.
    supports_batch: bool = False

    @abstractmethod
    def translate(self, prompt: str) -> str:
        """Run a single translation. Required for every provider."""
        ...

    def close(self) -> None:
        """Release any heavy resources (GPU memory, model weights, ...).

        Default is a no-op — only providers that load a local model
        (LocalProvider, VLLMProvider) need to override this. The main loop
        calls `close()` between models so that GPU memory does not accumulate
        when running several local models in one invocation.
        """
        return
