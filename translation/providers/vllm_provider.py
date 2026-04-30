"""In-process vLLM provider.

Loads the model with vLLM and runs batched generation locally. Use this when
you have a GPU available and want maximum throughput without standing up a
separate server. For a remote server with the OpenAI-compatible API, use
`vllm_server_provider` instead.
"""

import gc

from transformers import AutoConfig

from .base import TranslationProvider

VLM_TYPES = {"gemma3"}
TRANSLATE_MODELS = {"translategemma"}


def _is_translate_model(model_name: str) -> bool:
    return any(t in model_name.lower() for t in TRANSLATE_MODELS)


class VLLMProvider(TranslationProvider):
    # vLLM batches natively — main loop should send all prompts at once.
    supports_batch = True

    def __init__(self, model: str, **kwargs):
        # Imported lazily so machines without vLLM (e.g. running only API
        # providers) don't fail on import.
        from vllm import LLM, SamplingParams

        config = AutoConfig.from_pretrained(model)
        self.is_seq2seq = False
        self.is_vlm = config.model_type in VLM_TYPES
        self.is_translate_model = _is_translate_model(model)

        self.llm = LLM(model=model, dtype="auto", trust_remote_code=True)
        self.params = SamplingParams(temperature=0.3, max_tokens=512)

    def _make_conversation(self, prompt: str):
        # VLM models expect content as a list of typed parts even for plain text.
        if self.is_vlm:
            return [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        return [{"role": "user", "content": prompt}]

    def translate(self, prompt: str) -> str:
        return self.translate_batch([prompt])[0]

    def translate_batch(self, prompts: list[str]) -> list[str]:
        conversations = [self._make_conversation(p) for p in prompts]
        outputs = self.llm.chat(conversations, self.params)
        return [o.outputs[0].text.strip() for o in outputs]

    def translate_direct(self, text: str, source_lang: str, target_lang: str) -> str:
        return self.translate_direct_batch([(text, source_lang, target_lang)])[0]

    def translate_direct_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        conversations = []
        for text, src, tgt in items:
            conversations.append([{"role": "user", "content": [
                {"type": "text", "source_lang_code": src, "target_lang_code": tgt, "text": text},
            ]}])
        outputs = self.llm.chat(conversations, self.params)
        return [o.outputs[0].text.strip() for o in outputs]

    def close(self) -> None:
        # Free the engine and its weights before clearing the CUDA cache.
        self.llm = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
