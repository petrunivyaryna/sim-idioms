"""Local Hugging Face transformers provider.

Loads the model into a `transformers.pipeline` and runs inference in-process.
The pipeline kind is chosen automatically from the model config:

- seq2seq architectures (Marian, T5, NLLB, ...) → "translation" pipeline
- vision-language Gemma3 → "image-text-to-text" pipeline (text-only input)
- everything else → "text-generation" pipeline

For "translate-native" models (translategemma) the pipeline uses the model's
own chat template with source/target language codes — `translate_direct` is
called instead of a prompt-based `translate`.
"""

import gc

import torch
from transformers import AutoConfig, pipeline

from .base import TranslationProvider

SEQ2SEQ_TYPES = {
    "marian", "t5", "mt5", "bart", "mbart", "m2m_100", "nllb",
    "pegasus", "longt5", "led", "bigbird_pegasus", "fsmt",
}

# Vision-language models that need the image-text-to-text pipeline plus a chat
# template even when the input is plain text.
VLM_TYPES = {"gemma3"}

# Models with a built-in translation chat template (source_lang_code /
# target_lang_code fields). These skip prompt templates entirely.
TRANSLATE_MODELS = {"translategemma"}


def _is_translate_model(model_name: str) -> bool:
    return any(t in model_name.lower() for t in TRANSLATE_MODELS)


def _get_dtype():
    """Pick the best dtype for the available hardware."""
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class LocalProvider(TranslationProvider):
    def __init__(self, model: str, **kwargs):
        config = AutoConfig.from_pretrained(model)
        self.is_seq2seq = config.model_type in SEQ2SEQ_TYPES
        self.is_vlm = config.model_type in VLM_TYPES
        self.is_translate_model = _is_translate_model(model)

        dtype = _get_dtype()
        device = 0 if torch.cuda.is_available() else -1

        if self.is_seq2seq:
            self.pipe = pipeline(
                "translation",
                model=model,
                dtype=dtype,
                device=device,
            )
        elif self.is_vlm:
            # The image-text-to-text pipeline ignores the `device` arg, so we
            # load the model onto GPU manually before wrapping it.
            from transformers import AutoModelForImageTextToText, AutoProcessor
            model_obj = AutoModelForImageTextToText.from_pretrained(
                model, torch_dtype=dtype,
            ).eval()
            if torch.cuda.is_available():
                model_obj = model_obj.to("cuda")
            processor = AutoProcessor.from_pretrained(model)
            self.pipe = pipeline(
                "image-text-to-text",
                model=model_obj,
                processor=processor,
            )
        else:
            self.pipe = pipeline(
                "text-generation",
                model=model,
                dtype=dtype,
                device=device,
                return_full_text=False,
            )

    # --- single inference ----------------------------------------------------

    def translate(self, prompt: str) -> str:
        if self.is_seq2seq:
            results = self.pipe(prompt, max_new_tokens=512)
            return results[0]["translation_text"].strip()
        elif self.is_vlm:
            messages = [
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]
            results = self.pipe(text=messages, max_new_tokens=512)
            return results[0]["generated_text"][-1]["content"].strip()
        else:
            results = self.pipe(prompt, max_new_tokens=512)
            return results[0]["generated_text"].strip()

    def translate_direct(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using the model's native translation chat template
        (source/target language codes). Used for translategemma and similar."""
        messages = [
            {"role": "user", "content": [
                {"type": "text", "source_lang_code": source_lang, "target_lang_code": target_lang, "text": text},
            ]},
        ]
        results = self.pipe(text=messages, max_new_tokens=512)
        return results[0]["generated_text"][-1]["content"].strip()

    # --- cleanup -------------------------------------------------------------

    def close(self) -> None:
        # Drop the pipeline (and its model) before clearing CUDA cache —
        # otherwise the cache still holds the weights and `empty_cache` is a no-op.
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
