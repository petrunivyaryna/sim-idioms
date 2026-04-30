"""Provider that talks to a running vLLM server via its OpenAI-compatible API.

Use this when the model is hosted on a separate machine (or process) and you
just want to send chat-completion requests over HTTP. The provider keeps a
thread pool to fire requests concurrently — vLLM batches them internally.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from .base import TranslationProvider

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_MAX_WORKERS = 16


class VLLMServerProvider(TranslationProvider):
    # Concurrency on top of the OpenAI-compatible API gives effective batching;
    # the main loop should treat this provider as batched.
    supports_batch = True

    def __init__(self, model: str, api_key: str | None = None, base_url: str | None = None,
                 max_workers: int = DEFAULT_MAX_WORKERS):
        self.model = model
        self.base_url = base_url or DEFAULT_BASE_URL
        self.max_workers = max_workers
        # The vLLM server doesn't validate API keys, but the OpenAI client
        # refuses to start without one — pass a placeholder.
        self.client = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=self.base_url,
        )

    def translate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    def translate_batch(self, prompts: list[str]) -> list[str]:
        """Translate a batch of prompts concurrently via the server API."""
        results = [None] * len(prompts)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {executor.submit(self.translate, p): i for i, p in enumerate(prompts)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        return results

    def translate_direct(self, text: str, source_lang: str, target_lang: str) -> str:
        # The server has no native lang-code chat template, so fall back to a
        # plain instruction prompt.
        prompt = f"Translate from {source_lang} to {target_lang}:\n{text}"
        return self.translate(prompt)

    def translate_direct_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        results = [None] * len(items)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {
                executor.submit(self.translate_direct, text, src, tgt): i
                for i, (text, src, tgt) in enumerate(items)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                results[idx] = future.result()
        return results
