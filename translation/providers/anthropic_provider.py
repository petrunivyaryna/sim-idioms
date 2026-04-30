from anthropic import Anthropic
from .base import TranslationProvider


class AnthropicProvider(TranslationProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self.client = Anthropic(api_key=api_key)

    def translate(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
