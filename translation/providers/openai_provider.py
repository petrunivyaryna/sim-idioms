from openai import OpenAI
from .base import TranslationProvider


class OpenAIProvider(TranslationProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        self.client = OpenAI(api_key=api_key)

    def translate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            #temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()
