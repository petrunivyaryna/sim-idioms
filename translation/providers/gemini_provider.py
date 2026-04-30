import os
from google import genai
from .base import TranslationProvider


class GeminiProvider(TranslationProvider):
    def __init__(self, model: str, api_key: str | None = None):
        self.model = model
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self.client = genai.Client(api_key=api_key)

    def translate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return response.text.strip()
