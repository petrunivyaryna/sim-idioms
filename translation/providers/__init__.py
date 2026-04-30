from .base import TranslationProvider


def create_provider(provider_name: str, model: str, api_key: str | None = None, base_url: str | None = None) -> TranslationProvider:
    if provider_name == "openai":
        from .openai_provider import OpenAIProvider
        return OpenAIProvider(model=model, api_key=api_key)
    elif provider_name == "gemini":
        from .gemini_provider import GeminiProvider
        return GeminiProvider(model=model, api_key=api_key)
    elif provider_name == "anthropic":
        from .anthropic_provider import AnthropicProvider
        return AnthropicProvider(model=model, api_key=api_key)
    elif provider_name == "local":
        from .local_provider import LocalProvider
        return LocalProvider(model=model)
    elif provider_name == "vllm":
        from .vllm_provider import VLLMProvider
        return VLLMProvider(model=model)
    elif provider_name == "vllm_server":
        from .vllm_server_provider import VLLMServerProvider
        return VLLMServerProvider(model=model, api_key=api_key, base_url=base_url)
    else:
        raise ValueError(f"Unknown provider: {provider_name}")
