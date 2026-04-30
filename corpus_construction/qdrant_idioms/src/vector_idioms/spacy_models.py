import spacy

MODEL_NAMES = {"uk": "uk_core_news_md", "en": "en_core_web_md"}

_MODELS = None

def nlp(lang: str):
    global _MODELS
    if not _MODELS or not (lang in _MODELS):
        _MODELS = _MODELS or dict()
        nlp_ = spacy.load(MODEL_NAMES[lang])
        _MODELS[lang] = nlp_
    return _MODELS[lang]