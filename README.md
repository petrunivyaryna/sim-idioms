# SimIdioms

Corpus, evaluation framework, and figures for the paper
**"SimIdioms: A Corpus and Benchmark for Ukrainian Idiom Translation"** (UNLP 2026).

The corpus is **2,262 aligned Ukrainian–English idiom clusters** with figurative
meanings, contextual sentences, and semantic transparency scores.
The dataset alone is also available on HuggingFace:
[`KSE-RESEARCH-Group/sim-idioms`](https://huggingface.co/datasets/KSE-RESEARCH-Group/sim-idioms).

## Repo layout

```
corpus/                  # 2,262 aligned idiom clusters (JSONL)
corpus_construction/     # OCR, sentence retrieval, alignment, transparency scoring
translation/             # 6 LLM translation runs (Gemini, Claude, Gemma,
                         #   LapaLM, Qwen, Tiny Aya)
evaluation/              # LLM-as-judge pipeline + 65,723 scored translations
figures/                 # paper figures + regeneration script
```

## Reproduce the figures

```bash
pip install -r requirements.txt
python figures/regenerate_figures.py
```

## License

Mixed: code is MIT, English-side data is CC BY-SA 4.0,
Ukrainian-side data is academic-research-only (Condor + Bilonozhenko
dictionaries used with publisher permission). See `LICENSE`.

## Citation

```bibtex
@inproceedings{petruniv-2026-simidioms,
  title     = {SimIdioms: A Corpus and Benchmark for Ukrainian Idiom Translation},
  author    = {Petruniv, Yaryna and Makogon, Iuliia and Kyslyi, Roman},
  booktitle = {Proceedings of the Fourth Ukrainian Natural Language Processing Workshop (UNLP)},
  year      = {2026}
}
```
