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

If you use this dataset, please cite our paper:

```bibtex
@inproceedings{petruniv-2026-simidioms,
  title     = {SimIdioms: A Corpus and Benchmark for Ukrainian Idiom Translation},
  author    = {Petruniv, Yaryna and Makogon, Iuliia and Kyslyi, Roman},
  booktitle = {Proceedings of the Fourth Ukrainian Natural Language Processing Workshop (UNLP)},
  year      = {2026}
}
```

### Please also cite the underlying sources

Because SimIdioms is built from existing resources, please also cite them when
using the dataset, in line with their licenses (CC BY-SA 4.0 for the
ShareAlike-licensed sources, and the Condor / Bilonozhenko publishers for the
Ukrainian dictionary content).

```bibtex
@book{horot-etal-2024-ukrainsko,
  title     = {Ukrainsko-anhliiskyi ta anhlo-ukrainskyi frazeolohichnyi slovnyk
               [Ukrainian-English and English-Ukrainian Phraseological Dictionary]},
  author    = {Horot, Ye. I. and Hromyk, Yu. V. and Malimon, L. K.
               and Pavlenko, L. P. and Pavliuk, A. B. and Rohach, O. O.},
  year      = {2024},
  publisher = {Condor Publishing House},
  address   = {Kyiv, Ukraine},
  isbn      = {978-617-7939-03-9}
}

@book{bilonozhenko2003slovnyk,
  title     = {Slovnyk frazeolohizmiv ukrainskoi movy
               [Dictionary of Phraseological Units of the Ukrainian Language]},
  author    = {Bilonozhenko, V. M. and Hnatiuk, I. S. and Diatchuk, V. V.
               and Nerovnia, N. M. and Fedorenko, T. O.},
  publisher = {Naukova Dumka},
  address   = {Kyiv},
  year      = {2003}
}

@inproceedings{kim-etal-2025-memorization,
  title     = {Memorization or Reasoning? Exploring the Idiom Understanding of {LLM}s},
  author    = {Kim, Jisu and Shin, Youngwoo and Hwang, Uiji and Choi, Jihun
               and Xuan, Richeng and Kim, Taeuk},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.emnlp-main.1099/}
}

@inproceedings{chaplynskyi2023,
  title     = {Introducing {U}ber{T}ext 2.0: A Corpus of Modern {U}krainian at Scale},
  author    = {Chaplynskyi, Dmytro},
  booktitle = {Proceedings of the Second Ukrainian Natural Language Processing Workshop (UNLP)},
  year      = {2023},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.unlp-1.1/}
}
```
