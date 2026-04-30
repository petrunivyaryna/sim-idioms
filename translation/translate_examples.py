#!/usr/bin/env python3
"""Translate example sentences (UK→EN, EN→UK) across multiple models and prompt templates.

The script loads a JSONL corpus of idioms with example sentences, runs each
example through every selected model under each prompt template, and writes
one output JSONL per model into `--output-dir`. Re-running is safe: completed
records are detected and only the missing ones are re-translated.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from providers import create_provider

# --- Paths ------------------------------------------------------------------
# All defaults are anchored to the script location so the command works
# regardless of the current working directory.
SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = REPO_ROOT / "corpus" / "sim_idioms.jsonl"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "translated_data"
DEFAULT_FIGURATIVE = REPO_ROOT / "corpus" / "sim_idioms_with_figurative.jsonl"

LANG_MAP = {"uk": "Ukrainian", "en": "English"}

# Names of prompt templates under translation/templates/ that the pipeline
# rotates through for every record.
TEMPLATE_NAMES = ["default", "with_context"]

# Models evaluated in the thesis (Section 5.1.1). Each entry maps a Hugging
# Face / API model id to a provider class in `providers/`. Local models can
# also be served via vLLM by switching the provider to `vllm` or `vllm_server`.
MODELS = [
    {"provider": "gemini", "model": "gemini-2.5-flash"},
    {"provider": "anthropic", "model": "claude-haiku-4-5-20251001"},
    {"provider": "local", "model": "google/gemma-3-12b-it"},
    {"provider": "local", "model": "Qwen/Qwen3-30B-A3B"},
    {"provider": "local", "model": "lapa-llm/lapa-v0.1.2-instruct"},
    {"provider": "local", "model": "CohereLabs/tiny-aya-base"},
]

# Number of prompts pushed to a batched provider per call. Tunable: larger
# values use more GPU memory but improve throughput on local/vLLM models.
CHUNK_SIZE = 64


# --- CLI --------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Translate example sentences using multiple models."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="Input JSONL file")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Directory for output files")
    parser.add_argument("--max-records", type=int, default=None, help="Max records (for testing)")
    parser.add_argument("--models", default=None, help="Comma-separated model names to run (subset)")
    parser.add_argument("--api-key", default=None, help="API key (or use env vars)")
    parser.add_argument(
        "--base-url", default=None,
        help="Base URL for vllm_server provider (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--figurative", default=str(DEFAULT_FIGURATIVE),
        help="JSONL with translated figurative meanings (fallback for with_context template)",
    )
    return parser.parse_args()


# --- Helpers ----------------------------------------------------------------

def safe_name(model_id: str) -> str:
    """Derive a filesystem-safe short name from a HF model id (`org/name` → `name`)."""
    return model_id.split("/")[-1]


def load_template(name: str) -> str:
    return (SCRIPT_DIR / "templates" / f"{name}.txt").read_text(encoding="utf-8")


def get_idiom_text(lang_data: dict) -> str:
    idioms = lang_data.get("idiom", [])
    texts = [item["text"] for item in idioms if "text" in item]
    return " / ".join(texts) if texts else ""


def get_figurative_text(lang_data: dict, enriched_lang_data: dict | None = None) -> str:
    """Return the figurative meaning for a record, falling back to the
    enriched corpus if the source record doesn't have one."""
    meanings = lang_data.get("figurative_meaning", [])
    texts = [item["text"] for item in meanings if "text" in item]
    if texts:
        return " / ".join(texts)
    if enriched_lang_data:
        translated = enriched_lang_data.get("figurative_meaning_translated", [])
        texts = [item["text"] for item in translated if "text" in item]
        if texts:
            return " / ".join(texts)
    return "N/A"


def get_example_texts(lang_data: dict) -> list[str]:
    examples = lang_data.get("example", [])
    return [item["text"] for item in examples if "text" in item]


def format_prompt(template, text, record, source_lang, target_lang, enriched=None):
    """Substitute variables into a template.

    `defaultdict(str)` is intentional: any `{var}` referenced by a future
    template that we don't pass here resolves to an empty string instead of
    crashing with KeyError. Keeps templates forgiving while we iterate.
    """
    enriched_lang = (enriched or {}).get(source_lang, {})
    variables = defaultdict(
        str,
        source_lang=LANG_MAP[source_lang],
        target_lang=LANG_MAP[target_lang],
        text=text,
        idiom=get_idiom_text(record.get(source_lang, {})),
        figurative_meaning=get_figurative_text(record.get(source_lang, {}), enriched_lang),
    )
    return template.format_map(variables)


def is_record_complete(record):
    """A record counts as 'done' if its translations cover every template
    we currently run. The single-`default` case is for translate-native models
    (translategemma) which skip prompt templates entirely."""
    t = record.get("translations", {})
    if not t:
        return False
    return all(name in t for name in TEMPLATE_NAMES) or (len(t) == 1 and "default" in t)


# ---------------------------------------------------------------------------
# Sequential processing (one prompt at a time — used by API providers)
# ---------------------------------------------------------------------------

def do_translate(provider, template, text, record, src, tgt, enriched=None):
    """Dispatch a single translation through the provider, respecting its
    capabilities (translate-native model vs seq2seq vs prompt-based)."""
    if provider.is_translate_model:
        return provider.translate_direct(text, src, tgt)
    if provider.is_seq2seq:
        return provider.translate(text)
    prompt = format_prompt(template, text, record, src, tgt, enriched)
    return provider.translate(prompt)


def translate_record_sequential(record, provider, templates, enriched=None):
    """Translate every example in a record across every template, one call at a time."""
    uk_texts = get_example_texts(record.get("uk", {}))
    en_texts = get_example_texts(record.get("en", {}))
    # translate-native models ignore our prompt templates — collapse the
    # template loop to a single "default" pass.
    template_iter = {"default": None} if provider.is_translate_model else templates
    translations = {}

    for tpl_name, template in template_iter.items():
        result = {"uk_to_en": [], "en_to_uk": []}

        for text in uk_texts:
            try:
                translation = do_translate(provider, template, text, record, "uk", "en", enriched)
                result["uk_to_en"].append({"original": text, "translated": translation})
            except Exception as e:
                print(f"  Error UK→EN '{text[:50]}...': {e}", file=sys.stderr)
                result["uk_to_en"].append({"original": text, "translated": None})

        for text in en_texts:
            try:
                translation = do_translate(provider, template, text, record, "en", "uk", enriched)
                result["en_to_uk"].append({"original": text, "translated": translation})
            except Exception as e:
                print(f"  Error EN→UK '{text[:50]}...': {e}", file=sys.stderr)
                result["en_to_uk"].append({"original": text, "translated": None})

        translations[tpl_name] = result
    return translations


# ---------------------------------------------------------------------------
# Batched processing (used by vLLM providers — far higher throughput)
# ---------------------------------------------------------------------------

def _batch_translate(provider, prompts, desc):
    """Send prompts to `provider.translate_batch` in chunks of CHUNK_SIZE."""
    results = []
    n_chunks = (len(prompts) + CHUNK_SIZE - 1) // CHUNK_SIZE
    for i in tqdm(range(0, len(prompts), CHUNK_SIZE), total=n_chunks, desc=desc):
        results.extend(provider.translate_batch(prompts[i:i + CHUNK_SIZE]))
    return results


def _batch_translate_direct(provider, items, desc):
    """Same as `_batch_translate` but for translate-native models."""
    results = []
    n_chunks = (len(items) + CHUNK_SIZE - 1) // CHUNK_SIZE
    for i in tqdm(range(0, len(items), CHUNK_SIZE), total=n_chunks, desc=desc):
        results.extend(provider.translate_direct_batch(items[i:i + CHUNK_SIZE]))
    return results


def process_batched(records, provider, templates, out_f, desc, enriched_lookup=None):
    """Run all (record × template × direction × example) jobs as a single
    flat batch, then re-assemble the results into the per-record JSONL shape.

    Going flat lets the underlying engine (vLLM) saturate the GPU, instead of
    starting a new tiny batch for every record."""
    tpl_iter = {"default": None} if provider.is_translate_model else templates

    # 1. Flatten everything we want to translate into a single jobs list.
    jobs = []
    for i, record in enumerate(records):
        uk_texts = get_example_texts(record.get("uk", {}))
        en_texts = get_example_texts(record.get("en", {}))
        enriched = (enriched_lookup or {}).get(record["id_"])
        for tpl_name in tpl_iter:
            template = tpl_iter[tpl_name]
            for text in uk_texts:
                jobs.append({
                    "ri": i, "tpl": tpl_name, "dir": "uk_to_en",
                    "text": text, "src": "uk", "tgt": "en",
                    "record": record, "template": template, "enriched": enriched,
                })
            for text in en_texts:
                jobs.append({
                    "ri": i, "tpl": tpl_name, "dir": "en_to_uk",
                    "text": text, "src": "en", "tgt": "uk",
                    "record": record, "template": template, "enriched": enriched,
                })

    if not jobs:
        return

    # 2. Run inference. Two paths: translate-native models take (text, src, tgt)
    #    tuples; everyone else takes a fully-formatted prompt string.
    if provider.is_translate_model:
        items = [(j["text"], j["src"], j["tgt"]) for j in jobs]
        results = _batch_translate_direct(provider, items, desc)
    else:
        prompts = [
            format_prompt(j["template"], j["text"], j["record"], j["src"], j["tgt"], j["enriched"])
            for j in jobs
        ]
        results = _batch_translate(provider, prompts, desc)

    # 3. Reassemble: bucket each result back into translations[record][template][direction].
    all_trans = [{} for _ in records]
    for job, result in zip(jobs, results):
        ri, tpl, direction = job["ri"], job["tpl"], job["dir"]
        if tpl not in all_trans[ri]:
            all_trans[ri][tpl] = {"uk_to_en": [], "en_to_uk": []}
        all_trans[ri][tpl][direction].append({"original": job["text"], "translated": result})

    # 4. Write one JSON line per record.
    for i, record in enumerate(records):
        record_out = {
            "id_": record["id_"],
            "uk": record.get("uk", {}),
            "en": record.get("en", {}),
            "translations": all_trans[i],
        }
        out_f.write(json.dumps(record_out, ensure_ascii=False) + "\n")
    out_f.flush()
    print(f"  {desc}: wrote {len(records)} records", file=sys.stderr)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_records(input_path: Path) -> list[dict]:
    """Load corpus records that contain at least one example sentence in either language."""
    records = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if get_example_texts(rec.get("uk", {})) or get_example_texts(rec.get("en", {})):
                records.append(rec)
    return records


def load_enriched(fig_path: Path) -> dict:
    """Load the enriched corpus (idioms with translated figurative meanings),
    keyed by record id, used as a fallback by the `with_context` template."""
    if not fig_path.exists():
        return {}
    enriched = {}
    with open(fig_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                enriched[rec["id_"]] = rec
    return enriched


def select_models(requested: str | None) -> list[dict]:
    if not requested:
        return MODELS
    names = {n.strip() for n in requested.split(",")}
    selected = [m for m in MODELS if m["model"] in names or safe_name(m["model"]) in names]
    if not selected:
        print(f"No matching models for: {requested}", file=sys.stderr)
        sys.exit(1)
    return selected


def load_completed(out_path: Path) -> dict:
    """Read an existing output file and return the records that already have
    full translations, keyed by id. Used to skip work on resume."""
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if is_record_complete(rec):
                    done[rec["id_"]] = rec
    return done


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        sys.exit(2)

    records = load_records(input_path)
    if args.max_records is not None:
        records = records[: args.max_records]
    print(f"Loaded {len(records)} records with examples", file=sys.stderr)

    enriched_lookup = load_enriched(Path(args.figurative))
    if enriched_lookup:
        print(f"Loaded {len(enriched_lookup)} enriched records", file=sys.stderr)

    selected_models = select_models(args.models)
    templates = {name: load_template(name) for name in TEMPLATE_NAMES}

    for model_cfg in selected_models:
        model_id = model_cfg["model"]
        provider_name = model_cfg["provider"]
        sname = safe_name(model_id)
        out_path = output_dir / f"examples_{sname}.jsonl"

        print(f"\n{'='*60}", file=sys.stderr)
        print(f"Model: {model_id} (provider: {provider_name})", file=sys.stderr)
        print(f"Output: {out_path}", file=sys.stderr)

        # Resume: anything already fully translated in the existing file is
        # kept verbatim; only the remainder is re-run.
        done = load_completed(out_path)
        to_process = [r for r in records if r["id_"] not in done]
        print(f"Total: {len(records)}, already done: {len(done)}, remaining: {len(to_process)}", file=sys.stderr)

        if not to_process:
            print("All records done, skipping.", file=sys.stderr)
            continue

        provider = create_provider(provider_name, model_id, args.api_key, args.base_url)

        # We open the output in write mode and replay the already-done records
        # at the top so the file stays valid JSONL throughout the run.
        # If the run crashes mid-way, the next invocation finds the same done
        # records plus whatever newly completed ones were flushed.
        with open(out_path, "w", encoding="utf-8") as out_f:
            for r in records:
                if r["id_"] in done:
                    out_f.write(json.dumps(done[r["id_"]], ensure_ascii=False) + "\n")

            if provider.supports_batch:
                process_batched(to_process, provider, templates, out_f, sname, enriched_lookup)
            else:
                for record in tqdm(to_process, desc=sname):
                    try:
                        enriched = enriched_lookup.get(record["id_"])
                        trans = translate_record_sequential(record, provider, templates, enriched)
                        record_out = {
                            "id_": record["id_"],
                            "uk": record.get("uk", {}),
                            "en": record.get("en", {}),
                            "translations": trans,
                        }
                        out_f.write(json.dumps(record_out, ensure_ascii=False) + "\n")
                        out_f.flush()
                    except Exception as e:
                        print(f"\nError on {record.get('id_', '?')}: {e}", file=sys.stderr)
                        continue

        print(f"Done with {model_id}", file=sys.stderr)

        # Free GPU memory before loading the next model. No-op for API providers.
        provider.close()
        del provider

    print(f"\nAll models complete.", file=sys.stderr)


if __name__ == "__main__":
    main()
