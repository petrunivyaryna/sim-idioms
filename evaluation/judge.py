#!/usr/bin/env python3
"""LLM-as-a-judge scoring of model translations.

Reads a translation output file produced by `translation/translate_examples.py`,
flattens it into per-sentence judging jobs, and scores each translation with
Gemini 2.5 Flash following the 3-point rubric described in Section 5.1.3 of
the thesis. Results are written incrementally to a CSV in `judge_scores/`.

The script is resumable: re-running with the same `--output` continues from
where the previous run stopped (judging is the slowest and most expensive
step in the pipeline, so this matters in practice).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
PROMPTS_DIR = SCRIPT_DIR / "prompts"

JUDGE_MODEL = "gemini-2.5-flash"
TEMPLATE_NAMES = ["default", "with_context"]


# --- CLI --------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Score model translations with an LLM-as-a-judge."
    )
    p.add_argument("--input", required=True, type=Path,
                   help="Translation output JSONL (e.g. translation/translated_data/examples_<model>.jsonl)")
    p.add_argument("--direction", required=True, choices=["uk_to_en", "en_to_uk"],
                   help="Which translation direction to score")
    p.add_argument("--output", required=True, type=Path,
                   help="Output CSV path (e.g. judge_scores/<model>_<direction>.csv)")
    p.add_argument("--model-name", default=None,
                   help="Short model name to record in the CSV (defaults to the input filename stem after 'examples_')")
    p.add_argument("--api-key", default=None,
                   help="Gemini API key (or set GEMINI_API_KEY env var)")
    p.add_argument("--max-records", type=int, default=None,
                   help="Limit to N source records (for smoke tests)")
    p.add_argument("--save-every", type=int, default=20,
                   help="Flush partial results to CSV every N judgments")
    return p.parse_args()


# --- Helpers ----------------------------------------------------------------

def normalize_list(x) -> str:
    """Format a list/string/None as a single human-readable prompt string.

    The judge prompt expects each variable as a string. Lists are joined with
    "; ", missing values become the literal "null" so the model sees explicit
    absence rather than an empty slot.
    """
    if x is None:
        return "null"
    if isinstance(x, str):
        return x.strip() or "null"
    if isinstance(x, list):
        parts = [str(item).strip() for item in x if item is not None]
        parts = [p for p in parts if p]
        return "; ".join(parts) if parts else "null"
    s = str(x).strip()
    return s or "null"


def parse_llm_json(text: str) -> dict:
    """Pull a JSON object out of the model's response.

    The model is instructed to return only JSON but occasionally wraps it in
    code fences or surrounding text — slicing between the first '{' and last
    '}' tolerates that.
    """
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text[:200]!r}")
    return json.loads(text[start:end + 1])


def derive_model_name(input_path: Path) -> str:
    """Convert `examples_gemma-3-12b-it.jsonl` -> `gemma-3-12b-it`."""
    stem = input_path.stem
    return stem[len("examples_"):] if stem.startswith("examples_") else stem


# --- Data loading -----------------------------------------------------------

def load_translation_jobs(input_path: Path, direction: str, model_name: str) -> list[dict]:
    """Flatten the translation JSONL into a list of judging jobs.

    Each record in the input has translations for two prompt templates
    (`default`, `with_context`) and two directions (`uk_to_en`, `en_to_uk`).
    For the requested direction we emit one job per (record × template ×
    sentence) — that's exactly what gets scored.
    """
    jobs = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            translations = rec.get("translations") or {}

            uk_idiom = [it["text"] for it in (rec.get("uk", {}).get("idiom") or []) if "text" in it]
            en_idiom = [it["text"] for it in (rec.get("en", {}).get("idiom") or []) if "text" in it]
            uk_meaning = [it["text"] for it in (rec.get("uk", {}).get("figurative_meaning") or []) if "text" in it]
            en_meaning = [it["text"] for it in (rec.get("en", {}).get("figurative_meaning") or []) if "text" in it]

            for tpl_name in TEMPLATE_NAMES:
                tpl = translations.get(tpl_name)
                if not tpl:
                    continue
                for item in tpl.get(direction, []):
                    src = item.get("original")
                    tgt = item.get("translated")
                    if not src or not tgt:
                        continue
                    jobs.append({
                        "cluster_id": rec["id_"],
                        "model": model_name,
                        "prompt_type": "default" if tpl_name == "default" else "with context",
                        "lang": direction,
                        "source_text": src,
                        "translated_text": tgt,
                        "uk_idiom": uk_idiom,
                        "en_idiom": en_idiom,
                        "uk_meaning": uk_meaning,
                        "en_meaning": en_meaning,
                    })
    return jobs


# --- Resume -----------------------------------------------------------------

def load_done_keys(output_path: Path, direction: str) -> set[tuple]:
    """Read existing output CSV (if any) and return the set of judgment keys
    already produced. A judgment is identified by (cluster_id, prompt_type,
    source_text) — `source_text` is needed because one cluster can contain
    several example sentences that all share an `id_`.

    The CSV stores the source text in different columns depending on
    direction (UK→EN puts it in `ukrainian_sentence`; EN→UK in
    `english_sentence`), so we pick the right one explicitly.
    """
    if not output_path.exists():
        return set()
    df = pd.read_csv(output_path)
    if df.empty:
        return set()
    src_col = "ukrainian_sentence" if direction == "uk_to_en" else "english_sentence"
    return {
        (str(row["cluster_id"]), str(row["prompt_type"]), str(row.get(src_col, "")))
        for _, row in df.iterrows()
    }


# --- Judging ----------------------------------------------------------------

def load_prompt(direction: str) -> str:
    name = "uk_to_en.txt" if direction == "uk_to_en" else "en_to_uk.txt"
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def build_prompt_vars(job: dict) -> dict:
    """Map a job to the {src, tgt, idiom, meaning, gld} variables that the
    prompt template expects. The mapping is asymmetric by direction:

    - UK→EN: source=Ukrainian, target=English; idiom is the Ukrainian one;
      meaning falls back to English if Ukrainian is missing; the English
      idiom list is the "golden" reference rendering.
    - EN→UK: mirror of the above.
    """
    if job["lang"] == "uk_to_en":
        meaning = job["uk_meaning"] or job["en_meaning"]
        return {
            "src": job["source_text"],
            "tgt": job["translated_text"],
            "idiom": normalize_list(job["uk_idiom"]),
            "meaning": normalize_list(meaning),
            "gld": normalize_list(job["en_idiom"]),
        }
    else:
        meaning = job["en_meaning"] or job["uk_meaning"]
        return {
            "src": job["source_text"],
            "tgt": job["translated_text"],
            "idiom": normalize_list(job["en_idiom"]),
            "meaning": normalize_list(meaning),
            "gld": normalize_list(job["uk_idiom"]),
        }


def judge_one(client, prompt_template: str, job: dict, max_retries: int = 3) -> dict | None:
    """Send a single job to the judge and parse the JSON response.

    Retries transient failures a few times with a short backoff. If parsing
    still fails after retries the caller logs the job to stderr and skips it
    rather than aborting the whole run.
    """
    prompt = prompt_template.format(**build_prompt_vars(job))
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0),
            )
            return parse_llm_json(resp.text)
        except Exception as e:
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    print(f"  judge failed for {job['cluster_id']} after {max_retries} attempts: {last_err}", file=sys.stderr)
    return None


def assemble_row(job: dict, judgment: dict) -> dict:
    """Combine the judge's verdict with the job metadata into one CSV row.

    Schema and column order match the existing artifacts in `judge_scores/`
    so that re-runs of this script append cleanly to (or fully reproduce) the
    files that back the thesis evaluation:

      score, mapped_phrase_in_tgt, meaning_preserved,
      uses_english_idiom (UK→EN) | uses_ukrainian_idiom (EN→UK),
      reasoning, ukrainian_idiom, en_idioms, ukrainian_sentence,
      english_sentence, idiom_meaning, prompt_type, model, cluster_id, lang
    """
    is_uk_to_en = job["lang"] == "uk_to_en"
    uses_key = "uses_english_idiom" if is_uk_to_en else "uses_ukrainian_idiom"

    return {
        "score": judgment.get("score"),
        "mapped_phrase_in_tgt": judgment.get("mapped_phrase_in_tgt", ""),
        "meaning_preserved": judgment.get("meaning_preserved"),
        uses_key: judgment.get(uses_key),
        "reasoning": judgment.get("reasoning", ""),
        "ukrainian_idiom": normalize_list(job["uk_idiom"]),
        "en_idioms": normalize_list(job["en_idiom"]),
        "ukrainian_sentence": job["source_text"] if is_uk_to_en else job["translated_text"],
        "english_sentence": job["translated_text"] if is_uk_to_en else job["source_text"],
        "idiom_meaning": normalize_list(job["uk_meaning"] or job["en_meaning"]) if is_uk_to_en
                         else normalize_list(job["en_meaning"] or job["uk_meaning"]),
        "prompt_type": job["prompt_type"],
        "model": job["model"],
        "cluster_id": job["cluster_id"],
        "lang": job["lang"],
    }


# Explicit column order so re-runs produce CSVs identical in shape to the
# existing artifacts in judge_scores/ (one direction-specific column).
COLUMN_ORDER_UK_TO_EN = [
    "score", "mapped_phrase_in_tgt", "meaning_preserved", "uses_english_idiom",
    "reasoning", "ukrainian_idiom", "en_idioms", "ukrainian_sentence",
    "english_sentence", "idiom_meaning", "prompt_type", "model", "cluster_id", "lang",
]
COLUMN_ORDER_EN_TO_UK = [
    "score", "mapped_phrase_in_tgt", "meaning_preserved", "uses_ukrainian_idiom",
    "reasoning", "ukrainian_idiom", "en_idioms", "ukrainian_sentence",
    "english_sentence", "idiom_meaning", "prompt_type", "model", "cluster_id", "lang",
]


def save_results(results: list[dict], output_path: Path, direction: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cols = COLUMN_ORDER_UK_TO_EN if direction == "uk_to_en" else COLUMN_ORDER_EN_TO_UK
    df = pd.DataFrame(results)
    # Reindex to enforce column order; missing columns become NaN (shouldn't happen).
    df = df.reindex(columns=cols)
    df.to_csv(output_path, index=False)


# --- Main -------------------------------------------------------------------

def main():
    args = parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY env var or pass --api-key", file=sys.stderr)
        sys.exit(1)

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        sys.exit(2)

    model_name = args.model_name or derive_model_name(args.input)

    # 1. Build the job list
    jobs = load_translation_jobs(args.input, args.direction, model_name)
    if args.max_records is not None:
        # Limit by source records, not jobs — keeps templates × sentences balanced
        seen_ids = []
        kept = []
        for job in jobs:
            if job["cluster_id"] not in seen_ids:
                if len(seen_ids) >= args.max_records:
                    break
                seen_ids.append(job["cluster_id"])
            kept.append(job)
        jobs = kept

    # 2. Skip already-judged rows (resume)
    done_keys = load_done_keys(args.output, args.direction)
    pending = [j for j in jobs if (str(j["cluster_id"]), j["prompt_type"], j["source_text"]) not in done_keys]
    print(f"Total jobs: {len(jobs)}, already done: {len(done_keys)}, pending: {len(pending)}", file=sys.stderr)
    if not pending:
        print("Nothing to do.", file=sys.stderr)
        return

    # 3. Initialise judge and load existing results so we keep them in the output
    client = genai.Client(api_key=api_key)
    prompt_template = load_prompt(args.direction)
    results: list[dict] = []
    if args.output.exists():
        results = pd.read_csv(args.output).to_dict(orient="records")

    # 4. Score
    for i, job in enumerate(tqdm(pending, desc=f"{model_name} {args.direction}")):
        judgment = judge_one(client, prompt_template, job)
        if judgment is None:
            continue
        results.append(assemble_row(job, judgment))
        if (i + 1) % args.save_every == 0:
            save_results(results, args.output, args.direction)

    save_results(results, args.output, args.direction)
    print(f"Done. Wrote {len(results)} rows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
