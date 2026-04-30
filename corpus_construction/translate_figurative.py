#!/usr/bin/env python3
"""Translate missing figurative meanings between EN and UK using Claude.

Section 4.3.3 of the thesis: many clusters in `sim_idioms.jsonl` have a
figurative meaning recorded only on one side (Bilonozhenko provides
Ukrainian meanings, MIDAS provides English, but their alignment doesn't
always cross). For each such cluster this script asks Claude Opus 4.6 to
translate the available meaning into the other language using both source
and target idioms as context, then writes the enriched corpus to
`sim_idioms_with_figurative.jsonl`.

The script is resumable — re-running with the same `--output` continues
from the last fully written record.
"""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

# `create_provider` lives under translation/providers/. Add it to sys.path so
# this script can be run from anywhere without copying the provider abstraction.
SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "translation"))

from providers import create_provider  # noqa: E402

DEFAULT_INPUT = REPO_ROOT / "corpus" / "sim_idioms.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "corpus" / "sim_idioms_with_figurative.jsonl"
DEFAULT_MODEL = "claude-opus-4-6"


PROMPT_TEMPLATE = """\
Translate the following figurative meaning of an idiom from {source_lang} to {target_lang}.
The idiom in {source_lang}: {source_idiom}
The idiom in {target_lang}: {target_idiom}

Figurative meaning to translate:
{text}

Output only the translation, nothing else."""


def get_idiom_text(lang_data: dict) -> str:
    """Extract the main idiom text from a language entry."""
    idioms = lang_data.get("idiom", [])
    for item in idioms:
        if item.get("field") == "idiom":
            return item["text"]
    return idioms[0]["text"] if idioms else ""


def has_figurative(lang_data: dict) -> bool:
    meanings = lang_data.get("figurative_meaning", [])
    return bool(meanings and any(m.get("text") for m in meanings))


def get_figurative_texts(lang_data: dict) -> list[str]:
    return [m["text"] for m in lang_data.get("figurative_meaning", []) if m.get("text")]


def translate_record(record: dict, provider) -> dict:
    """Translate missing figurative meaning for a single record. Returns updated record."""
    en = record.get("en", {})
    uk = record.get("uk", {})
    en_has = has_figurative(en)
    uk_has = has_figurative(uk)

    if en_has and not uk_has:
        # EN → UK
        if "figurative_meaning_translated" in uk:
            return record  # already translated (resume support)
        texts = get_figurative_texts(en)
        translated = []
        for text in texts:
            prompt = PROMPT_TEMPLATE.format(
                source_lang="English",
                target_lang="Ukrainian",
                source_idiom=get_idiom_text(en),
                target_idiom=get_idiom_text(uk),
                text=text,
            )
            result = provider.translate(prompt)
            translated.append({"text": result})
        record.setdefault("uk", {})["figurative_meaning_translated"] = translated

    elif uk_has and not en_has:
        # UK → EN
        if "figurative_meaning_translated" in en:
            return record  # already translated (resume support)
        texts = get_figurative_texts(uk)
        translated = []
        for text in texts:
            prompt = PROMPT_TEMPLATE.format(
                source_lang="Ukrainian",
                target_lang="English",
                source_idiom=get_idiom_text(uk),
                target_idiom=get_idiom_text(en),
                text=text,
            )
            result = provider.translate(prompt)
            translated.append({"text": result})
        record.setdefault("en", {})["figurative_meaning_translated"] = translated

    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help=f"Input JSONL with aligned clusters (default: {DEFAULT_INPUT})")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help=f"Enriched output JSONL (default: {DEFAULT_OUTPUT})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Anthropic model id (default: {DEFAULT_MODEL})")
    parser.add_argument("--api-key", default=None,
                        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)")
    parser.add_argument("--max-records", type=int, default=None,
                        help="Max records to process (for smoke tests)")
    args = parser.parse_args()

    # Load all records
    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        sys.exit(2)
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]

    # Load already-processed records for resume support
    done = {}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                has_trans = (
                    "figurative_meaning_translated" in rec.get("en", {})
                    or "figurative_meaning_translated" in rec.get("uk", {})
                )
                if has_trans:
                    done[rec["id_"]] = rec

    provider = create_provider("anthropic", model=args.model, api_key=args.api_key)

    # Figure out which records need translation
    to_process = []
    for r in records:
        en = r.get("en", {})
        uk = r.get("uk", {})
        en_has = has_figurative(en)
        uk_has = has_figurative(uk)
        needs_work = (en_has and not uk_has) or (uk_has and not en_has)
        already_done = r["id_"] in done
        if needs_work and not already_done:
            to_process.append(r)

    total_need = sum(
        1 for r in records
        if (has_figurative(r.get("en", {})) and not has_figurative(r.get("uk", {})))
        or (has_figurative(r.get("uk", {})) and not has_figurative(r.get("en", {})))
    )
    print(f"Records needing translation: {total_need}, already done: {len(done)}, remaining: {len(to_process)}")

    if args.max_records is not None:
        to_process = to_process[: args.max_records]

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Process with incremental writes — flushes after every record so an
    # interrupt loses at most one in-flight translation.
    def write_full_output():
        with open(args.output, "w") as f:
            for r in records:
                out = done.get(r["id_"], r)
                f.write(json.dumps(out, ensure_ascii=False) + "\n")

    for r in tqdm(to_process, desc="Translating"):
        try:
            updated = translate_record(r, provider)
            done[updated["id_"]] = updated
            write_full_output()
        except Exception as e:
            print(f"\nError on {r['id_']}: {e}", file=sys.stderr)
            continue

    write_full_output()
    print(f"Done. Wrote {len(records)} records to {args.output}, {len(done)} translated")


if __name__ == "__main__":
    main()
