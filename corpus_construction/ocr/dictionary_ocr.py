#!/usr/bin/env python3
"""OCR scanned phraseological dictionaries with Gemini.

Two source dictionaries are supported (Section 4.1 of the thesis):

- **bilonozhenko** — "Phraseological Units of the Ukrainian Language"
  (Bilonozhenko et al., 2003). Single OCR pass with one prompt; output is a
  TSV with columns `idiom`, `figurative_meaning`, `example`.

- **kondor** — "Ukrainian-English and English-Ukrainian Phraseological
  Dictionary" (Horot et al., 2024). Two passes, because the PDF is split
  into a UK→EN section followed by an EN→UK section: the first
  `KONDOR_UK_EN_CHUNKS` chunks use the UK→EN prompt, the rest use the
  EN→UK prompt. Output is two CSVs.

The pipeline is identical for both: split the PDF into fixed-size chunks
(so each Gemini request stays within input limits), upload each chunk to
the Files API, ask Gemini for structured output, then merge the per-chunk
results.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from PyPDF2 import PdfReader, PdfWriter
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL = "gemini-2.5-flash"
PROMPTS_DIR = SCRIPT_DIR / "prompts"

# The Kondor PDF starts with a UK→EN section and ends with an EN→UK
# section. With pages_per_chunk=10, the boundary falls at chunk index 12.
KONDOR_UK_EN_CHUNKS = 12


# --- Configuration per dictionary -------------------------------------------

DICTIONARIES = {
    "bilonozhenko": {
        "pdf": "bilonozhenko_dictionary.pdf",
        "chunks_dir": "chunks_bilonozhenko",
        "pages_per_chunk": 25,
        "prompt": "bilonozhenko_ocr_prompt.txt",
        "output": "ukrainian_idioms_bilonozhenko.tsv",
        "format": "tsv",
    },
    "kondor": {
        "pdf": "kondor_dictionary.pdf",
        "chunks_dir": "chunks_kondor",
        "pages_per_chunk": 10,
        "uk_en_prompt": "kondor_ocr_prompt_uk_en.txt",
        "en_uk_prompt": "kondor_ocr_prompt_en_uk.txt",
        "uk_en_output": "ukrainian_english_idioms.csv",
        "en_uk_output": "english_ukrainian_idioms.csv",
        "format": "json",
    },
}


# --- PDF splitting ----------------------------------------------------------

def split_pdf_into_chunks(input_path: Path, output_dir: Path, pages_per_chunk: int) -> list[Path]:
    """Split a PDF into fixed-size chunks; reuses an existing chunked output if present.

    Re-using avoids re-running PyPDF2 on every script invocation. We only
    rebuild when the chunk count would change (i.e. someone changed
    `pages_per_chunk`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(input_path))
    total_pages = len(reader.pages)
    expected_chunks = (total_pages + pages_per_chunk - 1) // pages_per_chunk

    existing = sorted(output_dir.glob("slov_part_*.pdf"))
    if len(existing) == expected_chunks:
        print(f"  found {len(existing)} chunks in {output_dir}, reusing")
        return existing

    print(f"  splitting {total_pages} pages into chunks of {pages_per_chunk}")
    chunk_paths = []
    for chunk_idx, start in enumerate(range(0, total_pages, pages_per_chunk)):
        end = min(start + pages_per_chunk, total_pages)
        writer = PdfWriter()
        for page_num in range(start, end):
            writer.add_page(reader.pages[page_num])
        chunk_path = output_dir / f"slov_part_{chunk_idx}.pdf"
        with open(chunk_path, "wb") as f:
            writer.write(f)
        chunk_paths.append(chunk_path)
    print(f"  created {len(chunk_paths)} chunks in {output_dir}")
    return chunk_paths


# --- Gemini OCR -------------------------------------------------------------

def ocr_chunk(client, model_name: str, chunk_path: Path, prompt: str, chunk_idx: int) -> str:
    """Upload a single chunk PDF to Gemini and return the raw text response."""
    uploaded = client.files.upload(
        file=str(chunk_path),
        config=types.UploadFileConfig(
            mime_type="application/pdf",
            display_name=f"part_{chunk_idx}",
        ),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=[uploaded, prompt],
    )
    return (response.text or "").strip()


def strip_code_fence(text: str, fence: str) -> str:
    """Gemini sometimes wraps its structured output in ```tsv / ```json fences."""
    text = text.strip()
    text = text.removeprefix(f"```{fence}").removeprefix("```").removesuffix("```")
    return text.strip()


# --- Per-format processing --------------------------------------------------

def process_tsv_chunks(client, model_name: str, chunk_paths: list[Path], prompt: str) -> str:
    """Run OCR on every chunk and merge their TSVs.

    The first chunk's header is kept; subsequent chunks contribute body
    rows only — otherwise the merged TSV would have the header repeated
    every chunk_size pages.
    """
    merged_lines: list[str] = []
    for idx, chunk in enumerate(tqdm(chunk_paths, desc="OCR chunks (TSV)")):
        text = ocr_chunk(client, model_name, chunk, prompt, idx)
        lines = [line for line in strip_code_fence(text, "tsv").splitlines() if line.strip()]
        if not lines:
            continue
        merged_lines.extend(lines if idx == 0 else lines[1:])
    return "\n".join(merged_lines)


def process_json_chunks(client, model_name: str, chunk_paths: list[Path], prompt: str, desc: str) -> list[dict]:
    """Run OCR on every chunk; each chunk returns a JSON list of records."""
    results: list[dict] = []
    for idx, chunk in enumerate(tqdm(chunk_paths, desc=desc)):
        try:
            text = strip_code_fence(ocr_chunk(client, model_name, chunk, prompt, idx), "json")
            data = json.loads(text)
            if isinstance(data, list):
                results.extend(data)
        except Exception as e:
            # OCR errors on individual chunks shouldn't kill the whole run —
            # log and continue, the user can re-process the offending chunk.
            print(f"  error on chunk {idx}: {e}", file=sys.stderr)
    return results


def write_kondor_csv(records: list[dict], translations_col: str, output_path: Path) -> None:
    """Convert Kondor's list-of-dicts into a CSV; flatten the list field with `; `."""
    df = pd.DataFrame(records)
    if translations_col in df.columns:
        df[translations_col] = df[translations_col].apply(
            lambda lst: "; ".join(lst) if isinstance(lst, list) else str(lst)
        )
    df.to_csv(output_path, index=False)


# --- Per-dictionary entry points -------------------------------------------

def run_bilonozhenko(client, model_name: str, dictionaries_dir: Path, scanned_data_dir: Path, ocr_dir: Path) -> None:
    cfg = DICTIONARIES["bilonozhenko"]
    pdf_path = dictionaries_dir / cfg["pdf"]
    chunks_dir = ocr_dir / cfg["chunks_dir"]
    output_path = scanned_data_dir / cfg["output"]

    if not pdf_path.exists():
        print(f"Source PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(2)

    print(f"=== {cfg['pdf']} ===")
    chunks = split_pdf_into_chunks(pdf_path, chunks_dir, cfg["pages_per_chunk"])
    prompt = (PROMPTS_DIR / cfg["prompt"]).read_text(encoding="utf-8")
    final_tsv = process_tsv_chunks(client, model_name, chunks, prompt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(final_tsv, encoding="utf-8")
    n_entries = max(len(final_tsv.splitlines()) - 1, 0)
    print(f"  wrote {n_entries} entries -> {output_path}")


def run_kondor(client, model_name: str, dictionaries_dir: Path, scanned_data_dir: Path, ocr_dir: Path) -> None:
    cfg = DICTIONARIES["kondor"]
    pdf_path = dictionaries_dir / cfg["pdf"]
    chunks_dir = ocr_dir / cfg["chunks_dir"]

    if not pdf_path.exists():
        print(f"Source PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(2)

    print(f"=== {cfg['pdf']} ===")
    chunks = split_pdf_into_chunks(pdf_path, chunks_dir, cfg["pages_per_chunk"])
    uk_en_prompt = (PROMPTS_DIR / cfg["uk_en_prompt"]).read_text(encoding="utf-8")
    en_uk_prompt = (PROMPTS_DIR / cfg["en_uk_prompt"]).read_text(encoding="utf-8")

    # Section split inside the PDF — see `KONDOR_UK_EN_CHUNKS` constant.
    uk_en_chunks = chunks[:KONDOR_UK_EN_CHUNKS]
    en_uk_chunks = chunks[KONDOR_UK_EN_CHUNKS:]

    print(f"--- UK→EN section ({len(uk_en_chunks)} chunks) ---")
    uk_en_records = process_json_chunks(client, model_name, uk_en_chunks, uk_en_prompt, "OCR UK→EN")
    write_kondor_csv(uk_en_records, "english_translations", scanned_data_dir / cfg["uk_en_output"])
    print(f"  wrote {len(uk_en_records)} entries -> {cfg['uk_en_output']}")

    print(f"--- EN→UK section ({len(en_uk_chunks)} chunks) ---")
    en_uk_records = process_json_chunks(client, model_name, en_uk_chunks, en_uk_prompt, "OCR EN→UK")
    write_kondor_csv(en_uk_records, "ukrainian_translations", scanned_data_dir / cfg["en_uk_output"])
    print(f"  wrote {len(en_uk_records)} entries -> {cfg['en_uk_output']}")


# --- Main -------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dictionary", required=True, choices=["bilonozhenko", "kondor", "all"],
                   help="Which dictionary to OCR")
    p.add_argument("--dictionaries-dir", type=Path,
                   default=SCRIPT_DIR.parent / "dictionaries",
                   help="Directory containing the source PDFs")
    p.add_argument("--output-dir", type=Path,
                   default=SCRIPT_DIR / "scanned_data",
                   help="Directory for the structured OCR outputs")
    p.add_argument("--api-key", default=None,
                   help="Gemini API key (or set GEMINI_API_KEY)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Gemini model name (default: {DEFAULT_MODEL})")
    return p.parse_args()


def main():
    args = parse_args()
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY env var or pass --api-key", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    print(f"Initialized client for {args.model}")

    if args.dictionary in ("bilonozhenko", "all"):
        run_bilonozhenko(client, args.model, args.dictionaries_dir, args.output_dir, SCRIPT_DIR)
    if args.dictionary in ("kondor", "all"):
        run_kondor(client, args.model, args.dictionaries_dir, args.output_dir, SCRIPT_DIR)


if __name__ == "__main__":
    main()
