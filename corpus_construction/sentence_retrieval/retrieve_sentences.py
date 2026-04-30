#!/usr/bin/env python3
"""Retrieve example sentences for Ukrainian idioms from a fiction corpus.

This implements the contextual sentence retrieval described in Section 4.2
of the thesis. Given a list of Ukrainian idioms (from the Kondor dictionary
OCR output) and the UberText fiction subset, the pipeline finds sentences
in which each idiom appears, then validates with Gemini that the usage is
truly idiomatic (not a literal occurrence of the same words).

Pipeline:

    Phase A  cluster idioms by their syntactic structure (root POS +
             sorted dependency labels) and build a DependencyMatcher pattern
             per cluster.

    Phase B  run the matcher on every sentence in the corpus; collect
             (idiom, sentence) candidate pairs.

    Phase C  send the candidates to Gemini in chunks of 30 to filter out
             literal occurrences and restore punctuation.

    Phase D  drop literal/absent uses, dedup, cap to a few sentences per
             idiom, look up `kondor_id` from the populated Qdrant
             collection, and write the final per-idiom CSV.

Phases B and C are slow and Phase C costs API credits, so the script
caches Phase B's output to a JSON file and Phase C resumes per-chunk
from a CSV checkpoint. Phase D requires the Qdrant collection from
`qdrant_idioms/` to be running; without it the script can stop after
Phase C with `--skip-phase-d`.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import spacy
from google import genai
from google.genai import types
from spacy.matcher import DependencyMatcher
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).parent
CORPUS_CONSTRUCTION = SCRIPT_DIR.parent
PROMPTS_DIR = SCRIPT_DIR / "prompts"

DEFAULT_IDIOMS = CORPUS_CONSTRUCTION / "ocr" / "scanned_data" / "ukrainian_english_idioms.csv"
DEFAULT_TEXT = CORPUS_CONSTRUCTION / "dictionaries" / "ubertext_fiction.txt"
DEFAULT_OUTPUT = SCRIPT_DIR / "context_for_idioms.csv"
DEFAULT_CACHE = SCRIPT_DIR / "_phase_b_matches.json"
DEFAULT_GEMINI_CHECKPOINT = SCRIPT_DIR / "_phase_c_checkpoint.csv"

DEFAULT_MODEL = "gemini-2.5-flash"
SPACY_MODEL = "uk_core_news_md"

# Tunable processing parameters; defaults match the thesis run.
SENTENCE_CHUNK_SIZE = 100   # sentences per spaCy.pipe batch
MAX_WORDS_PER_SENTENCE = 120  # skip very long sentences (poetry, lists, ...)
GEMINI_BATCH_SIZE = 30      # records sent to Gemini per request

# Phase D parameters.
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION = "idioms2"
# Source label assigned by qdrant_idioms/convert.py for the Kondor UK→EN section.
KONDOR_UK_EN_SOURCE = "kondor_uk_en"
DEFAULT_MAX_SENTENCES_PER_IDIOM = 3

GEMINI_SANITY_PROMPT = (PROMPTS_DIR / "sanity_check.txt").read_text(encoding="utf-8").strip()


# --- Phase A: cluster idioms and build matchers -----------------------------

def extract_structure(doc) -> dict:
    """Pull the (root_pos, deps) signature out of a parsed idiom."""
    sent = list(doc.sents)[0]
    root = sent.root
    return {
        "root_lemma": root.lemma_,
        "root_pos": root.pos_,
        "deps": [(child.dep_, child.pos_, child.lemma_) for child in root.children],
    }


def cluster_idioms(nlp, idioms: list[str]) -> tuple[dict, list[tuple[str, "spacy.tokens.Doc"]]]:
    """Group idioms whose dependency tree shares (root POS, sorted dep labels).

    Returns:
        clusters — { (root_pos, sorted_deps_tuple): [idiom, ...] }
        idiom_docs — [(idiom_string, parsed_doc)] (kept so we don't reparse later)
    """
    idiom_docs = [(idiom, nlp(idiom)) for idiom in idioms]
    clusters = defaultdict(list)
    for idiom, doc in idiom_docs:
        struct = extract_structure(doc)
        key = (struct["root_pos"], tuple(sorted(d[0] for d in struct["deps"])))
        clusters[key].append(idiom)
    return clusters, idiom_docs


def build_dependency_pattern(root_pos: str, deps: tuple[str, ...]) -> list[dict]:
    """Convert a cluster signature into a spaCy DependencyMatcher pattern."""
    pattern = [{"RIGHT_ID": "root", "RIGHT_ATTRS": {"POS": root_pos}}]
    for i, dep in enumerate(deps):
        pattern.append({
            "LEFT_ID": "root",
            "REL_OP": ">",
            "RIGHT_ID": f"child_{i}",
            "RIGHT_ATTRS": {"DEP": dep},
        })
    return pattern


def build_idiom_map(nlp, idioms: list[str], root_pos: str, deps: tuple[str, ...]) -> dict[tuple, list[str]]:
    """Map (root_lemma, dep_lemmas...) -> list of idioms with that lemma signature.

    The matcher returns lemma tuples in the same order as `deps`, so this
    map lets us look up *which* concrete idioms produced any given match.
    """
    idiom_map = defaultdict(list)
    for idiom in idioms:
        doc = nlp(idiom)
        sent = list(doc.sents)[0]
        root = sent.root
        if root.pos_ != root_pos:
            continue
        children = {c.dep_: c for c in root.children}
        if not all(dep in children for dep in deps):
            continue
        key = tuple([root.lemma_] + [children[dep].lemma_ for dep in deps])
        idiom_map[key].append(idiom)
    return idiom_map


def build_matcher(nlp, clusters: dict) -> tuple[DependencyMatcher, dict]:
    """Register one DependencyMatcher pattern per cluster, return matcher + idiom maps."""
    dep_matcher = DependencyMatcher(nlp.vocab)
    idiom_maps = {}
    for (root_pos, deps), idioms in clusters.items():
        pattern_name = f"{root_pos}_{'_'.join(deps).upper()}"
        dep_matcher.add(pattern_name, [build_dependency_pattern(root_pos, deps)])
        idiom_maps[pattern_name] = build_idiom_map(nlp, idioms, root_pos, deps)
    return dep_matcher, idiom_maps


# --- Phase B: run the matcher on the corpus ---------------------------------

def run_matchers_on_doc(nlp, doc, dep_matcher, idiom_maps) -> list[dict]:
    """Find every idiom occurrence in a single parsed sentence."""
    results = []
    for match_id, token_ids in dep_matcher(doc):
        pattern = nlp.vocab.strings[match_id]
        idiom_map = idiom_maps.get(pattern)
        if not idiom_map:
            continue
        tokens = [doc[i] for i in token_ids]
        lemmas = tuple(t.lemma_ for t in tokens)
        for idiom in idiom_map.get(lemmas, []):
            results.append({"idiom": idiom, "sentence": doc.text})
    return results


def run_phase_b(nlp, sentences: list[str], dep_matcher, idiom_maps) -> list[dict]:
    """Match every cluster pattern against every sentence in the corpus."""
    matches: list[dict] = []
    total_chunks = (len(sentences) + SENTENCE_CHUNK_SIZE - 1) // SENTENCE_CHUNK_SIZE
    for chunk in tqdm(_chunked(sentences, SENTENCE_CHUNK_SIZE), total=total_chunks, desc="Phase B: matching"):
        # Skip pathologically long sentences — they're usually concatenated lists or poetry blocks.
        filtered = [s for s in chunk if len(s.split()) <= MAX_WORDS_PER_SENTENCE]
        if not filtered:
            continue
        for doc in nlp.pipe(filtered, batch_size=50):
            matches.extend(run_matchers_on_doc(nlp, doc, dep_matcher, idiom_maps))
    return matches


def _chunked(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# --- Phase C: filter with Gemini --------------------------------------------

def parse_gemini_array(text: str) -> list[dict]:
    """Pull a JSON array out of the model response, tolerating ``` fences."""
    if not text:
        return []
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\[\s*{.*}\s*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        print(f"  JSON decode error: {e}", file=sys.stderr)
        return []


def build_prompt(chunk: list[dict]) -> str:
    items = [{"id": i + 1, "idiom": row["idiom"], "sentence": row["sentence"]}
             for i, row in enumerate(chunk)]
    return GEMINI_SANITY_PROMPT.format(items_json=json.dumps(items, ensure_ascii=False, indent=2))


def run_phase_c(client, model_name: str, records: list[dict], checkpoint_path: Path) -> pd.DataFrame:
    """Send records to Gemini in batches; resume from checkpoint if present.

    The checkpoint is a CSV containing every chunk's output so far; on
    rerun we simply skip the chunks already represented.
    """
    done_chunks: set[int] = set()
    accumulated: list[dict] = []
    if checkpoint_path.exists():
        prev = pd.read_csv(checkpoint_path)
        done_chunks = set(prev["chunk_id"].astype(int).tolist())
        accumulated = prev.to_dict(orient="records")
        print(f"  resuming with {len(done_chunks)} chunks already complete")

    total_chunks = (len(records) + GEMINI_BATCH_SIZE - 1) // GEMINI_BATCH_SIZE
    for chunk_id, chunk in enumerate(
        tqdm(_chunked(records, GEMINI_BATCH_SIZE), total=total_chunks, desc="Phase C: Gemini")
    ):
        if chunk_id in done_chunks:
            continue
        prompt = build_prompt(chunk)
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, top_p=1.0, top_k=1),
            )
            parsed = parse_gemini_array(response.text)
        except Exception as e:
            print(f"  chunk {chunk_id} failed: {e}", file=sys.stderr)
            continue
        for item in parsed:
            item["chunk_id"] = chunk_id
            accumulated.append(item)
        # Flush after every chunk so an interrupted run loses at most one batch.
        pd.DataFrame(accumulated).to_csv(checkpoint_path, index=False)

    return pd.DataFrame(accumulated)


# --- Phase D: finalize per-idiom output -------------------------------------

def fetch_idiom_to_kondor_id(qdrant_url: str, collection_name: str) -> dict[str, str]:
    """Pull the `idiom_text → kondor_id` map from a populated Qdrant collection.

    The Kondor entries were inserted by `qdrant_idioms/convert.py` with
    payload fields {source, field, lang, text, idiom_id}. We scroll the
    Kondor UK→EN idiom points (`source==kondor_uk_en`, `field==idiom`) and
    collect their (`text`, `idiom_id`) pairs.

    Imported lazily so users who pass `--skip-phase-d` don't need
    qdrant-client installed.
    """
    from qdrant_client import QdrantClient, models

    client = QdrantClient(url=qdrant_url)
    flt = models.Filter(must=[
        models.FieldCondition(key="source", match=models.MatchValue(value=KONDOR_UK_EN_SOURCE)),
        models.FieldCondition(key="field", match=models.MatchValue(value="idiom")),
    ])

    mapping: dict[str, str] = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=flt,
            limit=200,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            text = payload.get("text")
            idiom_id = payload.get("idiom_id")
            if text and idiom_id:
                # First write wins — Kondor sometimes lists an idiom under
                # multiple variant entries; we keep the first row's id.
                mapping.setdefault(text, idiom_id)
        if offset is None:
            break
    return mapping


def run_phase_d(df_phase_c: pd.DataFrame, qdrant_url: str, collection_name: str,
                max_sentences: int) -> pd.DataFrame:
    """Convert per-sentence Phase C output into the per-idiom thesis format.

    Steps in order — each one drops or shapes the dataset:

      1. Keep only rows where Gemini confirmed the phrase is actually present.
      2. Keep only `usage_type == 'idiomatic'` (literal uses are noise here).
      3. Drop duplicate (idiom, sentence) — Phase B can match the same
         sentence through several cluster patterns.
      4. Cap to `max_sentences` examples per idiom.
      5. Look up `kondor_id` per idiom from the Qdrant collection and
         drop idioms that aren't in the Kondor UK→EN section.
      6. Group by idiom; join its surviving sentences with newlines so the
         final CSV is one row per idiom.
    """
    # 1-2. Filter
    df = df_phase_c[
        (df_phase_c["phrase_present"] == True)
        & (df_phase_c["usage_type"] == "idiomatic")
    ].copy()
    print(f"  after filter (phrase_present + idiomatic): {len(df)} rows")

    # 3. Dedup
    df = df.drop_duplicates(subset=["idiom", "sentence_with_punctuation"])
    print(f"  after dedup: {len(df)} rows")

    # 4. Cap per idiom — keep the first N sentences in match order.
    df = df.groupby("idiom", sort=False).head(max_sentences)
    print(f"  after cap (max {max_sentences}/idiom): {len(df)} rows")

    # 5. Attach kondor_id from Qdrant.
    print(f"  fetching kondor_id from Qdrant at {qdrant_url}...")
    idiom_to_kondor = fetch_idiom_to_kondor_id(qdrant_url, collection_name)
    print(f"  loaded {len(idiom_to_kondor)} idiom→kondor_id mappings")
    df["kondor_id"] = df["idiom"].map(idiom_to_kondor)
    n_before = len(df)
    df = df.dropna(subset=["kondor_id"])
    if n_before != len(df):
        print(f"  dropped {n_before - len(df)} rows with no Qdrant match")

    # 6. Group: one row per idiom, sentences joined with newline.
    final = (
        df.groupby(["kondor_id", "idiom"], sort=False)["sentence_with_punctuation"]
          .apply("\n".join)
          .reset_index()
          .rename(columns={"sentence_with_punctuation": "sentences"})
    )
    return final[["kondor_id", "idiom", "sentences"]]


# --- Loading -----------------------------------------------------------------

def load_idioms(path: Path) -> list[str]:
    df = pd.read_csv(path)
    if "ukrainian_idiom" not in df.columns:
        # The OCR script writes a leading unnamed-index column; pandas
        # picks it up automatically, but other CSVs may need index_col=0.
        df = pd.read_csv(path, index_col=0)
    return df["ukrainian_idiom"].dropna().drop_duplicates().tolist()


def load_corpus_sentences(path: Path) -> list[str]:
    """Read the fiction corpus as one big string and split on newlines."""
    text = path.read_text(encoding="utf-8")
    return [s.strip() for s in text.split("\n") if len(s.strip()) > 3]


# --- Main --------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--idioms", type=Path, default=DEFAULT_IDIOMS,
                   help="CSV with a `ukrainian_idiom` column (Kondor OCR output)")
    p.add_argument("--text", type=Path, default=DEFAULT_TEXT,
                   help="Plain-text Ukrainian fiction corpus (one sentence per line)")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Final filtered context CSV")
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE,
                   help="Where to cache Phase B matches (skip Phase B if present)")
    p.add_argument("--gemini-checkpoint", type=Path, default=DEFAULT_GEMINI_CHECKPOINT,
                   help="Where to checkpoint Phase C results between batches")
    p.add_argument("--api-key", default=None, help="Gemini API key (or set GEMINI_API_KEY)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name")
    p.add_argument("--skip-gemini", action="store_true",
                   help="Stop after Phase B; useful for inspecting the matcher output")
    p.add_argument("--skip-phase-d", action="store_true",
                   help="Stop after Phase C; emit per-sentence rows without kondor_id")
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL,
                   help=f"Qdrant URL (default: {DEFAULT_QDRANT_URL})")
    p.add_argument("--qdrant-collection", default=DEFAULT_QDRANT_COLLECTION,
                   help=f"Qdrant collection name (default: {DEFAULT_QDRANT_COLLECTION})")
    p.add_argument("--max-sentences-per-idiom", type=int, default=DEFAULT_MAX_SENTENCES_PER_IDIOM,
                   help=f"Cap examples per idiom in Phase D (default: {DEFAULT_MAX_SENTENCES_PER_IDIOM})")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.idioms.exists():
        print(f"Idioms file not found: {args.idioms}", file=sys.stderr)
        sys.exit(2)

    # Phase A — load idioms, parse, cluster, build matcher.
    print("Loading spaCy model...")
    nlp = spacy.load(SPACY_MODEL)

    idioms = load_idioms(args.idioms)
    print(f"Loaded {len(idioms)} unique idioms")

    print("Phase A: clustering idioms by syntactic structure")
    clusters, _ = cluster_idioms(nlp, idioms)
    print(f"  {len(clusters)} structural clusters")
    dep_matcher, idiom_maps = build_matcher(nlp, clusters)

    # Phase B — match against the corpus, with a JSON cache.
    if args.cache.exists():
        print(f"Phase B: loading cached matches from {args.cache}")
        matches = json.loads(args.cache.read_text(encoding="utf-8"))
    else:
        if not args.text.exists():
            print(f"Corpus text not found: {args.text}", file=sys.stderr)
            sys.exit(2)
        sentences = load_corpus_sentences(args.text)
        print(f"  loaded {len(sentences)} sentences from corpus")
        matches = run_phase_b(nlp, sentences, dep_matcher, idiom_maps)
        args.cache.write_text(json.dumps(matches, ensure_ascii=False), encoding="utf-8")
        print(f"  cached {len(matches)} matches to {args.cache}")

    print(f"Phase B: {len(matches)} idiom-sentence candidate pairs")

    if args.skip_gemini:
        # Surface the raw matches so the user can inspect them without paying for the API run.
        df = pd.DataFrame(matches)
        df.to_csv(args.output, index=False)
        print(f"Wrote raw matches to {args.output} (Gemini step skipped)")
        return

    # Phase C — Gemini sanity check + final write.
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY env var or pass --api-key (or use --skip-gemini)", file=sys.stderr)
        sys.exit(1)
    client = genai.Client(api_key=api_key)

    print("Phase C: validating with Gemini")
    df_phase_c = run_phase_c(client, args.model, matches, args.gemini_checkpoint)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_phase_d:
        df_phase_c.to_csv(args.output, index=False)
        print(f"\nDone (Phase D skipped). Wrote {len(df_phase_c)} per-sentence rows to {args.output}")
        return

    print("Phase D: filtering, capping, and tagging with kondor_id")
    df_final = run_phase_d(df_phase_c, args.qdrant_url, args.qdrant_collection,
                           args.max_sentences_per_idiom)
    df_final.to_csv(args.output, index=False)
    print(f"\nDone. Wrote {len(df_final)} per-idiom rows to {args.output}")


if __name__ == "__main__":
    main()
