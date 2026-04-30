#!/usr/bin/env python3
"""Find candidate Kondor↔Bilonozhenko idiom matches by vector similarity.

Step 1 of the cross-source alignment pipeline (Section 4.3.2 of the thesis).
For every Ukrainian Kondor idiom in the Qdrant collection, retrieve the
nearest Bilonozhenko idioms above a similarity threshold and write the
candidates to `data/bilonozhenko_matches_raw.csv`.

The author then reviewed these candidates manually to filter out false
positives; the curated subset is committed as `data/bilonozhenko_matches.csv`
and consumed by `build_linkage.py`.

This step is Bilonozhenko-only because MIDAS alignment was auto-only
(no manual review) and is handled inline by `build_linkage.py`.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).parent
DEFAULT_OUTPUT = SCRIPT_DIR / "data" / "bilonozhenko_matches_raw.csv"

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "idioms2"

# Source labels assigned by qdrant_idioms/convert.py.
KONDOR_SOURCE = "kondor_uk_en"
BILONOZHENKO_SOURCE = "Білоноженко"

# Similarity threshold for accepting a candidate (Section 4.3.2). Limit caps
# how many bilonozhenko candidates we surface per Kondor idiom — manual
# review is easier when each idiom has at most 10 options to inspect.
SIMILARITY_THRESHOLD = 0.9
MAX_CANDIDATES_PER_KONDOR = 10


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL,
                   help=f"Qdrant URL (default: {DEFAULT_QDRANT_URL})")
    p.add_argument("--collection", default=DEFAULT_COLLECTION,
                   help=f"Qdrant collection name (default: {DEFAULT_COLLECTION})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Output CSV with raw similarity matches")
    p.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD,
                   help=f"Cosine similarity threshold (default: {SIMILARITY_THRESHOLD})")
    p.add_argument("--limit", type=int, default=MAX_CANDIDATES_PER_KONDOR,
                   help=f"Max candidates per Kondor idiom (default: {MAX_CANDIDATES_PER_KONDOR})")
    return p.parse_args()


# --- Qdrant helpers ---------------------------------------------------------

def filter_for(source: str) -> models.Filter:
    """Filter for Ukrainian idiom records (field=idiom, lang=uk) from `source`."""
    return models.Filter(must=[
        models.FieldCondition(key="lang", match=models.MatchValue(value="uk")),
        models.FieldCondition(key="field", match=models.MatchValue(value="idiom")),
        models.FieldCondition(key="source", match=models.MatchValue(value=source)),
    ])


def scroll_all(client, collection: str, scroll_filter: models.Filter, batch_size: int = 200):
    """Stream every point matching `scroll_filter`, with vectors and payload."""
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=scroll_filter,
            with_vectors=True,
            with_payload=True,
            limit=batch_size,
            offset=offset,
        )
        if not points:
            break
        for p in points:
            yield p
        if offset is None:
            break


def fetch_figurative_meaning(client, collection: str, idiom_id: str, source: str) -> str:
    """Look up the figurative meaning of an idiom by id + source.

    Returns "" when the source has no figurative meaning recorded for that
    idiom — Bilonozhenko entries usually do but some are missing in the OCR.
    """
    flt = models.Filter(must=[
        models.FieldCondition(key="idiom_id", match=models.MatchValue(value=idiom_id)),
        models.FieldCondition(key="field", match=models.MatchValue(value="figurative_meaning")),
        models.FieldCondition(key="source", match=models.MatchValue(value=source)),
    ])
    points, _ = client.scroll(
        collection_name=collection,
        scroll_filter=flt,
        limit=1,
        with_payload=True,
    )
    return points[0].payload["text"] if points else ""


# --- Pipeline ---------------------------------------------------------------

def find_matches(client, collection: str, threshold: float, limit: int) -> list[dict]:
    """Pull every Kondor UK idiom; query vector-similar Bilonozhenko candidates.

    For each `(kondor_idiom, bilonozhenko_candidate)` pair above the
    threshold we record both ids, both texts, the similarity score, and
    the candidate's figurative meaning (so the human reviewer has the
    definition next to the surface form).
    """
    kondor_points = list(scroll_all(client, collection, filter_for(KONDOR_SOURCE)))
    print(f"  loaded {len(kondor_points)} Kondor UK idioms")

    bil_filter = filter_for(BILONOZHENKO_SOURCE)
    matches: list[dict] = []
    for p in tqdm(kondor_points, desc="Kondor → Bilonozhenko"):
        res = client.query_points(
            collection_name=collection,
            query=p.id,
            score_threshold=threshold,
            query_filter=bil_filter,
            limit=limit,
        )
        for h in res.points:
            matches.append({
                "kondor_id": p.payload["idiom_id"],
                "kondor_text": p.payload["text"],
                "target_id": h.payload["idiom_id"],
                "target_text": h.payload["text"],
                "score": h.score,
            })

    # Attach figurative meaning to each candidate. Done as a second pass so
    # the inner search loop above stays simple and traceable.
    for m in tqdm(matches, desc="Fetching figurative meanings"):
        m["figurative_meaning"] = fetch_figurative_meaning(
            client, collection, m["target_id"], BILONOZHENKO_SOURCE
        )
    return matches


def main():
    args = parse_args()
    client = QdrantClient(url=args.qdrant_url)

    try:
        client.count(collection_name=args.collection, exact=True)
    except Exception as e:
        print(f"Cannot reach Qdrant collection '{args.collection}' at {args.qdrant_url}: {e}",
              file=sys.stderr)
        print("Start Qdrant in Docker first — see corpus_construction README.", file=sys.stderr)
        sys.exit(1)

    matches = find_matches(client, args.collection, args.threshold, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matches).to_csv(args.output, index=False)
    print(f"\nWrote {len(matches)} candidate pairs to {args.output}")
    print("Next step: review them manually and save the curated subset as bilonozhenko_matches.csv")


if __name__ == "__main__":
    main()
