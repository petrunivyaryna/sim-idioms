#!/usr/bin/env python3
"""Materialize the final aligned corpus `corpus/sim_idioms.jsonl`.

Step 4e of the cross-source alignment pipeline (Section 4.3). Reads the
author-curated cluster table `data/main_dataset.csv`, takes the KEEP
rows, and for each cluster pulls the matching idiom / example /
figurative_meaning records out of the populated Qdrant collection. The
output is one JSONL line per cluster in the schema consumed by
`translation/`, `evaluation/`, and `fine_tuning/`.

Per-language assembly mirrors the notebook this script replaces:

- **UK side** of a cluster collects records from `kondor_uk_en` and
  `Білоноженко` under fields `idiom` / `example` / `figurative_meaning`,
  PLUS records from `kondor_en_uk` under the `translation` field — those
  Ukrainian translations of English idioms are *also* Ukrainian idioms
  (just labelled differently in Kondor's data).
- **EN side** is the mirror.

After the scroll, `field="translation"` is renamed to `field="idiom"`
so the two contributions land in the same idiom list. Duplicates are
collapsed by lowercased text, with original `field="idiom"` records
winning over translations.

Output items keep `text` + idiom-payload fields. We drop `source` from
every item and drop `field` from non-idiom items (the field name is
already encoded in the parent key).
"""

import argparse
import collections
import json
import sys
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).parent
CORPUS_CONSTRUCTION = SCRIPT_DIR.parent
REPO_ROOT = CORPUS_CONSTRUCTION.parent

DEFAULT_INPUT = SCRIPT_DIR / "data" / "main_dataset.csv"
DEFAULT_OUTPUT = REPO_ROOT / "corpus" / "sim_idioms.jsonl"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "idioms2"
KEEP_DECISION = "KEEP"

# Logical dataset name (matches Qdrant `source` payload values) → cleaned
# CSV column that lists the cluster's idiom_ids for that source. We keep
# the logical names exactly as they appear in Qdrant payloads so the
# scroll filters below can pass them straight through.
DATASET_COLUMNS = {
    "kondor_uk_en": "kondor_uk_en_id",
    "kondor_en_uk": "kondor_en_uk_id",
    "EN_MIDAS":      "en_midas_id",
    "Білоноженко":   "bilonozhenko_id",
}

# Per-language sourcing rules. Each language gets two passes against the
# main collection: a primary one for native idiom/example/figurative_meaning,
# and a secondary one that pulls translations from the *opposite* Kondor
# half (those are still idioms in this language, just labelled differently).
LANG_DATASETS = {
    "uk": [
        {"dataset": ["kondor_uk_en", "Білоноженко"], "fields": ["idiom", "example", "figurative_meaning"]},
        {"dataset": ["kondor_en_uk"],                "fields": ["translation"]},
    ],
    "en": [
        {"dataset": ["EN_MIDAS", "kondor_en_uk"],    "fields": ["idiom", "example", "figurative_meaning"]},
        {"dataset": ["kondor_uk_en"],                "fields": ["translation"]},
    ],
}

# `translation` records become `idiom` records once aggregated per language.
FIELD_REMAP = {"translation": "idiom"}


# --- Helpers ----------------------------------------------------------------

def ensure_idx_payload_index(client, collection: str) -> None:
    """The cluster scroll uses an `idx != -1` filter to skip aggregated
    parts; that filter needs an integer index on `idx`. Idempotent — wrap
    in try/except so re-runs don't crash."""
    try:
        client.create_payload_index(
            collection_name=collection,
            field_name="idx",
            field_schema="integer",
            wait=True,
        )
    except Exception:
        pass


def parse_idiom_ids(value) -> list[str]:
    """Convert a cell that holds either NaN, an empty string, or a
    newline-separated list of idiom ids into a clean list of non-empty ids."""
    if pd.isna(value):
        return []
    return [s.strip() for s in str(value).split("\n") if s.strip()]


def query_points(client, collection: str, idiom_ids: list[str], fields: list[str]) -> dict[str, dict]:
    """Scroll every record matching (idiom_id, field) restrictions.

    `idx != -1` rejects aggregated parts that convert.py emits when an
    idiom has multi-part text (we want the individual parts, not the
    summary row).
    """
    if not idiom_ids:
        return {}
    points, _ = client.scroll(
        collection_name=collection,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(key="field", match=models.MatchAny(any=fields)),
                models.FieldCondition(key="idiom_id", match=models.MatchAny(any=idiom_ids)),
            ],
            must_not=[
                models.FieldCondition(key="idx", match=models.MatchValue(value=-1)),
            ],
        ),
        limit=1000,
        with_payload=True,
    )
    return {p.id: p.payload for p in points}


def collect_lang_points(client, collection: str, lang: str, idioms_by_dataset: dict[str, list[str]]) -> dict[str, dict]:
    """Run both scroll passes for a language and merge their results."""
    points: dict[str, dict] = {}
    for param in LANG_DATASETS[lang]:
        idiom_ids = [
            idiom_id
            for dataset in param["dataset"]
            for idiom_id in idioms_by_dataset.get(dataset, [])
        ]
        points |= query_points(client, collection, idiom_ids, param["fields"])
    return points


def dedupe_by_field(points: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """Group points by (post-rename) field, dedup by lowercased text.

    The `field == "idiom"` precedence is the notebook's logic: when the
    same surface text comes through as both an `idiom` (real Kondor entry)
    and a `translation` (mapped to `idiom` from kondor_en_uk), the real
    idiom record wins so we keep its richer payload (idiom_id, root_pos, etc).
    """
    by_field: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for payload in points.values():
        text = payload["text"].lower().strip()
        field = FIELD_REMAP.get(payload["field"], payload["field"])
        if text not in by_field[field] or payload["field"] == "idiom":
            by_field[field][text] = payload
    return by_field


def strip_metadata(payload: dict, parent_field: str) -> dict:
    """Drop `source` from every item and drop `field` from non-idiom items.

    `source` is bookkeeping (where the record came from) — not useful in
    the consumer schema. `field` is redundant when the parent key already
    names the field, except for `idiom` items where it's part of the
    canonical schema (translation/idiom distinction has already been
    collapsed but we keep the key for downstream consumers).
    """
    out = dict(payload)
    out.pop("source", None)
    if parent_field != "idiom":
        out.pop("field", None)
    return out


def build_cluster_record(client, collection: str, row) -> dict:
    """Assemble one JSONL line for a single KEEP cluster row from main_dataset.csv."""
    cluster_id = row.cluster_id.replace("ENSIM", "SIM")
    idioms_by_dataset = {
        logical: parse_idiom_ids(getattr(row, csv_col))
        for logical, csv_col in DATASET_COLUMNS.items()
    }

    cluster: dict = {"id_": cluster_id}
    for lang in ("uk", "en"):
        points = collect_lang_points(client, collection, lang, idioms_by_dataset)
        by_field = dedupe_by_field(points)
        cluster[lang] = {
            field: [strip_metadata(p, field) for p in items.values()]
            for field, items in by_field.items()
        }
    return cluster


# --- Stats (cell 17 of the notebook) ---------------------------------------

def cluster_has_idiom(cluster: dict, lang: str) -> bool:
    """Did this cluster end up with at least one true idiom record on `lang`?"""
    items = cluster.get(lang, {}).get("idiom", [])
    return any(it.get("field") == "idiom" for it in items)


def print_stats(clusters: list[dict]) -> None:
    """Mirror cell 17 — diagnostic counts that surface coverage gaps."""
    both = sum(cluster_has_idiom(c, "uk") and cluster_has_idiom(c, "en") for c in clusters)
    print(f"\nClusters with `idiom` on both UK and EN sides: {both} / {len(clusters)}")

    counts: collections.Counter = collections.Counter()
    for c in clusters:
        for field in ("example", "figurative_meaning"):
            at_least_one = 0
            for lang in ("uk", "en"):
                if field in c.get(lang, {}):
                    at_least_one += 1
                    counts[f"{lang}_{field}"] += 1
            counts[field] += int(at_least_one >= 1)
            counts[f"both_{field}"] += int(at_least_one == 2)

    for k, v in counts.most_common():
        print(f"  {k}: {v}")


# --- Main -------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                   help=f"Curated cluster table (default: {DEFAULT_INPUT})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help=f"Output JSONL — one cluster per line (default: {DEFAULT_OUTPUT})")
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL,
                   help=f"Qdrant URL (default: {DEFAULT_QDRANT_URL})")
    p.add_argument("--collection", default=DEFAULT_COLLECTION,
                   help=f"Qdrant collection name (default: {DEFAULT_COLLECTION})")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        sys.exit(2)

    client = QdrantClient(url=args.qdrant_url)
    try:
        client.count(collection_name=args.collection, exact=True)
    except Exception as e:
        print(f"Cannot reach Qdrant collection '{args.collection}' at {args.qdrant_url}: {e}",
              file=sys.stderr)
        print("Start Qdrant in Docker first — see corpus_construction README.",
              file=sys.stderr)
        sys.exit(1)

    ensure_idx_payload_index(client, args.collection)

    df = pd.read_csv(args.input)
    keep = df[df["decision"] == KEEP_DECISION].copy()
    print(f"Loaded {len(df)} clusters from {args.input.name}; {len(keep)} are KEEP")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clusters: list[dict] = []
    with open(args.output, "w", encoding="utf-8") as f:
        for row in tqdm(keep.itertuples(index=False), total=len(keep), desc="Materializing"):
            cluster = build_cluster_record(client, args.collection, row)
            f.write(json.dumps(cluster, ensure_ascii=False) + "\n")
            clusters.append(cluster)

    print(f"\nWrote {len(clusters)} clusters to {args.output}")
    print_stats(clusters)


if __name__ == "__main__":
    main()
