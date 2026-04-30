#!/usr/bin/env python3
"""Compute semantic transparency scores per cluster (Section 4.4 of the thesis).

For every KEEP cluster in the populated Qdrant collection we measure how
close the cluster's idiom vectors sit to its figurative-meaning vectors
under multilingual-E5 embeddings:

- per-direction scores (`score_uk`, `score_en`): meaning-vectors in one
  language → nearest idiom-vector in the same language;
- a cross-direction `score`: all meaning vectors → nearest idiom across
  languages;
- two inter-language sanity scores (`interlang_meaning_score`,
  `interlang_idiom_score`): meanings/idioms across UK and EN — diagnostic
  rather than primary.

A cluster is flagged `is_outlier=True` when either monolingual score
exceeds a unified threshold derived from the 95th percentile of each
direction (`min(P95_uk, P95_en)` — Section 4.4). These outliers are the
~78 compositional / non-idiomatic clusters that fell into the corpus
through the dictionaries.

Side effect: this script **upserts** the `figurative_meaning_translated`
records (from `sim_idioms_with_figurative.jsonl`) into the existing
`idioms2` collection so the recommend queries can use them as positive
examples. The upsert is idempotent (point ids are derived from a stable
UUID5 of cluster_id+field+idx+text) but mutates the collection — pass
`--skip-upsert` if those records are already loaded.
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).parent
CORPUS_CONSTRUCTION = SCRIPT_DIR.parent
REPO_ROOT = CORPUS_CONSTRUCTION.parent

DEFAULT_INPUT = REPO_ROOT / "corpus" / "sim_idioms_with_figurative.jsonl"
DEFAULT_OUTPUT = SCRIPT_DIR / "sim_idioms_semantic_transparency.csv"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "idioms2"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
KEEP_DECISION = "KEEP"

# Payload indexes that the scoring queries filter on. Created idempotently —
# Qdrant ignores duplicate index requests on the same field.
PAYLOAD_INDEX_KEYS = (
    "source", "field", "lang", "idx",
    "idiom_id", "idiom_root_pos", "idiom_root", "idiom_root_lemma",
    "cluster_id", "cluster_decision",
)

# Outlier threshold (Section 4.4): take the stricter of the two
# per-direction P95s as a unified cut-off, mark clusters that exceed it
# in either direction.
OUTLIER_PERCENTILE = 0.95


# --- Phase 1: upsert translated meanings ------------------------------------

def stable_point_id(cluster_id: str, field: str, idx: int, text: str) -> str:
    """Deterministic id so re-runs are upserts, not duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{cluster_id}_{field}_{idx}_{text[:50]}"))


def upsert_translated_meanings(client, collection: str, embedder, input_path: Path) -> int:
    """For every cluster with `figurative_meaning_translated` on either side,
    embed each translated meaning and upsert it as a regular point in the
    main collection. Returns the number of points written."""
    n_written = 0
    with open(input_path, encoding="utf-8") as f:
        for line in tqdm(f, desc="Upserting translated meanings"):
            data = json.loads(line)
            cluster_id = data["id_"]
            for lang in ("uk", "en"):
                translated = data.get(lang, {}).get("figurative_meaning_translated") or []
                for idx, item in enumerate(translated):
                    text = item.get("text", "")
                    if not text:
                        continue
                    payload = dict(item) | dict(
                        cluster_id=cluster_id,
                        lang=lang,
                        field="figurative_meaning",
                        source="translation",
                        idx=idx,
                    )
                    vector = list(embedder.embed(text))[0]
                    client.upsert(
                        collection_name=collection,
                        points=[models.PointStruct(
                            id=stable_point_id(cluster_id, "figurative_meaning", idx, text),
                            vector=vector,
                            payload=payload,
                        )],
                        wait=True,
                    )
                    n_written += 1
    return n_written


def ensure_payload_indexes(client, collection: str) -> None:
    """Create keyword indexes on every payload key the scoring queries filter on.

    Qdrant raises if you re-create an existing index — wrap each call so
    the script remains idempotent.
    """
    for key in PAYLOAD_INDEX_KEYS:
        try:
            client.create_payload_index(
                collection_name=collection,
                field_name=key,
                field_schema="keyword",
                wait=True,
            )
        except Exception:
            # Index already exists — nothing to do.
            pass


# --- Phase 2: per-cluster scoring -------------------------------------------

def keep_cluster_ids(client, collection: str) -> list[str]:
    """Pull every cluster id with cluster_decision=KEEP via a payload facet."""
    facets = client.facet(
        collection_name=collection,
        key="cluster_id",
        limit=3000,
        facet_filter=models.Filter(must=[
            models.FieldCondition(
                key="cluster_decision",
                match=models.MatchValue(value=KEEP_DECISION),
            ),
        ]),
    )
    return [hit.value for hit in facets.hits]


def cluster_points(client, collection: str, cluster_id: str, field: str):
    """All points in the collection belonging to a given cluster + field."""
    points, _ = client.scroll(
        collection_name=collection,
        limit=2000,
        with_payload=["text", "lang"],
        scroll_filter=models.Filter(must=[
            models.FieldCondition(key="cluster_id", match=models.MatchValue(value=cluster_id)),
            models.FieldCondition(key="field", match=models.MatchValue(value=field)),
        ]),
    )
    return points


def recommend_top1(client, collection: str, positive_ids: list[str], target_ids: list[str]):
    """Use Qdrant's recommend API: vector centroid of `positive_ids` →
    nearest single point restricted to `target_ids`. Returns the top hit
    or None if the result set is empty."""
    res = client.query_points(
        collection_name=collection,
        query=models.RecommendQuery(recommend=models.RecommendInput(positive=positive_ids)),
        query_filter=models.Filter(must=[models.HasIdCondition(has_id=target_ids)]),
        limit=1,
        with_payload=["text", "idiom_id"],
    )
    return res.points[0] if res.points else None


def score_cluster(client, collection: str, cluster_id: str) -> dict | None:
    """Compute one row of scoring metrics for a single cluster.

    Returns None when the cluster lacks idiom or meaning records on both
    languages — those are silently skipped (matches the notebook).
    """
    points = {}
    for field in ("idiom", "figurative_meaning"):
        pp = cluster_points(client, collection, cluster_id, field)
        if not pp:
            return None
        points[field] = pp

    meaning_points = [p.id for p in points["figurative_meaning"]]
    idiom_points = [p.id for p in points["idiom"]]
    lang_meaning = {
        lang: [p.id for p in points["figurative_meaning"] if p.payload["lang"] == lang]
        for lang in ("uk", "en")
    }
    lang_idiom = {
        lang: [p.id for p in points["idiom"] if p.payload["lang"] == lang]
        for lang in ("uk", "en")
    }
    if not all(lang_meaning.values()) or not all(lang_idiom.values()):
        return None

    # Per-language: meaning centroid → nearest same-language idiom.
    same_lang = {
        lang: recommend_top1(client, collection, lang_meaning[lang], lang_idiom[lang])
        for lang in ("uk", "en")
    }
    # Per-language back-direction (used to recover meaning text per lang).
    meaning_back = {
        lang: recommend_top1(client, collection, lang_idiom[lang], lang_meaning[lang])
        for lang in ("uk", "en")
    }
    # Cross-direction: all meanings → nearest idiom (any language).
    cross = recommend_top1(client, collection, meaning_points, idiom_points)
    # Diagnostics: does UK side resemble EN side?
    interlang_meaning = recommend_top1(client, collection, lang_meaning["uk"], lang_meaning["en"])
    interlang_idiom = recommend_top1(client, collection, lang_idiom["uk"], lang_idiom["en"])

    # Skip the cluster if any required call returned nothing — happens when
    # a side has no figurative meaning or has only translated entries.
    if not all([cross, interlang_meaning, interlang_idiom, same_lang["uk"], same_lang["en"],
                meaning_back["uk"], meaning_back["en"]]):
        return None

    row = {
        "cluster_id": cluster_id,
        "figurative_meaning_uk": meaning_back["uk"].payload["text"],
        "figurative_meaning_en": meaning_back["en"].payload["text"],
        "score": cross.score,
        "score_uk": same_lang["uk"].score,
        "score_en": same_lang["en"].score,
        "interlang_meaning_score": interlang_meaning.score,
        "interlang_idiom_score": interlang_idiom.score,
    }
    # Add the closest idiom payload per language as `text_uk/idiom_id_uk` etc.
    for lang in ("uk", "en"):
        for k, v in same_lang[lang].payload.items():
            row[f"{k}_{lang}"] = v
    # Counts of records that participated in the centroid — useful for
    # filtering tiny clusters during analysis.
    row["n_idiom"] = len(points["idiom"])
    row["n_figurative_meaning"] = len(points["figurative_meaning"])
    return row


# --- Phase 3: outlier flag --------------------------------------------------

def add_outlier_flag(df: pd.DataFrame, percentile: float = OUTLIER_PERCENTILE) -> pd.DataFrame:
    """Mark clusters whose monolingual score exceeds the unified P95 threshold.

    The unified threshold is the **stricter** of the two per-direction
    P95s — using the looser one would let too many borderline EN clusters
    through (Ukrainian vectors are systematically higher because they
    come from a smaller, denser idiom set).
    """
    threshold_uk = df["score_uk"].quantile(percentile)
    threshold_en = df["score_en"].quantile(percentile)
    threshold = min(threshold_uk, threshold_en)
    df["is_outlier"] = (df["score_en"] > threshold) | (df["score_uk"] > threshold)
    print(f"  P{int(percentile*100)} score_uk: {threshold_uk:.4f}, "
          f"P{int(percentile*100)} score_en: {threshold_en:.4f} "
          f"→ unified threshold: {threshold:.4f}")
    print(f"  outliers: {int(df['is_outlier'].sum())} / {len(df)}")
    return df


# --- Main -------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                   help="JSONL with figurative_meaning_translated entries")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Output CSV with per-cluster transparency scores")
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL)
    p.add_argument("--collection", default=DEFAULT_COLLECTION)
    p.add_argument("--skip-upsert", action="store_true",
                   help="Skip the upsert of translated meanings (Phase 1)")
    p.add_argument("--outlier-percentile", type=float, default=OUTLIER_PERCENTILE,
                   help=f"Percentile per direction to derive the outlier threshold (default: {OUTLIER_PERCENTILE})")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.input.exists() and not args.skip_upsert:
        print(f"Input not found: {args.input}", file=sys.stderr)
        print("Pass --skip-upsert if translated meanings are already loaded into Qdrant.",
              file=sys.stderr)
        sys.exit(2)

    client = QdrantClient(url=args.qdrant_url)
    try:
        client.count(collection_name=args.collection, exact=True)
    except Exception as e:
        print(f"Cannot reach Qdrant collection '{args.collection}' at {args.qdrant_url}: {e}",
              file=sys.stderr)
        sys.exit(1)

    if not args.skip_upsert:
        print(f"\n=== Phase 1: upsert translated meanings into '{args.collection}' ===")
        embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
        n = upsert_translated_meanings(client, args.collection, embedder, args.input)
        print(f"  wrote {n} translated-meaning points")

        print(f"\n=== Phase 2a: payload indexes ===")
        ensure_payload_indexes(client, args.collection)

    print(f"\n=== Phase 2b: collect KEEP cluster ids ===")
    cluster_ids = keep_cluster_ids(client, args.collection)
    print(f"  found {len(cluster_ids)} KEEP clusters")

    print(f"\n=== Phase 2c: score each cluster ===")
    rows = []
    skipped = 0
    for cid in tqdm(cluster_ids, desc="Scoring clusters"):
        row = score_cluster(client, args.collection, cid)
        if row is None:
            skipped += 1
            continue
        rows.append(row)
    print(f"  scored {len(rows)} clusters, skipped {skipped} (missing idiom or meaning on a side)")

    print(f"\n=== Phase 3: outlier flag ===")
    df = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    df = add_outlier_flag(df, args.outlier_percentile)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nWrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
