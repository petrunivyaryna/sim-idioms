#!/usr/bin/env python3
"""Build the cross-source linkage graph and produce raw cluster annotations.

Step 3 of the cross-source alignment pipeline (Section 4.3). Combines two
sources of cross-source idiom edges:

- **Automatic vector matching** between Ukrainian/English Kondor and MIDAS
  using the embeddings in the main `idioms2` collection. A pair becomes an
  edge if cosine similarity exceeds 0.9 (or 0.95 for closed-class POS) AND
  the two payload texts share substring overlap (`MatchText`).

- **Curated manual matches** loaded from `data/bilonozhenko_matches.csv`
  (the human-reviewed Kondor↔Bilonozhenko pairs from `find_cross_matches.py`).

All edges are stored as records in a separate `linkage_en` Qdrant collection,
then loaded into a NetworkX graph. Connected components become clusters
(`ENSIM-<i>`). For each cluster we build a wide cluster row aggregating
idioms from all four sources and write `data/main_dataset_raw.csv` for the
author to annotate (KEEP / UNLINK).

Note on MIDAS: there is no manual MIDAS review. The Kondor↔MIDAS linkage
comes purely from the automatic step above.
"""

import argparse
import sys
import uuid
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd
from qdrant_client import QdrantClient, models
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_MAIN_COLLECTION = "idioms2"
DEFAULT_LINK_COLLECTION = "linkage_en"
DEFAULT_BIL_MATCHES = DATA_DIR / "bilonozhenko_matches.csv"
DEFAULT_OUTPUT = DATA_DIR / "main_dataset_raw.csv"

# Source labels assigned by qdrant_idioms/convert.py.
SOURCE_KONDOR_UK_EN = "kondor_uk_en"
SOURCE_KONDOR_EN_UK = "kondor_en_uk"
SOURCE_EN_MIDAS = "EN_MIDAS"
SOURCE_BILONOZHENKO = "Білоноженко"

# Closed-class POS get the stricter threshold — they're more likely to align
# spuriously across unrelated idioms (e.g. lots of idioms have a NOUN root
# but mean different things).
THRESHOLD_OPEN = 0.9
THRESHOLD_CLOSED = 0.95
OPEN_POS = {"VERB", "NOUN", "ADJ", "ADP", "ADV", "PROPN"}

# Auto-matching pairs: (pattern source/field, target source/field).
# Each pattern point is queried against all target points; matches become
# edges. Three of these are MIDAS↔Kondor, the fourth is Kondor UK↔EN.
AUTO_MATCH_PAIRS = [
    ({"source": SOURCE_EN_MIDAS, "field": "idiom"},
     {"source": SOURCE_KONDOR_EN_UK, "field": "idiom"}),
    ({"source": SOURCE_EN_MIDAS, "field": "idiom"},
     {"source": SOURCE_KONDOR_UK_EN, "field": "translation"}),
    ({"source": SOURCE_KONDOR_EN_UK, "field": "idiom"},
     {"source": SOURCE_EN_MIDAS, "field": "idiom"}),
    ({"source": SOURCE_KONDOR_EN_UK, "field": "idiom"},
     {"source": SOURCE_KONDOR_UK_EN, "field": "translation"}),
]


# --- Qdrant helpers ---------------------------------------------------------

def filter_for(spec: dict) -> models.Filter:
    """Build a multi-key match filter from a {key: value} dict."""
    return models.Filter(must=[
        models.FieldCondition(key=k, match=models.MatchValue(value=v))
        for k, v in spec.items()
    ])


def edge_id_from_pair(idiom_id1: str, idiom_id2: str) -> uuid.UUID:
    """Deterministic UUID for a (idiom_id1, idiom_id2) edge.

    Lets re-runs idempotently re-upload the same edges without duplicating
    them — Qdrant treats identical ids as upserts.
    """
    return uuid.uuid5(uuid.NAMESPACE_DNS, f"{idiom_id1}_{idiom_id2}_{idiom_id1}")


def make_edge(p_id, q_id, idiom_id1, idiom_id2, reason) -> models.PointStruct:
    return models.PointStruct(
        payload=dict(uuid1=p_id, uuid2=q_id,
                     idiom_id1=idiom_id1, idiom_id2=idiom_id2, reason=reason),
        vector={},
        id=str(edge_id_from_pair(idiom_id1, idiom_id2)),
    )


def reset_link_collection(client, name: str) -> None:
    """Delete + recreate the linkage collection so we never mix old + new edges."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(collection_name=name)
    print(f"  collection '{name}' (re)created")


# --- Phase 1: automatic vector matching -------------------------------------

def run_auto_matching(client, main_collection: str, link_collection: str) -> None:
    """For each (pattern, target) pair, search nearest neighbours of every
    pattern point and upload accepted neighbours as edges.

    The inner loop pulls 20 pattern points at a time, batches their queries
    with `query_batch_points`, and applies a per-point threshold based on
    the pattern's `idiom_root_pos`. The `MatchText` filter forces the
    candidate's text to share a substring with the pattern's text — this
    rejects matches that are vector-similar but lexically unrelated
    (a common failure mode for short idioms with one anchor word).
    """
    for pattern_spec, target_spec in AUTO_MATCH_PAIRS:
        reason = f"fts_en-{pattern_spec['source']}-{target_spec['source']}"
        desc = f"{pattern_spec} -> {target_spec}"
        pattern_filter = filter_for(pattern_spec)
        target_filter = filter_for(target_spec)

        n = client.count(collection_name=main_collection, count_filter=pattern_filter).count
        offset = None
        with tqdm(total=n, desc=desc) as pbar:
            while True:
                results, offset = client.scroll(
                    collection_name=main_collection,
                    limit=20,
                    scroll_filter=pattern_filter,
                    with_vectors=True,
                    offset=offset,
                )
                if not results:
                    break

                nearest = client.query_batch_points(
                    collection_name=main_collection,
                    requests=[
                        models.QueryRequest(
                            query=p.vector,
                            limit=50,
                            score_threshold=THRESHOLD_OPEN if p.payload["idiom_root_pos"] in OPEN_POS else THRESHOLD_CLOSED,
                            filter=models.Filter(
                                must=target_filter.must + [
                                    models.FieldCondition(
                                        key="text",
                                        match=models.MatchText(text=p.payload["text"]),
                                    ),
                                ],
                            ),
                            with_payload=True,
                        )
                        for p in results
                    ],
                )

                edges = []
                for p, candidates in zip(results, nearest):
                    for c in candidates.points:
                        edges.append(make_edge(
                            p_id=p.id, q_id=c.id,
                            idiom_id1=p.payload["idiom_id"],
                            idiom_id2=c.payload["idiom_id"],
                            reason=reason,
                        ))
                if edges:
                    client.upload_points(collection_name=link_collection, points=edges, wait=True)
                pbar.update(len(results))
                if offset is None:
                    break


# --- Phase 2: curated manual matches ---------------------------------------

def add_curated_bilonozhenko(client, main_collection: str, link_collection: str,
                             matches_path: Path) -> None:
    """Upload edges for every Kondor↔Bilonozhenko pair from the curated CSV."""
    df = pd.read_csv(matches_path)
    pairs = list(df[["kondor_id", "bilonozhenko_id"]].drop_duplicates().itertuples(index=False, name=None))
    print(f"  loaded {len(pairs)} curated pairs from {matches_path.name}")

    pattern_filter = filter_for({"source": SOURCE_KONDOR_UK_EN, "field": "idiom"})
    target_filter = filter_for({"source": SOURCE_BILONOZHENKO, "field": "idiom"})
    reason = f"manual_annotation-{SOURCE_KONDOR_UK_EN}-{SOURCE_BILONOZHENKO}"

    edges = []
    for kondor_id, bil_id in tqdm(pairs, desc="Manual Kondor → Bilonozhenko"):
        # Look up the underlying Qdrant point id for each side so we can
        # store both `uuid` and `idiom_id` in the edge payload.
        results_kondor, _ = client.scroll(
            collection_name=main_collection,
            scroll_filter=models.Filter(must=pattern_filter.must + [
                models.FieldCondition(key="idiom_id", match=models.MatchValue(value=kondor_id)),
            ]),
            with_payload=True,
        )
        results_bil, _ = client.scroll(
            collection_name=main_collection,
            scroll_filter=models.Filter(must=target_filter.must + [
                models.FieldCondition(key="idiom_id", match=models.MatchValue(value=bil_id)),
            ]),
            with_payload=True,
        )
        if not results_kondor or not results_bil:
            # Either side missing in Qdrant → skip; usually means the OCR
            # row didn't get indexed for some reason. Surfaced as a warning
            # rather than a hard failure.
            print(f"  warning: missing point(s) for {kondor_id} ↔ {bil_id}", file=sys.stderr)
            continue
        edges.append(make_edge(
            p_id=results_kondor[0].id, q_id=results_bil[0].id,
            idiom_id1=kondor_id, idiom_id2=bil_id, reason=reason,
        ))

    if edges:
        client.upload_points(collection_name=link_collection, points=edges, wait=True)


# --- Phase 3: build NetworkX graph from the linkage collection -------------

def load_graph(client, link_collection: str) -> nx.Graph:
    G = nx.Graph()
    offset = None
    while True:
        points, offset = client.scroll(link_collection, limit=200, offset=offset)
        for p in points:
            d = dict(p.payload)
            G.add_edge(d.pop("idiom_id1"), d.pop("idiom_id2"), edge_id=p.id, **d)
        if not offset:
            break
    print(f"  graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def iter_clusters(G: nx.Graph):
    """Yield one dict per connected component with `ENSIM-<i>` global id."""
    for i, component in enumerate(nx.connected_components(G)):
        subgraph = G.subgraph(component)
        yield {
            "global_id": f"ENSIM-{i}",
            "idioms": sorted(component),
            "reasons": list({d.get("reason") for _, _, d in subgraph.edges(data=True)}),
        }


# --- Phase 4: produce the wide annotation CSV ------------------------------

# Source → output column for the wide cluster table. The order here
# determines the column order in `main_dataset_raw.csv`.
WIDE_SOURCES = [
    ("kondor_uk_en_count", "kondor_uk_en_id", "kondor_uk_en_idiom", SOURCE_KONDOR_UK_EN),
    ("en_midas_count", "en_midas_id", "en_midas_idiom", SOURCE_EN_MIDAS),
    ("kondor_en_uk_count", "kondor_en_uk_id", "kondor_en_uk_idiom", SOURCE_KONDOR_EN_UK),
    ("bilonozhenko_count", "bilonozhenko_id", "bilonozhenko_idiom", SOURCE_BILONOZHENKO),
]


def auto_decision(source_count: dict[str, int]) -> str:
    """Pre-classify trivial clusters as KEEP; everything else needs review.

    Two patterns automatically pass:
    - one Kondor UK→EN matched with at most two MIDAS entries;
    - one Kondor UK→EN matched with exactly one Bilonozhenko entry.
    These are the unambiguous cross-source links the author saw repeatedly
    during review and approved without changes.
    """
    if source_count.get(SOURCE_KONDOR_UK_EN, 0) == 1 and source_count.get(SOURCE_EN_MIDAS, 0) <= 2:
        return "KEEP"
    if source_count.get(SOURCE_KONDOR_UK_EN, 0) == 1 and source_count.get(SOURCE_BILONOZHENKO, 0) == 1:
        return "KEEP"
    return "ANNOTATE"


def build_cluster_rows(client, main_collection: str, clusters) -> list[dict]:
    """Materialize one wide row per cluster with idioms and meanings per source."""
    rows = []
    for cluster in tqdm(clusters, desc="Building cluster rows"):
        gid = cluster["global_id"]

        # Scroll every record in the main collection that belongs to this
        # cluster's idiom ids, restricted to the three useful field types.
        grouped: dict[str, set] = defaultdict(set)
        offset = None
        while True:
            items, offset = client.scroll(
                collection_name=main_collection,
                limit=10000,
                scroll_filter=models.Filter(must=[
                    models.FieldCondition(
                        key="idiom_id",
                        match=models.MatchAny(any=cluster["idioms"]),
                    ),
                    models.FieldCondition(
                        key="field",
                        match=models.MatchAny(any=["idiom", "translation", "figurative_meaning"]),
                    ),
                ]),
                offset=offset,
            )
            for item in items:
                payload = item.payload
                if payload["field"] == "idiom":
                    src = payload["source"]
                    grouped[f"{src}_id"].add(payload["idiom_id"])
                    grouped[f"{src}_idiom"].add(payload["idiom"])
                elif payload["field"] == "figurative_meaning":
                    key = "figurative_meaning_en" if payload["lang"] == "en" else "figurative_meaning_ukr"
                    grouped[key].add(payload["text"])
            if offset is None:
                break

        # Per-source counts, used both for the wide row and for the auto decision.
        source_count = {
            src: len(grouped.get(f"{src}_id", set()))
            for _, _, _, src in WIDE_SOURCES
        }
        decision = auto_decision(source_count)

        row: dict = {"cluster_id": gid, "decision": decision}
        for count_col, _id_col, _idiom_col, src in WIDE_SOURCES:
            row[count_col] = source_count[src]
        # Meanings — joined with newlines, matching the existing CSV format.
        row["figurative_meaning_en"] = "\n".join(sorted(grouped.get("figurative_meaning_en", set())))
        row["figurative_meaning_ukr"] = "\n".join(sorted(grouped.get("figurative_meaning_ukr", set())))
        # Idiom ids and surface forms per source.
        for _count_col, id_col, idiom_col, src in WIDE_SOURCES:
            row[id_col] = "\n".join(sorted(grouped.get(f"{src}_id", set())))
            row[idiom_col] = "\n".join(sorted(grouped.get(f"{src}_idiom", set())))
        rows.append(row)
    return rows


# --- Main -------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL)
    p.add_argument("--main-collection", default=DEFAULT_MAIN_COLLECTION)
    p.add_argument("--link-collection", default=DEFAULT_LINK_COLLECTION)
    p.add_argument("--bilonozhenko-matches", type=Path, default=DEFAULT_BIL_MATCHES,
                   help="Curated Kondor↔Bilonozhenko matches CSV")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                   help="Output: raw cluster annotation CSV")
    p.add_argument("--reuse-linkage", action="store_true",
                   help="Skip Phases 1-2, reuse existing linkage collection")
    return p.parse_args()


def main():
    args = parse_args()
    client = QdrantClient(url=args.qdrant_url)

    try:
        client.count(collection_name=args.main_collection, exact=True)
    except Exception as e:
        print(f"Cannot reach main collection '{args.main_collection}' at {args.qdrant_url}: {e}",
              file=sys.stderr)
        sys.exit(1)

    if not args.reuse_linkage:
        print(f"\n=== Phase 1: automatic vector matching → {args.link_collection} ===")
        reset_link_collection(client, args.link_collection)
        run_auto_matching(client, args.main_collection, args.link_collection)

        print(f"\n=== Phase 2: curated Kondor ↔ Bilonozhenko ===")
        if not args.bilonozhenko_matches.exists():
            print(f"  warning: {args.bilonozhenko_matches} missing — skipping curated step",
                  file=sys.stderr)
        else:
            add_curated_bilonozhenko(client, args.main_collection, args.link_collection,
                                     args.bilonozhenko_matches)

    print(f"\n=== Phase 3: build graph from {args.link_collection} ===")
    G = load_graph(client, args.link_collection)

    print(f"\n=== Phase 4: assemble cluster rows ===")
    rows = build_cluster_rows(client, args.main_collection, iter_clusters(G))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"\nWrote {len(rows)} clusters to {args.output}")
    print("Next step: review the ANNOTATE rows and save the curated set as main_dataset.csv")


if __name__ == "__main__":
    main()
