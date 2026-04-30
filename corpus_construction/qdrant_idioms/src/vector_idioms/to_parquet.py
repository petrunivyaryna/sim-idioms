import logging
import pandas as pd
from qdrant_client import QdrantClient
from .utils import get_project_root, init_logging


logger = logging.getLogger(__name__)

def main():
    init_logging()

    # client = QdrantClient("http://host.docker.internal:6333")
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
    embedding_code = EMBEDDING_MODEL.replace("/", "_")

    collection_name = "idioms3"
    db_path = get_project_root() / f"data/vectors/{embedding_code}"
    client = QdrantClient(path=db_path)
    # client = QdrantClient(url="http://host.docker.internal:6333")

    all_points = []
    offset = None
    show = True

    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            limit=500,
            with_payload=True,
            with_vectors=True,
            scroll_filter=None,
            offset=offset
        )
        all_points.extend(batch)
        if show:
            show = False
            for i, record in enumerate(batch[:10]):
                print(f"={i}=")
                print(record)
        if offset is None:
            break

    print(f"Downloaded {len(all_points)} idioms.")

    # 3. Transform to DataFrame
    # We flatten the payload so columns like 'idiom', 'meaning' become real columns
    data = []
    for point in all_points:
        row = {
            'id': point.id,
            'vector': point.vector, # Keep as list/array
            **point.payload         # Unpack payload keys (idiom, meaning, etc.)
        }
        data.append(row)

    df = pd.DataFrame(data)

    # 4. Save to Parquet
    output_file = get_project_root() / f"data/vectors/db_en_{collection_name}_{embedding_code}.parquet"
    df.to_parquet(output_file)

    print(f"Exported to {output_file}. File size: {len(df)} rows.")


if __name__ == "__main__":
    main()