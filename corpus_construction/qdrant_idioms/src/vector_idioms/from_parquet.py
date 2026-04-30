import logging
import os
from pathlib import Path
from tqdm.auto import tqdm
import pandas as pd
from qdrant_client import QdrantClient, models
from .utils import get_project_root, init_logging, generate_id


logger = logging.getLogger(__name__)

def main():
    init_logging()

    collection_name = "idioms2"
    # !! or the cloud client
    client = QdrantClient("http://host.docker.internal:6333")
    parquet_path = (
        get_project_root()
        / "data/vectors/db_en_idioms3_intfloat_multilingual-e5-large.parquet"
    )
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} idioms from Parquet.")
    vector_size = len(df.iloc[0]['vector'])

    reset = False
    if client.collection_exists(collection_name):
        if reset:
            client.delete_collection(collection_name)
        else:
            logger.warning(f"Collection {collection_name} already exists.")

    if not client.collection_exists(collection_name):
        vector_size = len(df.iloc[0]['vector']) # Auto-detect
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size, 
                distance=models.Distance.COSINE
                )
        )

    # We convert DataFrame rows back to Qdrant PointStructs
    points_to_upload = []
    for _, row in df.iterrows():
        # Extract ID and Vector
        p_id = row['id']
        p_vector = row['vector'].tolist() # numpy array -> list

        # Everything else is payload
        # drop 'id' and 'vector' cols to keep payload clean
        p_payload = row.drop(['id', 'vector']).to_dict()
        if (punct := p_payload.get("punct")) is not None:
            p_payload["punct"] = punct.tolist()

        points_to_upload.append(
            models.PointStruct(id=p_id, vector=p_vector, payload=p_payload)
        )

    # Upload in batch (fast)
    client.upload_points(
        collection_name=collection_name,
        points=points_to_upload
    )

    print(f"{collection_name} contains points:", client.count(collection_name=collection_name))

if __name__ == "__main__":
    main()
