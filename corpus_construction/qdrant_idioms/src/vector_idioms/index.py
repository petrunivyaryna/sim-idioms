from functools import partial
import logging
import os
from pathlib import Path
from tqdm.auto import tqdm
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

from qdrant_client import QdrantClient, models
from fastembed.embedding import TextEmbedding


from .convert import (
    convert_bilonozhenko, 
    read_bilonozhenko, 
    read_kondor_uk_en, 
    read_kondor_en_uk, 
    convert_kondor,
    read_midas_en,
    convert_midas_en,
    read_malyuk_context, 
    convert_malyuk_context
)
from .utils import get_project_root, init_logging, generate_id

os.environ["FASTEMBED_CACHE_PATH"] = str(get_project_root() / "data/cache/fastembed")
os.environ["HF_HOME"] = str(get_project_root() / "data/cache/hf")


logger = logging.getLogger(__name__)


def init_collection(*, collection_name=None, embedding_model=None, db_path=None, url=None, recreate=False):
    assert collection_name
    assert embedding_model
    embedding_func = TextEmbedding(model_name=embedding_model)
    if db_path and not url:
        client = QdrantClient(path=db_path)
    elif url and not db_path:
        client = QdrantClient(url=url)
    else:
        raise ValueError("db_path or url are for QdrantClient initialization and are mutually exclusive")
    
    collection_exists = client.collection_exists(collection_name)

    if recreate or not collection_exists:
        if collection_exists:
            client.delete_collection(collection_name)

        dim = embedding_func.get_embedding_size(embedding_model)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        logger.info(f"Collection '{collection_name}' created.")
    else:
        logger.info(f"Collection '{collection_name}' already exists.")

    return client, embedding_func


def filter_missing_values(client: QdrantClient, collection_name: str, batch):
    if not batch:
        return []
    item_ids = [generate_id(x) for x in batch]
    scroll_filter = models.Filter(
        should=[
            models.HasIdCondition(
                has_id=item_ids
            )
        ]
    )
    in_db = client.scroll(collection_name, scroll_filter=scroll_filter, limit=len(batch), with_payload=False, with_vectors=False)
    in_db_set = {p.id for p in in_db[0]}
    return [(i, x) for i, x in zip(item_ids, batch) if i not in in_db_set]


def main():
    init_logging()

    EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
    embedding_code = EMBEDDING_MODEL.replace("/", "_")

    collection_name = "idioms4"
    db_path = get_project_root() / f"data/vectors/{embedding_code}"

    client = None

    try:
        client, embedding_func = init_collection(collection_name=collection_name, db_path=db_path,  embedding_model=EMBEDDING_MODEL)
        print(f"Collection {collection_name} size: ", client.count(collection_name=collection_name))

        # read = read_kondor_uk_en
        # convert = partial(convert_kondor, "uk")
        # read = read_bilonozhenko
        # convert = convert_bilonozhenko    
        # to_index =  [(read_bilonozhenko, convert_bilonozhenko), 
        #                 (read_kondor_uk_en, partial(convert_kondor, "uk"))]   
        # to_index =  [(read_kondor_en_uk, partial(convert_kondor, "en"))]   
        to_index =  [(read_malyuk_context, convert_malyuk_context)]
        for read, convert in to_index:
            df = read()
            total = len(df)
            batch_size = 32
            print(f"Total rows read: {total}, batch size: {batch_size}")


            # print("somebody vs smb", cosine_similarity(np.array(list(embedding_func.embed(["somebody", "smb"])))))
            # print("something vs smth", cosine_similarity(np.array(list(embedding_func.embed(["something", "smth"])))))

            batch_starts = range(0, total, batch_size)
            batches = tqdm(batch_starts, total=total//batch_size, desc="batches")
            for batch_start in batches:
                df_batch = df[batch_start: batch_start + batch_size]
                if not len(df_batch):
                    break
                batch = list(convert(df = df_batch))
                data_batch = filter_missing_values(client, collection_name, batch)
                if not data_batch:
                    continue   
                texts = [item['text'] for i, item in data_batch]
                embeddings = embedding_func.embed(texts)
                points = [
                    models.PointStruct(
                        id=i,
                        vector=embedding,
                        payload=item
                    )
                    for (i, item), embedding in zip(data_batch, embeddings)
                ]
                client.upsert(
                    collection_name=collection_name,
                    points=points,
                    wait=True
                )
            print(f"Collection {collection_name} size: ", client.count(collection_name=collection_name))
    finally:
        if client and hasattr(client, "close"):
            # Works only for local client as client with path=... is QdrantLocal under the hood
            # Trick for colab to ensure only one client works with the db
            client.close()



if __name__ == "__main__":
    main()