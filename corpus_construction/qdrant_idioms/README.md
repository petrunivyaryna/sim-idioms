inside devcontainer: poetry run jupyter notebook --notebook-dir ".." --no-browser

docker run -p 6333:6333 -v "path_to_qdrant_folder" qdrant/qdrant

script to load parquet to qdrant: to_parquet.py