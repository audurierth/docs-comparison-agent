import os

from src.rag.store import build_vector_store

build_vector_store(os.environ["DOCS_LOCATION"])