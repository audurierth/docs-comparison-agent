import os

from langchain_community.embeddings import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


def _get_embeddings():
    """
    Get the embedding model based on environment variables. It first tries to use OllamaEmbeddings if EMBEDDING_MODEL is defined. Else, HF_EMBEDDING_MODEL.
    :return: Embedding model instance (OllamaEmbeddings or HuggingFaceEmbeddings).
    """
    try:
        model = os.environ.get("EMBEDDING_MODEL")
        if not model:
            raise ValueError("EMBEDDING_MODEL non défini")
        return OllamaEmbeddings(model=model)
    except Exception:
        hf_model = os.environ.get("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        return HuggingFaceEmbeddings(model_name=hf_model)