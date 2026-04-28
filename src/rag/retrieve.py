from langchain_chroma import Chroma
from dotenv import load_dotenv


from src.rag import _get_embeddings

load_dotenv()
# model_name = "../models/all-MiniLM-L6-v2"

def get_vector_store(persist_directory: str = "../../assets/db/chroma_db") -> Chroma:
    """
    Load the Chroma vector store from the specified persist directory.
    If the directory does not exist or is empty, it will be created when adding documents and calling persist() on the Chroma instance.
    :param persist_directory:
    :return: Chroma vector store instance.
    """
    embeddings = _get_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def similarity_search(query: str, k: int = 5, persist_directory: str = "../../assets/db/chroma_db"):
    """
    Perform a similarity search in the Chroma vector store for the given query.
    :param query: The query string to search for.
    :param k: The number of similar documents to return (default is 5).
    :param persist_directory: The directory where the Chroma vector store is persisted (default is "../../assets/db/chroma_db").
    :return: A list of the top k most similar documents from the Chroma vector store.
    """
    store = get_vector_store(persist_directory=persist_directory)
    return store.similarity_search(query, k=k)
