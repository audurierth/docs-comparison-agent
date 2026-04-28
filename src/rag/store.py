import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from dotenv import load_dotenv
from langchain_core.documents import Document

from src.rag import _get_embeddings

load_dotenv()

def load_files(path):
    """
    Convert PDF files in the specified directory into a list of dictionaries, where each dictionary contains the page content and metadata of a document.
    The function uses DirectoryLoader with PyPDFLoader to load PDF files and prints details about the loaded documents.
    :param path
    :return: List of dictionaries, where each dictionary has 'page_content' and 'metadata' keys representing the content and metadata of a document.
    """
    print(f"Loading documents from the directory {path}.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"The directory {path} does not exist.")

    loader = DirectoryLoader(
        path=path,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )
    raw_docs = loader.load()

    if len(raw_docs) == 0:
        raise FileNotFoundError(f"No files found in {path}")

    # Convert LangChain Document objects to dictionaries to print details
    serializable_docs = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in raw_docs
    ]

    for i, doc in enumerate(serializable_docs[:2]):
        print(f"\n Doc {i+1}:")
        print(f"Source: {doc['metadata']['source']}")
        print(f"Content length: {len(doc['page_content'])} characters")
        print(f"Content preview: {doc['page_content'][:100]}...")
        print(f"Metadata: {doc['metadata']}")

    return serializable_docs

def split_docs(docs, chunk_size=150, chunk_overlap=0):
    """
    Split the documents into smaller chunks using CharacterTextSplitter. Each chunk will have a maximum of `chunk_size` characters.
    :param docs: List of documents to split, where each document is a dictionary with 'page_content' and 'metadata'.
    :param chunk_size: Maximum number of characters in each chunk (default is 150).
    :param chunk_overlap: Number of characters to overlap between chunks (default is 0, no overlap).
    :return: List of chunks, where each chunk is a LangChain Document object with 'page_content' and 'metadata'.
    """
    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    langchain_docs = [Document(page_content=doc['page_content'], metadata=doc['metadata']) for doc in docs]
    chunks = text_splitter.split_documents(langchain_docs)

    for i, chunk in enumerate(chunks[:5]):
        print(f"\n--- Chunk {i+1} ---")
        print(f"Source: {chunk.metadata['source']}")
        print(f"Length: {len(chunk.page_content)} chars")
        print(f"Content: {chunk.page_content}")
        print("-----------")
    if len(chunks) > 5:
        print(f"\n... and {len(chunks)-5} more chunks")
    return chunks

def create_vector_store(chunks, persist_directory="../../assets/db/chroma_db"):
    embeddings = _get_embeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    return vector_store

def build_vector_store(
    docs_location: str
):
    """
    Build chromaDB vector store from documents located in the specified directory. The directory must contain PDF files.
    :param docs_location: Path to the directory containing the PDF documents to index.
    :return: The created Chroma vector store.
    """

    persist_dir = os.environ.get("CHROMA_PERSIST_DIR")
    if not os.path.exists(persist_dir):
        raise FileNotFoundError(f"The directory {persist_dir} does not exist.")

    docs = load_files(docs_location)
    splitted_docs = split_docs(docs)
    return create_vector_store(splitted_docs, persist_directory=persist_dir)
