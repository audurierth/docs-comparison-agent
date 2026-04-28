from __future__ import annotations

from typing import List

from dotenv import load_dotenv
from langchain_core.tools import tool

from src.agent.tools import SingleResult

load_dotenv()


@tool
def tool_search_in_documents(query: str, top_k: int = 5) -> str:
    """Recherche dans les documents indexés (RAG).

    Utilise exclusivement la base Chroma persistée déjà existante.
    Le chemin est déterminé via CHROMA_PERSIST_DIR (absolu ou relatif) ou, par défaut,
    <racine_projet>/assets/db/chroma_db.

    Args:
        query: question / requête de recherche.
        top_k: nombre de passages à retourner.

    Returns:
        Texte avec une liste des passages les plus pertinents (source + extrait).
    """

    try:
        from src.rag.retrieve import similarity_search
        #from src.rag import resolve_chroma_persist_dir
    except Exception as e:
        return f"Erreur: impossible d'importer le module RAG: {e}"

    try:
        #persist_directory = resolve_chroma_persist_dir()
        persist_directory = "../../assets/db/chroma_db"
        docs = similarity_search(query=query, k=top_k, persist_directory=persist_directory)
    except Exception as e:
        return f"Erreur lors de la recherche RAG: {e}"

    if not docs:
        return "Aucun résultat trouvé dans les documents indexés."

    results: List[SingleResult] = []
    for d in docs:
        sr = SingleResult()
        meta = getattr(d, "metadata", {}) or {}
        sr.source = meta.get("source", "unknown")
        snippet = (getattr(d, "page_content", "") or "").replace("\n", " ")
        sr.results = snippet[:900] + ("..." if len(snippet) > 900 else "")
        results.append(sr)

    lines = [f"Top {min(top_k, len(results))} results for query: '{query}'\n"]
    for i, r in enumerate(results, start=1):
        lines.append(f"Result {i}:\nSource: {r.source}\nSnippet: {r.results}\n---\n")

    return "\n".join(lines)