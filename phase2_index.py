"""
PHASE 2: Store chunks in ChromaDB + search
Goal: save all chunks (text + vector + source + page) in a real vector
database on disk, then search it. No LLM yet.
Run:  python phase2_index.py            -> build the index, then search
      python phase2_index.py --rebuild  -> delete and rebuild the index
"""

import sys
import chromadb
from chromadb.utils import embedding_functions
from phase1_load_pdfs import load_pdfs, make_chunks, DOCS_FOLDER

DB_FOLDER = "chroma_db"          # ChromaDB saves everything here
COLLECTION = "pdf_chunks"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3


def get_collection():
    client = chromadb.PersistentClient(path=DB_FOLDER)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    return client, client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,        # Chroma embeds text for us
        metadata={"hnsw:space": "cosine"},  # use cosine distance
    )


def build_index(rebuild=False):
    client, collection = get_collection()
    if rebuild:
        client.delete_collection(COLLECTION)
        client, collection = get_collection()

    if collection.count() > 0:
        print(f"Index already has {collection.count()} chunks (use --rebuild after adding PDFs).")
        return collection

    chunks = make_chunks(load_pdfs(DOCS_FOLDER))
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Indexed {len(chunks)} chunks into ChromaDB ('{DB_FOLDER}/').")
    return collection


def search(collection, question, k=TOP_K):
    """Return a list of (text, metadata, similarity)."""
    r = collection.query(query_texts=[question], n_results=k)
    return [
        (doc, meta, 1 - dist)   # cosine distance -> similarity
        for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


if __name__ == "__main__":
    collection = build_index(rebuild="--rebuild" in sys.argv)
    print()
    while True:
        q = input("Question (or 'exit'): ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        for i, (doc, meta, score) in enumerate(search(collection, q), 1):
            print(f'\n--- Match {i} | score={score:.3f} | {meta["source"]} p.{meta["page"]} ---')
            print(doc[:250].replace("\n", " ") + "...")
        print()
