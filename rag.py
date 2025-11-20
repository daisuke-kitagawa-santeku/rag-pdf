import chromadb
from chromadb.config import Settings
from embeddings import embed_text

chroma_client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory="vectordb"))
collection = chroma_client.get_or_create_collection("pdf_chunks")

def add_document_chunks(chunks: list[str]):
    for idx, chunk in enumerate(chunks):
        collection.add(
            documents=[chunk],
            embeddings=[embed_text(chunk)],
            ids=[f"chunk_{idx}"]
        )

def search(query: str, top_k: int = 5) -> list[str]:
    q_emb = embed_text(query)
    res = collection.query(query_embeddings=[q_emb], n_results=top_k)
    return res["documents"][0]
