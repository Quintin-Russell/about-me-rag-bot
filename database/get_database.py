from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import settings

class DatabaseNotFoundError(Exception):
    """Raised when the Chroma DB directory does not exist."""


def get_database():
    """returns database instance located at defined path in env.DB_DIR_NAME"""
    if not settings.db_dir.is_dir():
        raise DatabaseNotFoundError(f"no database found. Ingestion job must be run first")

    embeddings = GoogleGenerativeAIEmbeddings(model=settings.embedding_model_name)

    return Chroma(persist_directory=settings.db_dir, embedding_function=embeddings,
                  collection_metadata={"hnsw:space": "cosine"})
