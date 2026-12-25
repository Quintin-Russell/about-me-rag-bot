import os
import boto3
import tempfile
import shutil
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import settings
from database.helpers.document_helpers import chunk_docs
from database.helpers.s3_helpers import list_keys, load_file_from_key

def build_database(force: bool = False):
    """loads, chunks, and embeds documents from an S3 bucket then stores them to a ChromaDB instance"""
    if os.path.exists(settings.db_dir) and os.listdir(settings.db_dir):
        if not force:
            print(f"Database already present at {settings.db_dir_name}/ — skipping rebuild.")
            return
        shutil.rmtree(settings.db_dir, ignore_errors=True)

    s3 = boto3.client("s3")
    docs = [
        doc
        for key in list_keys(s3, settings.data_bucket_name)
        for doc in load_file_from_key(s3, settings.data_bucket_name, key)
        if doc.page_content.strip()
    ]
    if not docs:
        print("no documents loaded")
        return
    print(f"Documents returned from S3: {len(docs)}")

    chunks = chunk_docs(docs)
    print(f"Documents split into {len(chunks)} chunks")

    parent = os.path.dirname(os.path.abspath(settings.db_dir)) or "."

    print(f"parent directory: {parent}")

    os.makedirs(parent, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".chroma_build_", dir=parent)

    Chroma.from_documents(
        chunks,
        embedding=GoogleGenerativeAIEmbeddings(model=settings.embedding_model_name),
        persist_directory=staging,
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"staging DB made. Preparing to replace existing folder")

    try:
        os.replace(staging, settings.db_dir)
        print(f"Done! Database saved to {settings.db_dir}")
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"Database already built by another process — using {settings.db_dir}/")


if __name__ == "__main__":
    build_database(force=True)
