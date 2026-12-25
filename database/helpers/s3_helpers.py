from botocore.client import BaseClient
from langchain_core.documents import Document

from config import settings
from database.helpers.document_helpers import pdf_bytes_to_text, make_document

PAGINATOR="list_objects_v2"
ACCEPTED_FILE_TYPES = ('.pdf', '.md', '.txt')

def list_keys(s3_instance: BaseClient, bucket_name) -> list[str]:
    """Gets list of file names from an s3 bucket"""
    pages = s3_instance.get_paginator(PAGINATOR).paginate(Bucket=bucket_name)
    return [item["Key"] for page in pages for item in page.get("Contents", [])]

def load_file_from_key(s3_instance: BaseClient, bucket_name: str, key: str) -> list[Document]:
    """loads contents of an s3 file from the filename (key)"""
    filename = key.lower()
    if not filename.endswith(ACCEPTED_FILE_TYPES):
        print(f"skipped (unsupported type): {key}")
        return []
    data = s3_instance.get_object(Bucket=bucket_name, Key=key)["Body"].read()
    text_content = pdf_bytes_to_text(data) if filename.endswith(".pdf") else data.decode("utf-8")

    return make_document(text_content, key)
