import os
from io import BytesIO
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from config import settings


def chunk_docs(documents: list[Document]) -> list[Document]:
    """split long documents into shorter passages"""
    chunks = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap).split_documents(documents)
    for chunk in chunks:
        chunk.metadata["source"] = os.path.basename(chunk.metadata.get("source", "unknown"))

    if not chunks:
        raise ValueError("No readable text found when chunking documents. Chroma was not changed.")
    return chunks

def pdf_bytes_to_text(data: bytes) -> str:
    """Parses bytes of pdf file into a string; cannot parse images (ie scans saved as .pdf)"""
    reader = PdfReader(BytesIO(data))
    return " ".join(page.extract_text() or "" for page in reader.pages)

def make_document(text: bytes | str, key: str) -> list[Document]:
    return [Document(page_content=text, metadata={"source": key})]
