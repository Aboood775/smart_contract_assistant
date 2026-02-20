import os
import fitz
import pdfplumber
from docx import Document as DocxDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
FAISS_INDEX_PATH = "vector_store/faiss_index"


def _extract_pdf_text(file_path: str) -> str:
    text = ""
    try:
        doc = fitz.open(file_path)
        for page in doc:
            text += page.get_text()
        doc.close()
    except Exception:
        pass

    if len(text.strip()) < 100:
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text += t + "\n"
        except Exception as e:
            raise ValueError(f"Could not extract text from PDF: {e}")
    return text


def _extract_docx_text(file_path: str) -> str:
    doc = DocxDocument(file_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf":
        return _extract_pdf_text(file_path)
    elif ext in (".docx", ".doc"):
        return _extract_docx_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def chunk_text(text: str, file_name: str = "document") -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        Document(page_content=chunk, metadata={"source": file_name, "chunk_id": i})
        for i, chunk in enumerate(chunks)
    ]


def build_vectorstore(documents: list[Document], api_key: str = "") -> FAISS:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents, embeddings)
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    vectorstore.save_local(FAISS_INDEX_PATH)
    return vectorstore


def load_vectorstore(api_key: str = "") -> FAISS:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def ingest_file(file_path: str, api_key: str = "") -> tuple[FAISS, int]:
    file_name = os.path.basename(file_path)
    print(f"[Ingestion] Extracting text from: {file_name}")
    text = extract_text(file_path)
    print(f"[Ingestion] Chunking ({len(text)} chars)...")
    docs = chunk_text(text, file_name)
    print(f"[Ingestion] Embedding {len(docs)} chunks...")
    vs = build_vectorstore(docs, api_key)
    print(f"[Ingestion] Done. FAISS index saved.")
    return vs, len(docs)