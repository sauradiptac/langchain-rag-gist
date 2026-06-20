import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter

load_dotenv()

INGESTION_STATE_PATH = Path(__file__).with_name(".ingestion-state.json")


def _normalize_source_path(path: str) -> str:
    return str(Path(path).resolve())


def _calculate_file_hash(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_ingestion_state() -> dict[str, str]:
    if not INGESTION_STATE_PATH.exists():
        return {}

    try:
        return json.loads(INGESTION_STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_ingestion_state(state: dict[str, str]) -> None:
    INGESTION_STATE_PATH.write_text(
        json.dumps(state, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def is_file_already_ingested(path: str) -> bool:
    normalized_path = _normalize_source_path(path)
    current_hash = _calculate_file_hash(path)
    state = _load_ingestion_state()
    return state.get(normalized_path) == current_hash


def mark_file_as_ingested(path: str) -> None:
    normalized_path = _normalize_source_path(path)
    current_hash = _calculate_file_hash(path)
    state = _load_ingestion_state()
    state[normalized_path] = current_hash
    _save_ingestion_state(state)


def ingest_text_file(path: str = "data/what-is-rag.txt") -> list[Document]:
    print(f"Ingesting data from {path}...")
    print("Loading document...")
    loader = TextLoader(path, encoding="utf-8")
    documents = loader.load()
    print(f"Number of documents: {len(documents)}")

    print("Splitting document into chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)
    print(f"Number of chunks: {len(texts)}")
    return texts


def setup_embeddings_model() -> OpenAIEmbeddings:
    print("Setting up embeddings model...")
    return OpenAIEmbeddings(model="text-embedding-3-large", dimensions=1024)


def create_vector_store(
    texts: list[Document], embeddings: OpenAIEmbeddings
) -> PineconeVectorStore:
    print("Creating vector store with embeddings model...")
    return PineconeVectorStore.from_documents(
        texts,
        embeddings,
        index_name=os.getenv("INDEX_NAME"),
    )


def get_existing_vector_store(embeddings: OpenAIEmbeddings) -> PineconeVectorStore:
    print("Connecting to existing Pinecone vector store...")
    return PineconeVectorStore(
        index_name=os.getenv("INDEX_NAME"),
        embedding=embeddings,
    )


def run_ingestion(path: str = "data/what-is-rag.txt") -> PineconeVectorStore:
    embeddings = setup_embeddings_model()

    if is_file_already_ingested(path):
        print(f"Skipping ingestion for {path}; this file was already ingested.")
        return get_existing_vector_store(embeddings)

    texts = ingest_text_file(path)
    vector_store = create_vector_store(texts, embeddings)
    mark_file_as_ingested(path)
    print("Done!")
    print("Data ingested successfully!")
    return vector_store


def main() -> None:
    run_ingestion()


if __name__ == "__main__":
    main()
