import importlib.util
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def load_module(module_filename: str, module_name: str):
    module_path = Path(__file__).with_name(module_filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ask_question() -> str:
    question = input("Enter your question: ").strip()
    if not question:
        raise ValueError("A question is required to run retrieval.")
    return question

def main():
    print("Hello from langchain-rag-gist!")

    ingestion_module = load_module(
        "ingest-single-text-file.py", "ingest_single_text_file"
    )
    retrieval_without_rag_module = load_module(
        "retrieval_without_rag.py", "retrieval_without_rag"
    )
    retrieval_with_rag_module = load_module(
        "retrieval_with_rag.py", "retrieval_with_rag"
    )

    ingestion_module.run_ingestion("data/what-is-rag.txt")
    question = ask_question()
    retrieval_without_rag_module.run_retrieval_without_rag(question)
    
    #retrieval_with_rag_module.run_retrival_chain_with_rag_without_lcel(question)
    retrieval_with_rag_module.run_retrieval_chain_with_rag_with_lcel(question)

if __name__ == "__main__":
    main()
