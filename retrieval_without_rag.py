import importlib.util
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()


def run_retrieval_without_rag(question: str):

    print("Initializing Retrieval Components...")
    llm = ChatOpenAI(model="gpt-4o", temperature=0.0)

    print("Retrieving...")
    results_without_rag = llm.invoke([HumanMessage(content=question)])
    print(f"Base LLM Answer:\n{results_without_rag.content}\n")
    return results_without_rag

def main():
    print("Hello from retrieval_without_rag!")

if __name__ == "__main__":
    main()
