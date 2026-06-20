import importlib.util
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter

load_dotenv()


def load_ingestion_module():
    module_path = Path(__file__).with_name("ingest-single-text-file.py")
    spec = importlib.util.spec_from_file_location("ingest_single_text_file", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load ingestion module from {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def get_embeddings_model(ingestion_module):
    return ingestion_module.setup_embeddings_model()

def get_vector_store(ingestion_module, embeddings):
    return ingestion_module.get_existing_vector_store(embeddings)

def set_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o", temperature=0.0)

def set_prompt_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(
        """Answer the question based only on the following context:
        {context}
        Question: {question}
        Provide a detailed answer."""
    ) 

def set_retriever(vector_store):
    return vector_store.as_retriever(search_kwargs={"k": 3})   

def format_docs(docs) -> str:
    return "\n\n".join([doc.page_content for doc in docs])

def create_retrieval_chain_with_rag_with_lcel():
    prompt_template = set_prompt_template()
    llm = set_llm()
    ingestion_module = load_ingestion_module()
    embeddings = get_embeddings_model(ingestion_module)
    vector_store = get_vector_store(ingestion_module, embeddings)
    retriever =  set_retriever(vector_store)   
    retrival_chain = (RunnablePassthrough.assign(
        context=itemgetter("question") | retriever | format_docs
    ) | prompt_template | llm | StrOutputParser())
    return retrival_chain

def run_retrival_chain_with_rag_without_lcel(question: str):
    ingestion_module = load_ingestion_module()

    print("Initializing Retrieval Components...")
    embeddings = get_embeddings_model(ingestion_module)
    vector_store = get_vector_store(ingestion_module, embeddings)
    retriever = set_retriever(vector_store)   
    prompt_template = set_prompt_template()
    docs = retriever.invoke(question)
    context = format_docs(docs)
    messages = prompt_template.format_messages(context=context, question=question)
    llm = set_llm()
    print("Retrieving with RAG...")
    results_with_rag = llm.invoke(messages)
    print(f"LLM result from RAG Retrieved Documents:\n{results_with_rag}\n")
    return results_with_rag   

def run_retrieval_chain_with_rag_with_lcel(question: str):
    retrival_chain = create_retrieval_chain_with_rag_with_lcel()
    print("Retrieving with RAG and LCEL...")
    results_with_rag_and_lcel = retrival_chain.invoke({"question": question})
    print(f"LLM result from RAG Retrieved Documents with LCEL:\n{results_with_rag_and_lcel}\n")
    return results_with_rag_and_lcel 

def main():
    print("Hello from retrieval_with_rag!")

if __name__ == "__main__":
    main()
