# Langchain-RAG-Gist

## Summary

`Langchain-RAG-Gist` is a small sample application that demonstrates the core building blocks of a Retrieval-Augmented Generation (RAG) workflow using LangChain, OpenAI, and Pinecone.

This sample shows how to:

1. Load source content from a local text file.
2. Split that content into smaller chunks.
3. Convert those chunks into embeddings.
4. Store the embeddings in a Pinecone vector index.
5. Retrieve the most relevant chunks for a user question.
6. Send the retrieved context to an LLM so the answer is grounded in the ingested content.

The project also shows three retrieval styles:

1. Asking the model directly without RAG.
2. Using RAG with explicit step-by-step orchestration.
3. Using RAG with LCEL, which is the cleaner and more composable approach in this sample.

## Ingestion

The ingestion flow is implemented in `ingest-single-text-file.py`. Its job is to take source content, transform it into vector embeddings, and store those embeddings in Pinecone for later retrieval.

### Single File

This sample currently ingests a single text file: `data/what-is-rag.txt`.

The process works as follows:

1. The script loads environment variables by calling `load_dotenv()`.
2. `run_ingestion()` creates the embeddings model first by calling `setup_embeddings_model()`.
3. Before re-ingesting the file, the script checks `.ingestion-state.json`.
4. The file path is normalized and the file content is hashed with SHA-256.
5. If the saved hash matches the current hash, the script skips ingestion and reconnects to the existing Pinecone vector store.
6. If the file is new or changed, `ingest_text_file()` starts the ingestion flow.
7. `TextLoader` loads the content from `data/what-is-rag.txt`.
8. `CharacterTextSplitter` breaks the document into chunks with `chunk_size=1000` and `chunk_overlap=0`.
9. The script creates an `OpenAIEmbeddings` model using `text-embedding-3-large` with `dimensions=1024`.
10. `PineconeVectorStore.from_documents()` generates embeddings for the chunks and stores them in the Pinecone index named by `INDEX_NAME`.
11. After a successful write, the script updates `.ingestion-state.json` with the latest file hash.
12. The vector store is then ready to be used by the retrieval flow.

This ingestion-state check is helpful because it prevents duplicate ingestion when the source file has not changed.

## Retrieval

The retrieval flow is implemented in `retrieval_without_rag.py` and `retrieval_with_rag.py`. The application entry point in `main.py` first runs ingestion, then asks the user for a question, and finally runs the baseline non-RAG flow followed by the LCEL-based RAG flow so you can compare the outputs.

### Without RAG

This approach means sending the question directly to the LLM without retrieving supporting context from Pinecone first.

The process is:

1. Accept a user question.
2. Send the question directly to the chat model.
3. The model answers based only on its own pretrained knowledge.
4. No document chunks are retrieved from the vector store.
5. No project-specific context is injected into the prompt.

What this demonstrates:

1. The answer may be fluent, but it is not grounded in your ingested file.
2. The response can be generic, incomplete, or hallucinated when the answer depends on your private or local content.

In this repository, the baseline flow is implemented in `retrieval_without_rag.py` as `run_retrieval_without_rag(question)`.

### With RAG Without LCEL

This approach performs each retrieval step manually and explicitly.

The process in `run_retrival_chain_with_rag_without_lcel(question)` is:

1. Load the ingestion module dynamically so retrieval can reuse the ingestion helpers.
2. Create the embeddings model.
3. Connect to the existing Pinecone vector store.
4. Convert the vector store into a retriever with `k=3`, meaning the top 3 matching chunks are fetched.
5. Retrieve relevant documents by calling `retriever.invoke(question)`.
6. Combine the retrieved chunks into a single context string with `format_docs(docs)`.
7. Create a prompt using `ChatPromptTemplate`.
8. Insert both the retrieved context and the user question into the prompt.
9. Create the LLM with `ChatOpenAI(model="gpt-4o", temperature=0.0)`.
10. Send the prompt messages to the LLM with `llm.invoke(messages)`.
11. Return the final answer based on the retrieved context.

What this demonstrates:

1. You can clearly see each stage of the RAG pipeline.
2. It is easy to understand while learning.
3. It becomes more verbose as the workflow grows.

### With RAG and LCEL (Better Approach)

This is the cleaner RAG approach used in the current `main.py` flow.

The process in `create_retrieval_chain_with_rag_with_lcel()` and `run_retrieval_chain_with_rag_with_lcel(question)` is:

1. Create the prompt template.
2. Create the chat model.
3. Load the ingestion helpers and reconnect to the existing vector store.
4. Create a retriever from the vector store.
5. Build an LCEL chain using `RunnablePassthrough.assign(...)`.
6. Take the incoming `question`.
7. Pass that question to the retriever.
8. Fetch the most relevant chunks from Pinecone.
9. Format those chunks into a single `context` string.
10. Add that `context` to the chain input alongside the original question.
11. Pass the completed prompt into the LLM.
12. Parse the LLM output into a plain string with `StrOutputParser()`.
13. Invoke the full chain with `{"question": question}`.

Why this is the better approach:

1. The retrieval pipeline is more composable.
2. The flow is easier to extend and maintain.
3. The chain structure is more expressive than manually wiring each step every time.
4. It aligns better with modern LangChain patterns.

## Current Runtime Flow

When you run `main.py`, the application currently does the following:

1. Loads the ingestion module dynamically.
2. Loads the non-RAG retrieval module dynamically.
3. Loads the RAG retrieval module dynamically.
4. Runs ingestion for `data/what-is-rag.txt`.
5. Prompts the user to enter a question.
6. Runs the baseline non-RAG retrieval flow and prints the direct LLM answer.
7. Runs the LCEL-based RAG retrieval flow and prints the grounded answer based on retrieved context.

## Prerequisites

Before running this project, make sure you have:

1. Python `3.12` or later, because `pyproject.toml` requires `>=3.12`.
2. A package manager that can install the project dependencies. This repository already includes `uv.lock`, so `uv` is a good fit.
3. An OpenAI API key that can be used for both chat completions through `gpt-4o` and embeddings through `text-embedding-3-large`.
4. A Pinecone account and an existing Pinecone index.
5. A `.env` file in the project root with the required environment variables.

The minimum environment variables needed are:

1. `OPENAI_API_KEY`
2. `PINECONE_API_KEY`
3. `INDEX_NAME`

Optional variables used in this repository:

1. `LANGSMITH_API_KEY`
2. `LANGSMITH_ENDPOINT`
3. `LANGSMITH_PROJECT`

## How To Run

### 1. Install dependencies

If you are using `uv`, run:

```powershell
uv sync
```

If you prefer `pip`, install the dependencies from `pyproject.toml` manually in your virtual environment.

### 2. Configure environment variables

Create a `.env` file in the project root and add your real credentials and configuration values for:

1. `OPENAI_API_KEY`
2. `PINECONE_API_KEY`
3. `INDEX_NAME`

If you want LangSmith tracing, also add:

1. `LANGSMITH_API_KEY`
2. `LANGSMITH_ENDPOINT`
3. `LANGSMITH_PROJECT`
4. `LANGSMITH_TRACING`

Tracing is controlled through `.env`, not in Python code. Set `LANGSMITH_TRACING=true` to enable tracing or `LANGSMITH_TRACING=false` to disable it. This repository uses `Langchain_RAG_GIST` in the example configuration, but the value comes from `.env`.

### 3. Make sure the source file exists

The current sample ingests:

1. `data/what-is-rag.txt`

If you change the source file, update the path passed to `run_ingestion(...)` in `main.py`.

### 4. Run the application

Start the sample with:

```powershell
python main.py
```

Or, if you are using `uv`:

```powershell
uv run python main.py
```

### 5. Enter a question

When prompted with `Enter your question:`, type a question about the ingested content.

### 6. Review both outputs

The app will print:

1. A direct LLM answer from the non-RAG flow.
2. A grounded answer from the RAG + LCEL flow.

This lets you compare how retrieval changes the quality and grounding of the answer.
