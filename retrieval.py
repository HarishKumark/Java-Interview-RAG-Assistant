import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

load_dotenv()

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = Chroma(
    collection_name=os.environ["COLLECTION_NAME"],
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",
)

user_query = input("Please enter your question: ")

data: list[tuple[Document, float]] = (
    vector_store.similarity_search_with_score(
        query=user_query,
        k=3
    )
)

for doc, score in data:
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print(f"Distance score: {score:.4f}")
    print("-" * 50)