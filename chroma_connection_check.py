from langchain_chroma import Chroma
import os
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

collection_name = os.environ["COLLECTION_NAME"]
print(collection_name)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = Chroma(
    collection_name=collection_name,
    embedding_function=embeddings,
    host="localhost",
)

print(vector_store)