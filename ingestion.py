import glob
import os
from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

files = glob.glob("./data/*.txt")

print(f"Total files found: {len(files)}")

loader = UnstructuredLoader(
    file_path=files,
    partition_via_api=False,
    chunking_strategy="basic",
    max_characters=1000000
)

documents = loader.load()

print(f"Total documents loaded: {len(documents)}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40
)
texts = text_splitter.split_documents(documents)
print(f"Created {len(texts)} chunks")

print(
    f"Largest chunk: "
    f"{max(len(t.page_content) for t in texts)} characters"
)

for i, chunk in enumerate(texts, start=1):
    print(f"Chunk: {i}")
    print(f"Size: {len(chunk.page_content)}")
    print(f"Content: {chunk.page_content}")
    print(f"Metadata: {chunk.metadata}")
    print("-" * 50)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Generate an embedding for the first chunk
# sample_vector = embeddings.embed_query(
#     texts[0].page_content
# )
#
# print(f"First 10 values: {sample_vector[:10]}")
# print(f"Embedding dimensions: {len(sample_vector)}")
#
# chunk_contents = [chunk.page_content for chunk in texts]
#
# sample_list_vectors = embeddings.embed_documents(
#     chunk_contents
# )
#
# print(f"Total chunks: {len(texts)}")
# print(f"Total vectors: {len(sample_list_vectors)}")
# print(f"Vector dimensions: {len(sample_list_vectors[0])}")

collection_name = os.environ["COLLECTION_NAME"]

vector_store = Chroma(
    collection_name=collection_name,
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",
)

ids = vector_store.add_documents(documents=texts)
print(f"Documents added: {len(ids)}")
data = vector_store.get()
print(f"Total stored documents: {len(data['ids'])}")

print("Ingestion completed successfully")
