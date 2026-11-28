import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

MODEL = "qwen3:1.7b"

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = Chroma(
    collection_name=os.environ["COLLECTION_NAME"],
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",
)

user_query = input("Please enter your question: ")

search_results: list[tuple[Document, float]] = (
    vector_store.similarity_search_with_score(
        query=user_query,
        k=3
    )
)

llm = init_chat_model(f"ollama:{MODEL}", temperature=0)


def format_docs(docs: list[tuple[Document, float]]):
    return "\n\n".join(doc.page_content for doc, _ in docs)


context = format_docs(search_results)
# print(context)

prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context.
If the context does not contain the answer, say you don't know.
Context: {context}
Question: {question}
Provide a detailed answer:"""
)
# print(prompt_template)

messages = prompt_template.format_messages(context=context, question=user_query)

print(messages[0].content)

response = llm.invoke(messages)

print(response.content)
