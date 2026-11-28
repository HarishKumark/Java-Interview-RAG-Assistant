import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from operator import itemgetter
from langchain_core.output_parsers import StrOutputParser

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

llm = init_chat_model(f"ollama:{MODEL}", temperature=0)


def retrieve_docs(query: str) -> list[tuple[Document, float]]:
    return vector_store.similarity_search_with_score(
        query=query,
        k=3
    )


def format_docs_with_sources(
        docs: list[tuple[Document, float]]
) -> str:
    formatted = []

    for doc, score in docs:
        source = doc.metadata.get(
            "source",
            doc.metadata.get("filename", "Unknown")
        )

        formatted.append(
            f"Source: {source}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n".join(formatted)


def extract_sources(
        docs: list[tuple[Document, float]]
) -> list[dict]:
    sources = []

    for doc, score in docs:
        sources.append({
            "filename": doc.metadata.get(
                "source",
                doc.metadata.get("filename", "Unknown")
            ),
            "score": score
        })

    return sources


prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context.
If the context does not contain the answer, say you don't know.

Context: {context}
Question: {question}

Provide a detailed answer:"""
)


def print_prompt(prompt):
    print("\n========== PROMPT SENT TO LLM ==========")
    print(prompt.to_string())
    print("========================================\n")

    return prompt


retrieval_chain = (
        RunnablePassthrough.assign(
            documents=RunnableLambda(itemgetter("question"))
                      | retrieve_docs
        )
        | RunnablePassthrough.assign(
    context=RunnableLambda(itemgetter("documents"))
            | format_docs_with_sources,

    sources=RunnableLambda(itemgetter("documents"))
            | extract_sources
)
        | RunnablePassthrough.assign(
    answer=prompt_template | RunnableLambda(print_prompt) | llm | StrOutputParser()
))

if __name__ == "__main__":

    user_query = input("Please enter your question: ")

    response = retrieval_chain.invoke({
        "question": user_query
    })

    print("\nAnswer:")
    print(response["answer"])

    print("\nRetrieved sources:")

    for source in response["sources"]:
        print(f"Filename: {source['filename']}")
        print(f"Distance: {source['score']:.4f}")
        print("-" * 50)
