import os  # Read your FreeLLMAPI credentials
from dotenv import load_dotenv  # Load environment settings
from langchain_openai import OpenAIEmbeddings  # Convert questions into vectors
from langchain_chroma import Chroma  # Access the existing vector database

load_dotenv()  # Load variables from .env
# Fail early if the required API settings are missing
if not os.getenv("FREELLMAPI_API_KEY") or not os.getenv("FREELLMAPI_BASE_URL"):
    raise ValueError("Set FREELLMAPI_API_KEY and FREELLMAPI_BASE_URL in .env")

embedding_model = OpenAIEmbeddings(
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL"),
    model="gemini-embedding-001",
    check_embedding_ctx_length=False,
)

vectorstore = Chroma(
    collection_name="attention_paper",  # Open the existing collection
    embedding_function=embedding_model,
    persist_directory="data/chroma",
)

MAX_DISTANCE = 0.65  # Initial experimental cutoff; validate with more questions

def inspect_retrieval(question: str, k: int = 4):
    # Print the exact question being sent to the embedding model
    print(f"\nQuery being tested: {question!r}")

    # Search once and return each document with its raw distance
    results = vectorstore.similarity_search_with_score(question, k=k)

    # Display the distance and whether each result passes the cutoff
    for index, (doc, distance) in enumerate(results, start=1):
        status = "PASS" if distance <= MAX_DISTANCE else "REJECT"

        print(f"\n--- Result {index}: {status} ---")
        print(f"Distance: {distance:.4f}")
        print(f"Page: {doc.metadata.get('page')}")
        print(doc.page_content[:500])

    # Return the results so other code can inspect them if needed
    return results


def get_overview_context_pages(pages: int = 2):
    # Get the stored documents directly from Chroma without embedding a question
    data = vectorstore.get()

    # Store the documents together with their page numbers
    documents = []

    for content, metadata in zip(data["documents"], data["metadatas"]):
        page = metadata.get("page")

        # Keep only the requested opening pages
        if page is not None and int(page) <= pages:
            documents.append((int(page), content, metadata))

    # Sort the pages so the model receives them in document order
    documents.sort(key=lambda item: item[0])

    return documents


def retrieve_relevant(question: str, k: int = 4):
    # Search the existing database and return each document's raw distance
    results = vectorstore.similarity_search_with_score(question, k=k)

    # Keep only results closer than the experimental cutoff
    relevant = [
        (doc, distance)
        for doc, distance in results
        if distance <= MAX_DISTANCE
    ]

    if not relevant:
        print("No sufficiently relevant passages found.")
        return []

    print(f"Accepted {len(relevant)} of {len(results)} retrieved chunks.")

    for doc, distance in relevant:
        print(
            f"Page {doc.metadata.get('page')} "
            f"| distance={distance:.4f}"
        )

    return relevant


if __name__ == "__main__":
    # Mix questions the paper answers with one it likely does not
    questions = [
        "What training setup and hardware do the authors report?",
        "What is multi-head attention?",
        "Why do Transformers use positional encoding?",
        "How does self-attention differ from recurrent layers?",
        "What does the paper say about quantum computing?",
        "Where did the research take place?",
    ]

    # Test each question once and display its retrieval results
    for question in questions:
        inspect_retrieval(question)
