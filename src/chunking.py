
from pathlib import Path  # Helps us work with file paths
from ingestion import load_pdf  # Reuse the PDF loader you already built
from langchain_core.documents import Document  # Represents text plus metadata
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Splits long text into smaller chunks

PDF_PATH = Path("data/pdfs/attention_is_all_you_need.pdf")

CHUNK_SIZE = 800  # Maximum target chunk size, measured in characters
CHUNK_OVERLAP = 150  # Repeats some text between chunks to preserve context


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,  # Aim for chunks of about 800 characters
        chunk_overlap=CHUNK_OVERLAP,  # Keep 150 characters overlapping between neighboring chunks
        add_start_index=True,  # Store each chunk's starting character position in its source page
    )

    return splitter.split_documents(documents)  # Split the documents while preserving their metadata


if __name__ == "__main__":
    documents = load_pdf(PDF_PATH)  # Step 1: Extract text from the PDF
    chunks = split_documents(documents)  # Step 2: Split extracted text into chunks

    print(f"Original pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks[:3], start=1):  # Inspect only the first 3 chunks
        print(f"\n--- Chunk {index} ---")
        print("Source:", chunk.metadata["source"])
        print("Page:", chunk.metadata["page"])
        print("Characters:", len(chunk.page_content))
        print("Start index:", chunk.metadata["start_index"])
        print(chunk.page_content[:300])  # Display the first 300 characters for inspection