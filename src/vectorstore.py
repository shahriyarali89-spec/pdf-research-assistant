
import os  # Read API credentials from environment variables
from pathlib import Path  # Work with directory paths
from dotenv import load_dotenv  # Load settings from .env
#(Should Only be run once, if it runs more then duplicates are generated.)
from langchain_openai import OpenAIEmbeddings  # Connect to your embedding API
from langchain_chroma import Chroma  # Store and search vectors in Chroma
from ingestion import load_pdf  # Reuse your PDF ingestion function
from chunking import split_documents  # Reuse your chunking function

load_dotenv()  # Load your FreeLLMAPI settings

embedding_model = OpenAIEmbeddings(
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL"),
    model="gemini-embedding-001",
    check_embedding_ctx_length=False,
)

PDF_PATH = Path("data/pdfs/attention_is_all_you_need.pdf")
CHROMA_PATH = Path("data/chroma")  # Folder where Chroma will persist its database

documents = load_pdf(PDF_PATH)  # Extract text from the PDF
chunks = split_documents(documents)  # Split the pages into smaller documents

vectorstore = Chroma.from_documents(
    documents=chunks,  # Store text chunks with their metadata
    embedding=embedding_model,  # Generate embeddings through your configured API
    collection_name="attention_paper",  # Name this collection in Chroma
    persist_directory=str(CHROMA_PATH),  # Save the database to disk
)


print("Chunks stored:", vectorstore._collection.count())  # Verify the number of stored records
print("Database location:", CHROMA_PATH)
