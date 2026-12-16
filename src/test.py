from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

embedding_model = OpenAIEmbeddings(
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL"),
    model="gemini-embedding-001",
    check_embedding_ctx_length=False
)
model = ChatOpenAI(
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL"),
    model="gemma-4-26b-it"
)

text = "Why to play football daily give any 2 reasons?"

vector = embedding_model.embed_query(text)
print("Vector Dimentions:",len(vector))
print("First 5 values:",vector[:5])

response = model.invoke(text)
print(response.content)
