import os  # Read the API credentials
from dotenv import load_dotenv  # Load settings from .env
from langchain_openai import ChatOpenAI  # Connect to the chat model
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint # If FREELLMAPI does'nt work then Connect to HF Chat Model
from langchain_core.prompts import ChatPromptTemplate  # Build the instruction prompt
from langchain_core.output_parsers import StrOutputParser  # Return plain text
from langchain_core.exceptions import LangChainException  # Handle LangChain errors

# Support running as a module or directly from the src directory
try:
    from .retrieval import retrieve_relevant, get_overview_context_pages
except ImportError:
    from retrieval import retrieve_relevant, get_overview_context_pages

load_dotenv()  # Load FreeLLMAPI settings


llm1 = HuggingFaceEndpoint(   
    repo_id="openai/gpt-oss-20b",
    task = "text-generation"
)

model = ChatHuggingFace(llm=llm1)

llm = ChatOpenAI(
    model= "gemini-3.1-flash-lite",  # Use your configured chat model
    api_key=os.getenv("FREELLMAPI_API_KEY"),
    base_url=os.getenv("FREELLMAPI_BASE_URL"),
    temperature=0,  # Keep answers focused on the supplied context
)

parser = StrOutputParser()  # Convert the model response into plain text

prompt = ChatPromptTemplate.from_template("""
You are a PDF research assistant.

Answer the user's question using only the supplied context.

Grounding and citation rules:
- Cite factual claims with the page number provided in the context,
  using the format [Page 5].
- Put citations next to the claims they support.
- Do not invent facts, page numbers, or citations.
- If the context does not support the answer, say so clearly.
- If evidence is incomplete, explain what is missing.
- Preserve the source's technical meaning and terminology.

Numerical formatting rules:
- Format numerical answers clearly, using labels and units.
- Use bullet points for several related values.
- Use a table when comparing multiple models, configurations,
  or sets of measurements.
- Preserve the exact values, units, and qualifiers in the context.
- Do not invent, estimate, or silently round values.
- If you calculate a value, show the calculation and label it
  as calculated rather than directly reported by the paper.
- Cite the page supporting each numerical claim.

Context:
{context}

Question:
{question}

Answer:
""")

def is_overview_question(question: str) -> bool:
    # Convert the question to lowercase so matching is case-insensitive
    question = question.lower().strip()
    # Questions that ask for a high-level explanation of the paper
    overview_phrases = [
        "what is the paper about",
        "what does the paper discuss",
        "what is the main idea",
        "what is the main contribution",
        "what are the main contributions",
        "what problem does the paper address",
        "what problem does the paper solve",
        "give me an overview",
        "give an overview",
        "summarize the paper",
        "summary of the paper",
    ]
    # Return True when the question matches an overview pattern
    return any(phrase in question for phrase in overview_phrases)


def answer_question(question: str) -> str:
    # Reject empty input before making any API requests
    question = question.strip()

    if not question:
        return "Please enter a question about the PDF."

    # Use the paper's opening pages for broad overview questions
    if is_overview_question(question):
        overview_pages = get_overview_context_pages(pages=2)

        # Stop if the overview pages could not be loaded
        if not overview_pages:
            return "I couldn't load the paper's overview pages."

        # Label the opening pages so the model can cite them
        context = "\n\n".join(
            f"[Page {page}]\n{content}"
            for page, content, metadata in overview_pages
        )

    else:
        # Use strict semantic retrieval for specific questions
        results = retrieve_relevant(question)

        # Stop if no passages pass the strict cutoff
        if not results:
            return (
                "I couldn't retrieve sufficiently relevant passages "
                "to answer this question confidently. Try rephrasing "
                "your question or including a specific topic from the paper."
            )

        # Extract the documents from the (document, distance) pairs
        docs = [doc for doc, distance in results]

        # Label each retrieved passage with its PDF page
        context = "\n\n".join(
            f"[Page {doc.metadata['page']}]\n{doc.page_content}"
            for doc in docs
        )

    # Build the RAG pipeline after either retrieval path has created context
    chain = prompt | llm | parser # This is for FREELLMAPI Chat Model
    #chain = prompt | model | parser # This is for Hugging Face Chat Model

    # Make one chat-model API request using the selected context
    return chain.invoke({
        "context": context,
        "question": question,
    })

if __name__ == "__main__":
    # These questions are for terminal testing only
    test_questions = [
        "How many attention heads are used?",
        "Why does the model use positional encoding?",
        "What equipment was used for training?",
    ]

    for question in test_questions:
        print(f"\nQUESTION: {question}")

        try:
            # Run retrieval and answer generation
            print(answer_question(question))
        except Exception as error:
            # Display a failure without hiding its actual cause
            print(f"Could not generate an answer: {error}")
