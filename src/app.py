import streamlit as st  # Build the web interface
from qa import answer_question  # Use the existing RAG pipeline


# ---------- Page configuration ----------

st.set_page_config(
    page_title="PDF Research Assistant",
    page_icon="📄",
    layout="centered",
)

# ---------- Sidebar ----------

with st.sidebar:
    st.header("📚 Document")

    st.write("**Attention Is All You Need**")

    st.divider()

    st.subheader("About")

    st.write(
        "Ask questions about the research paper "
        "and get answers grounded in its content."
    )

    st.divider()

    st.caption("PDF Research Assistant")

# ---------- Main page ----------

st.title("📄 PDF Research Assistant")

st.write(
    "Explore the paper by asking questions about its "
    "methods, architecture, experiments, and results."
)

# ---------- Example questions ----------

st.subheader("Try a question")

example_questions = [
    "What is the paper about?",
    "What problem does the paper address?",
    "How does multi-head attention work?",
    "Why does the model use positional encoding?",
]

# Display example questions as clickable buttons
for example in example_questions:
    if st.button(example, use_container_width=True):
        st.session_state.question = example

# ---------- Question form ----------

with st.form("question_form"):
    # Read the selected example question, if there is one
    default_question = st.session_state.get("question", "")

    # Allow the user to type their own question
    question = st.text_input(
        "Ask a question",
        value=default_question,
        placeholder="e.g. How many attention heads are used?",
    )

    # Submit the form with Enter or the button
    submitted = st.form_submit_button(
        "🔍 Ask Question",
        use_container_width=True,
    )

# ---------- Generate answer ----------

if submitted:

    # Check that the user entered a question
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        # Show progress while the RAG pipeline runs
        with st.spinner("Searching the paper..."):

            try:
                # Send the question to the existing QA pipeline
                answer = answer_question(question)

                # Display the answer
                st.subheader("Answer")
                st.markdown(answer)

            except Exception as error:
                # Display a temporary development error message
                st.error(f"Could not generate an answer: {error}")
                