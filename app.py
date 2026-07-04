import streamlit as st

from utils.pdf_reader import extract_text
from utils.text_splitter import split_text
from utils.embeddings import create_vector_store, search_vector_store
from utils.llm import get_llm, answer_question

st.set_page_config(
    page_title="AI PDF Question Answering",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI PDF Question Answering System")
st.write("Upload a PDF and ask questions about its contents.")

uploaded_file = st.file_uploader(
    "Choose a PDF",
    type="pdf"
)

if uploaded_file is not None:

    st.success(f"{uploaded_file.name} uploaded successfully!")

    text = extract_text(uploaded_file)

    chunks = split_text(text)

    vector_store = create_vector_store(chunks)

    st.success("✅ Vector Database Created Successfully!")

    st.write("Number of Chunks:", len(chunks))

    if chunks:
        st.subheader("First Chunk")
        st.write(chunks[0])

    # -----------------------------
    # Ask Question
    # -----------------------------
    question = st.text_input("Ask a question about the PDF")

    if question:

        docs = search_vector_store(vector_store, question)

        llm = get_llm()

        answer = answer_question(llm, docs, question)

        st.subheader("Answer")

        st.write(answer)