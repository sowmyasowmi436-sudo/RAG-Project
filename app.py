from pdf_export import export_to_pdf
import os
import streamlit as st

from utils import process_pdf

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ---------------- PAGE ---------------- #

st.set_page_config(
    page_title="AI Book Reader",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Book Reader")
st.write("Upload a PDF and ask questions about it.")

# ---------------- SIDEBAR ---------------- #

with st.sidebar:

    st.header("📄 Upload PDF")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    st.markdown("---")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.write("### About")

    st.write("""
AI Book Reader

Powered by

• Ollama
• LangChain
• FAISS
• Streamlit
""")

# ---------------- NO PDF ---------------- #

if uploaded_file is None:

    st.info("👈 Upload a PDF to begin.")

    st.stop()

# ---------------- SAVE PDF ---------------- #

with open("uploaded_book.pdf", "wb") as f:
    f.write(uploaded_file.getbuffer())

# ---------------- PROCESS PDF ---------------- #

# Process only when a new PDF is uploaded

if (
    "current_file" not in st.session_state
    or st.session_state.current_file != uploaded_file.name
):

    with st.spinner("📚 Reading and indexing your book..."):

        process_pdf("uploaded_book.pdf")

    st.session_state.current_file = uploaded_file.name

st.success("✅ PDF Ready!")

# ---------------- LOAD EMBEDDINGS ---------------- #

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LOAD VECTORSTORE ---------------- #

vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ---------------- METRICS ---------------- #

col1, col2 = st.columns(2)

with col1:
    st.metric("Chunks", len(vectorstore.docstore._dict))

with col2:
    st.metric("Model", "gone-bot")

# ---------------- LLM ---------------- #

llm = Ollama(model="gone-bot")

system_prompt = """
You are an AI Book Reader.

Answer ONLY using the supplied context.

If the answer is not found, reply:

'I could not find that information in the uploaded book.'

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)

rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain
)

# ---------------- CHAT HISTORY ---------------- #

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------- CHAT ---------------- #

question = st.chat_input("Ask a question about your PDF...")

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("📚 Searching the book..."):

            response = rag_chain.invoke(
                {
                    "input": question
                }
            )

            answer = response["answer"]

            st.markdown(answer)

            st.divider()

            st.subheader("📄 Sources")

            for doc in response["context"]:

                page = doc.metadata.get("page", 0)

                with st.expander(f"Page {page+1}"):

                    st.write(doc.page_content)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

# ---------------- SUMMARY ---------------- #

st.divider()

if st.button("📝 Generate Summary"):

    with st.spinner("Generating summary..."):

        response = rag_chain.invoke(
            {
                "input": """
Summarize the uploaded book.

Include:

- Main idea
- Important characters
- Major events
- Ending

Keep it under 500 words.
"""
            }
        )

        st.subheader("📖 Book Summary")

        st.write(response["answer"])
        export_to_pdf(
    "Book Summary",
    response["answer"],
    "summary.pdf"
)

with open("summary.pdf", "rb") as pdf:
    st.download_button(
        "📄 Download Summary PDF",
        pdf,
        file_name="summary.pdf",
        mime="application/pdf"
    )

# ---------------- QUIZ ---------------- #

if st.button("🎯 Generate Quiz"):

    with st.spinner("Creating quiz..."):

        response = rag_chain.invoke(
            {
                "input": """
Create a quiz from the uploaded book.

Generate:

1. Five Multiple Choice Questions

2. Four options each

3. Show answers at the end.
"""
            }
        )

        st.subheader("🎯 AI Quiz")

        st.write(response["answer"])
# ---------------- DOWNLOAD CHAT ---------------- #

chat_text = ""
        

for message in st.session_state.messages:
    chat_text += f"{message['role']}:\n{message['content']}\n\n"

st.download_button(
    "📥 Download Chat",
    chat_text,
    file_name="chat_history.txt",
    mime="text/plain"
)
# ---------------- FLASHCARDS ---------------- #

st.divider()

if st.button("📚 Generate Flashcards"):

    with st.spinner("Creating flashcards..."):

        response = rag_chain.invoke(
            {
                "input": """
Create 10 flashcards from the uploaded book.

Format:

Question:
...

Answer:
...

Each flashcard should test an important concept.
"""
            }
        )

        st.subheader("📚 AI Flashcards")

        st.write(response["answer"])
        # ---------------- STUDY NOTES ---------------- #

st.divider()

if st.button("📝 Generate Study Notes"):

    with st.spinner("Generating study notes..."):

        response = rag_chain.invoke(
            {
                "input": """
Create study notes from the uploaded book.

Requirements:

- Use bullet points
- Mention important ideas
- Mention important characters
- Mention important events
- Keep it concise.
"""
            }
        )

        st.subheader("📝 Study Notes")

        st.write(response["answer"])
        