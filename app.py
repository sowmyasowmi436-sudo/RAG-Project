import os
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Page setup
st.set_page_config(page_title="Book Reader RAG Chatbot", page_icon="📚")
st.title("📚 Book Reader RAG Chatbot")

# Initialize session state for vectorstore and chain
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for file upload
with st.sidebar:
    st.header("1. Upload Book")
    uploaded_file = st.file_uploader("Upload a PDF book", type=["pdf"])

    if uploaded_file and st.button("Process Book"):
        with st.spinner("Processing PDF and generating embeddings..."):
            # Save uploaded PDF temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            # Load and split PDF
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)

            # Create embeddings and vector store
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vectorstore = FAISS.from_documents(splits, embeddings)
            retriever = vectorstore.as_retriever()

            # Set up LLM & QA Chain
            llm = Ollama(model="gone-bot")  # change to your model (e.g. llama3.2)
            
            system_prompt = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer "
                "the question. If you don't know the answer, say that you "
                "don't know.\n\n"
                "{context}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])

            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            st.session_state.rag_chain = create_retrieval_chain(retriever, question_answer_chain)

            # Clean up temp file
            os.remove(tmp_path)
            
            st.success("Book processed! You can now ask questions below.")

# Chat Interface
st.header("2. Ask Questions")

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask something about your uploaded book..."):
    if not st.session_state.rag_chain:
        st.warning("Please upload a PDF book and click 'Process Book' first!")
    else:
        # Display user question
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Generate answer from RAG pipeline
        with st.spinner("Searching the book..."):
            response = st.session_state.rag_chain.invoke({"input": prompt})
            answer = response["answer"]

        # Display answer
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})