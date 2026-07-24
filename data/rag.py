from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os


# Load API key
load_dotenv()


# -------------------------
# 1. Load PDF
# -------------------------

loader = PyPDFLoader("data/gone book.pdf")
documents = loader.load()

# Remove copyright pages
documents = documents[5:]


# -------------------------
# 2. Split PDF into chunks
# -------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)


# -------------------------
# 3. Create Embeddings
# -------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------------
# 4. Create FAISS Database
# -------------------------

db = FAISS.from_documents(
    chunks,
    embeddings
)

db.save_local("vectorstore")

print("Vector database created successfully")


# -------------------------
# 5. Load Gemini Model
# -------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.3
)


# -------------------------
# 6. Retriever
# -------------------------

retriever = db.as_retriever(
    search_kwargs={"k": 3}
)


# -------------------------
# 7. Ask Questions
# -------------------------

while True:

    question = input("\nAsk your question: ")

    if question.lower() == "exit":
        print("Bye 👋")
        break


    documents = retriever.invoke(question)


    context = "\n\n".join(
        [doc.page_content for doc in documents]
    )


    prompt = f"""
You are a helpful AI assistant.

Answer the question only using the context below.

Context:
{context}


Question:
{question}
"""


    response = llm.invoke(prompt)


    print("\nAnswer:")
    print(response.content)