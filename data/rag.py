from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# Load PDF
loader = PyPDFLoader("data/gone book.pdf")
documents = loader.load()

# Remove first few pages (copyright pages)
documents = documents[5:]


# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)


# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Create FAISS vector database
db = FAISS.from_documents(chunks, embeddings)


# Save vector database
db.save_local("vectorstore")

print("Vector database created successfully")