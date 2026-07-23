from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


print("Loading PDF...")

# Load PDF
loader = PyPDFLoader("data/gone book.pdf")
documents = loader.load()

print("Pages loaded:", len(documents))


# Remove first few pages (copyright pages)
# Remove front matter and end matter
documents = documents[20:-20]

print("After removing unwanted pages:", len(documents))


# Remove empty/small pages
documents = [
    doc for doc in documents
    if len(doc.page_content.strip()) > 200
]

print("After cleaning pages:", len(documents))


print("Creating chunks...")

# Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Chunks created:", len(chunks))


print("\nFirst chunk:")
print(chunks[0].page_content[:500])


print("\nCreating embeddings...")

# Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


print("Creating FAISS vector database...")

# Create FAISS database
db = FAISS.from_documents(
    chunks,
    embeddings
)


print("Saving vector database...")

# Save database
db.save_local("vectorstore")


print("\n✅ Vector database created successfully!")