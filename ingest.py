from langchain_community.document_loaders import PyPDFLoader
print("✅ Imported PyPDFLoader")

from langchain_text_splitters import RecursiveCharacterTextSplitter
print("✅ Imported Text Splitter")

from langchain_community.vectorstores import FAISS
print("✅ Imported FAISS")

from langchain_community.embeddings import HuggingFaceEmbeddings
print("✅ Imported Embeddings")


print("Loading PDF...")

loader = PyPDFLoader("data/gone book.pdf")
documents = loader.load()

print("Pages loaded:", len(documents))

documents = documents[20:-20]

print("After removing unwanted pages:", len(documents))

documents = [
    doc for doc in documents
    if len(doc.page_content.strip()) > 200
]

print("After cleaning:", len(documents))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Chunks:", len(chunks))

print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")

db = FAISS.from_documents(chunks, embeddings)

print("Saving database...")

db.save_local("faiss_index")

print("Done!")