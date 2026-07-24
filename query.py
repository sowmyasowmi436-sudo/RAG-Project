from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load Embeddings & FAISS Index
print("Loading FAISS vector database...")

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

vectorstore = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create Retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Load Ollama Model
llm = Ollama(model="llama3.2")  # or llama3.2 if using that model

# Prompt Template
system_prompt = (
    "You are an expert on the book 'Gone'. "
    "Answer the user's question using ONLY the provided context. "
    "If the answer is not found in the context, say "
    "'I could not find that information in the book.'\n\n"
    "Context:\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# Create RAG Chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

print("\n✅ RAG Chatbot is ready!")
print("Type 'exit' to quit.\n")

# Interactive Question Loop
while True:
    user_query = input("Ask your question: ")

    if user_query.lower() == "exit":
        print("Goodbye!")
        break

    response = rag_chain.invoke({"input": user_query})

    print("\n--- ANSWER ---")
    print(response["answer"])
    print()