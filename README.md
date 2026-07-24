# 📚 AI Book Reader (RAG Chatbot)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)

An AI-powered Book Reader built using **LangChain**, **FAISS**, **Ollama**, and **Streamlit**.

Users can upload any PDF and:
- 💬 Chat with the book
- 📝 Generate summaries
- 🎯 Generate quizzes
- 📚 Create flashcards
- 📄 View source pages
- 📥 Download chat history

---

## Features

- PDF Upload
- Retrieval-Augmented Generation (RAG)
- Local LLM with Ollama
- FAISS Vector Search
- AI Summary
- AI Quiz Generator
- AI Flashcards
- Chat History Download
- Source References

---

## Tech Stack

- Python
- Streamlit
- LangChain
- FAISS
- Ollama
- HuggingFace Embeddings

---
## How It Works

1. User uploads a PDF document
2. PDF text is extracted and split into chunks
3. HuggingFace embeddings convert text into vectors
4. FAISS stores and retrieves relevant information
5. Ollama LLM generates answers using retrieved context
6. Streamlit provides the interactive UI

## Installation

```bash
git clone <repository-url>
cd rag-project

python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
```

---

## Project Structure

```
rag-project/
│
├── app.py
├── utils.py
├── ingest.py
├── query.py
├── pdf_export.py
├── requirements.txt
├── data/
└── README.md
```

---
## Demo

The AI Book Reader allows users to interact with any uploaded PDF using a local AI model.

Users can:
- Upload books or documents
- Ask questions based on the PDF
- Generate summaries and quizzes
- Create revision flashcards
- View relevant source pages

## Future Improvements

- Voice Input
- Multiple PDF Support
- Text-to-Speech
- Online Deployment

---
## 📸 Screenshots

### 🏠 Home Page

![Home](screenshots/home.png)

---

### 📄 Upload PDF

![Upload](screenshots/upload.png)

---

### 💬 Chat with AI

![Chat](screenshots/chat.png)

---

### 📝 Book Summary

![Summary](screenshots/summary.png)

---

### 🎯 AI Quiz

![Quiz](screenshots/quiz.png)

---


## Author

**Sowmi**

AI & Data Science Enthusiast | Python Developer