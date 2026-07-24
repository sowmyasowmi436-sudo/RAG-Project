# 📚 AI Book Reader (RAG Chatbot)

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

### 📚 AI home

![home](screenshots/home.png)

## Author

Sowmi