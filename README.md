This project is a Retrieval-Augmented Generation (RAG) system that allows users to:

Upload documents (PDF, DOCX, TXT, PPTX, Images)

Automatically extract text + images + tables

Search relevant document chunks using FAISS vector search

Re-rank results with a Cross-Encoder

Generate accurate answers using LLM models (Llama 3, Mistral via Ollama)

View citations and extracted images

View full chat history

Store everything in MongoDB

The system combines deep learning, NLP, embeddings, and document processing to create a lightweight, local, privacy-friendly AI assistant.

🎯 Features
🔹 Document Upload

Supports PDF, DOCX, PPTX, TXT, JPG, PNG, WEBP

Extracts:

Text

Tables

Embedded images

OCR for slide images and standalone images

🔹 Semantic Search (RAG)

Sentence-transformer embeddings

FAISS vector store (cosine similarity)

Cross-encoder reranking for accuracy

🔹 AI Answer Generation

Uses Ollama models:

llama3:8b (default)

llama3

mistral:latest

Answers only from the document (grounded)

🔹 Citations

Shows source filename

Shows preview text

Shows page numbers

Shows extracted images (PDF or PPT images)

🔹 History

MongoDB stores chat messages + timestamps

Persistent even after restart

🔹 User Interface

Modern UI built with React + Tailwind CSS

Fixed left panel

Scrollable right panel

File name preview

Clean answer layout

🛠️ Tech Stack
Frontend

React (Vite)

Tailwind CSS

Backend

FastAPI

Python 3

MongoDB

FAISS

pdfplumber, python-docx, python-pptx, pytesseract

LLM

Ollama (local models)
