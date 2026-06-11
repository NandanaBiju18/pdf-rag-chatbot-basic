# PDF RAG Chatbot

A simple Retrieval-Augmented Generation (RAG) application built using Flask, FAISS, and Sentence Transformers.

## Features

* Upload PDF documents
* Extract text from PDFs
* Create semantic chunks
* Generate embeddings using Sentence Transformers
* Store vectors in FAISS
* Ask questions about uploaded PDFs
* Generate document summaries

## Tech Stack

* Python
* Flask
* PyPDF
* Sentence Transformers
* FAISS

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open:

http://127.0.0.1:5000

## Example Queries

test pdf : software engineering

* What is Waterfall Model?
* What is SRS?
* Summarize this document
