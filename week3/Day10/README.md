# RAG-Based Knowledge Retrieval System

A Retrieval-Augmented Generation (RAG) project that uses **Sentence Transformers, Zilliz Cloud (Milvus), and Groq LLM** to retrieve relevant information from a custom knowledge base and generate context-aware answers.

## Overview

This project demonstrates how to build a basic RAG pipeline by converting text documents into vector embeddings, storing them in a vector database, retrieving relevant information through semantic similarity search, and passing the retrieved context to an LLM for answer generation.

The current knowledge base contains educational information about common diseases.

## Tech Stack

- **Python** – Core programming language
- **Sentence Transformers** – Text embedding generation
- **all-MiniLM-L6-v2** – Embedding model
- **Zilliz Cloud (Milvus)** – Vector database
- **Groq API** – LLM inference
- **python-dotenv** – Environment variable management
- **NumPy** – Numerical operations

## Architecture

```text
             Knowledge_Base.txt
                     |
                     v
              Text Splitting
                     |
                     v
            Sentence Transformer
                     |
                     v
            Document Embeddings
               (384 Dimensions)
                     |
                     v
              Zilliz Cloud
             Vector Database
                     |
                     |
User Question        |
      |              |
      v              |
Query Embedding      |
      |              |
      v              |
Semantic Similarity Search
      |
      v
Retrieve Top 3 Relevant Documents
      |
      v
  Retrieved Context
      |
      v
    Groq LLM
      |
      v
   Final Answer
```

## How It Works

### 1. Load Knowledge Base

Read the custom text file containing information about common diseases.

### 2. Text Splitting

Split the content into individual paragraphs to create smaller units of information for retrieval.

### 3. Generate Embeddings

Use `all-MiniLM-L6-v2` to convert each paragraph into a numerical vector.

- Total paragraphs: 18
- Embedding dimensions: 384
- Output shape: `(18, 384)`

Embeddings are normalized to support cosine similarity search.

### 4. Store Data in Zilliz

Store each document as a record containing:

| Field       | Description                |
| ----------- | -------------------------- |
| primary_key | Unique document identifier |
| vector      | 384-dimensional embedding  |
| text        | Original paragraph         |

The collection is named `disease_knowledge`.

### 5. Query Embedding

Convert the user's question into a vector using the same embedding model used for the documents.

### 6. Semantic Search

Search the Zilliz collection using cosine similarity to retrieve the top 3 relevant paragraphs.

### 7. Context Retrieval

Extract the original text associated with the retrieved vectors and combine it into a context string.

### 8. LLM Generation

Send the user's question and retrieved context to the Groq API.

The LLM generates an answer using the retrieved information as its reference.

## Project Structure

```text
Day10/
│
├── Knowledge_Base.txt
├── vector_database.py
├── .env
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Day10
```

### 2. Create Virtual Environment

```bash
uv venv
```

Activate the environment in your VS Code terminal:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
uv add sentence-transformers pymilvus groq python-dotenv numpy
```

### 4. Configure Environment Variables

Create a `.env` file in the project directory.

```env
GROQ_API_KEY=your_groq_api_key
MODEL=your_groq_model

ZILLIZ_URI=your_zilliz_cluster_endpoint
ZILLIZ_TOKEN=your_zilliz_token
```

Keep your API keys and tokens private. Never commit `.env` to GitHub.

### 5. Run the Project

```bash
python vector_database.py
```

## Key Concepts Learned

- Understanding text embeddings
- Converting paragraphs into numerical vectors
- Understanding vector dimensions
- Normalized embeddings
- Creating and managing vector database collections
- Understanding IDs, vectors, and payloads
- Inserting and upserting records
- Semantic similarity search
- Cosine similarity
- Retrieving relevant context
- Connecting an LLM with a vector database
- Understanding the RAG architecture

## Future Improvements

- Separate ingestion and query pipelines.
- Implement document chunking with configurable chunk sizes.
- Add metadata filtering.
- Improve retrieval using reranking.
- Build an interactive chatbot interface.
- Add support for multiple knowledge-base documents.
- Implement conversation history.

## Important Note

This is an educational RAG project built around a custom knowledge base. Its generated responses are not a substitute for professional medical advice, diagnosis, or treatment.

---

**Learning RAG one step at a time.**
