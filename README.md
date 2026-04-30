# 🚀 AI-Powered Semantic Search Engine
### Built with Python, PostgreSQL, and pgvector

This project implements a **Semantic Search System** that understands the actual meaning and context of a query instead of just matching keywords.

---

## 🌟 Key Features
- **Semantic Intelligence:** Uses the `all-MiniLM-L6-v2` AI model to generate 384-dimensional text embeddings.
- **Vector Database:** Utilizes **PostgreSQL** with the **pgvector** extension for high-performance vector storage and retrieval.
- **Similarity Scoring:** Implements **Cosine Similarity** to calculate and display a match percentage for each search result.
- **Data Integrity:** Optimized with **SQL Unique Constraints** to prevent duplicate content.
- **Containerized Environment:** Fully runs on **Docker** for easy setup and portability.

---

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **Database:** PostgreSQL (using Docker)
- **AI Model:** Sentence-Transformers (Hugging Face)
- **Drivers:** Psycopg (Binary)

---

## 🚀 Quick Setup Guide

### 1. Run the Database (Docker)
Ensure Docker Desktop is running, then execute:
```bash
docker run --name pg_vector -e POSTGRES_PASSWORD=123 -p 5433:5432 -d pgvector/pgvector:pg17
```

### 2. Configure the Database
Connect to your DB and run the following SQL:
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE "AI_Data" (
    id serial PRIMARY KEY,
    content text UNIQUE,
    embedding vector(384)
);
```

### 3. Install Dependencies
```bash
pip install psycopg[binary] sentence-transformers
```

### 4. Run the Search Engine
```bash
python PGvector.py
```

---

## 📊 How it Works
When you enter a query like *"nutritious snacks"*, the system:
1. Converts the query into a **vector**.
2. Calculates the **cosine distance** between the query and stored data.
3. Displays the **Top 3** results with their **Similarity Percentage**.

---
*Developed as part of an AI Research & Implementation Task.*
