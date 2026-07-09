# Resume RAG Chatbot using Local LLM

A local **Retrieval-Augmented Generation (RAG)** chatbot that allows users to upload a resume PDF and ask questions based on its content.

The system extracts text from the resume, splits it into chunks, creates transformer-based embeddings, retrieves the most relevant sections, and generates answers using a local Ollama LLM.

---

## Project Overview

This project demonstrates a basic but complete RAG pipeline using a resume document as the knowledge source.

The chatbot can answer questions such as:

- What are the candidate's main skills?
- What projects are mentioned in the resume?
- Does the candidate have machine learning experience?
- What education details are available?
- Generate a professional summary based on the resume.
- What improvements can be made to the resume?

The main goal of this project is to understand how RAG works before upgrading it into an advanced agentic AI career assistant.

---

## Features

- Upload resume PDF
- Extract text from PDF using PyMuPDF
- Split resume text into overlapping chunks
- Generate embeddings using Sentence Transformers
- Perform semantic similarity search
- Retrieve relevant resume sections
- Generate answers using a local Ollama LLM
- Display retrieved chunks with similarity scores
- Streamlit-based interactive web interface
- No external paid API required
- Runs fully on local machine

---

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- Sentence Transformers
- NumPy
- Ollama
- Qwen local LLM

---

## RAG Pipeline

```text
Resume PDF
    ↓
Text Extraction
    ↓
Text Cleaning
    ↓
Chunking
    ↓
Embedding Generation
    ↓
Vector Similarity Search
    ↓
Relevant Chunk Retrieval
    ↓
LLM Answer Generation
    ↓
Final Answer
```

---

## Project Structure

```text
Resume-RAG-Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── .streamlit/
    └── config.toml
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Resume-RAG-Chatbot.git
cd Resume-RAG-Chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Requirements

Create a `requirements.txt` file with the following packages:

```txt
streamlit
pymupdf
sentence-transformers
numpy
ollama
```

---

## Ollama Setup

This project uses Ollama to run the LLM locally.

### 1. Install Ollama

Download and install Ollama from:

```text
https://ollama.com
```

### 2. Pull the Local LLM Model

```bash
ollama pull qwen2.5:1.5b
```

### 3. Start Ollama Server

```bash
ollama serve
```

Keep this terminal running while using the application.

---

## Streamlit Configuration

To avoid Streamlit watcher issues with the `transformers` package, create this file:

```text
.streamlit/config.toml
```

Add the following:

```toml
[server]
fileWatcherType = "none"
```

---

## Run the Application

Open a new terminal, activate the virtual environment, and run:

```bash
streamlit run app.py
```

Or run with watcher disabled directly:

```bash
streamlit run app.py --server.fileWatcherType none
```

Then open the app in your browser:

```text
http://localhost:8501
```

---

## How to Use

1. Start Ollama using `ollama serve`.
2. Run the Streamlit app.
3. Upload a resume PDF.
4. Wait for the resume to be processed.
5. Ask questions about the resume.
6. View the generated answer and retrieved resume chunks.

---

## Example Questions

```text
What are the main skills in this resume?
```

```text
What projects are mentioned in this resume?
```

```text
Does this candidate have machine learning experience?
```

```text
Generate a short professional summary based on this resume.
```

```text
What improvements can be made to this resume?
```

---

## Current Model Configuration

```python
LLM_MODEL = "qwen2.5:1.5b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

---

## Key Concepts Used

### Retrieval-Augmented Generation

RAG improves LLM responses by retrieving relevant information from a document before generating an answer.

### Embeddings

The resume chunks are converted into numerical vectors using a transformer embedding model.

### Semantic Search

The user question is compared with resume chunks using cosine similarity.

### Local LLM

The final answer is generated using a local Ollama model, so no external API key is required.

---

## Troubleshooting

### Error: `No module named 'torchvision'`

This may happen because Streamlit scans the `transformers` package.

Fix:

```bash
streamlit run app.py --server.fileWatcherType none
```

Or use `.streamlit/config.toml`:

```toml
[server]
fileWatcherType = "none"
```

### Ollama Connection Error

Make sure Ollama is running:

```bash
ollama serve
```

Also check that the model is installed:

```bash
ollama list
```

### Slow First Run

The first run may take some time because the embedding model is downloaded.

---

## Future Improvements

- Add job description upload
- Resume and JD match score
- Missing skills detection
- Resume improvement suggestions
- Interview question generation
- Cover letter generation
- Multi-document RAG
- Vector database integration using Chroma or FAISS
- Agentic AI workflow with separate resume, JD, and interview agents
- Deployment using Docker
- Public demo using cloud server with Ollama

---

## Resume Bullet Point

Built a Resume RAG chatbot using Streamlit, Sentence Transformers, and Ollama that allows users to upload a resume PDF and ask questions based on its content. Implemented PDF text extraction, chunking, transformer-based embeddings, semantic similarity retrieval, local LLM response generation, and an interactive web interface for document-based question answering.

---

## Author

**Jerry James**

---

## License

This project is open-source and available for learning and portfolio purposes.
