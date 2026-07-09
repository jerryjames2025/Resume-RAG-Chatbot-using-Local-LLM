import streamlit as st
import fitz  # PyMuPDF
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer


# -----------------------------
# App Configuration
# -----------------------------
st.set_page_config(
    page_title="Resume RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

LLM_MODEL = "qwen2.5:1.5b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------
# Load Embedding Model
# -----------------------------
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


embedder = load_embedding_model()


# -----------------------------
# PDF Text Extraction
# -----------------------------
def extract_text_from_pdf(uploaded_file):
    """
    Extract text page by page from uploaded PDF.
    Returns a list of dictionaries:
    [
        {"page": 1, "text": "..."},
        {"page": 2, "text": "..."}
    ]
    """
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    pages = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text


# -----------------------------
# Chunking
# -----------------------------
def chunk_resume_text(pages, chunk_size=120, overlap=30):
    """
    Splits resume text into small overlapping chunks.
    chunk_size and overlap are word-based.
    """
    chunks = []

    for page in pages:
        page_number = page["page"]
        text = clean_text(page["text"])
        words = text.split()

        start = 0
        chunk_id = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)

            if chunk_text.strip():
                chunks.append({
                    "id": f"page_{page_number}_chunk_{chunk_id}",
                    "page": page_number,
                    "text": chunk_text
                })

            start += chunk_size - overlap
            chunk_id += 1

    return chunks


# -----------------------------
# Create Embeddings
# -----------------------------
def create_embeddings(chunks):
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True
    )

    return np.array(embeddings)


# -----------------------------
# Retrieve Relevant Chunks
# -----------------------------
def retrieve_relevant_chunks(question, chunks, embeddings, top_k=4):
    """
    Finds the most relevant resume chunks for the user question.
    """
    question_embedding = embedder.encode(
        [question],
        normalize_embeddings=True
    )[0]

    scores = np.dot(embeddings, question_embedding)

    top_indices = np.argsort(scores)[::-1][:top_k]

    retrieved_chunks = []

    for index in top_indices:
        retrieved_chunks.append({
            "score": float(scores[index]),
            "page": chunks[index]["page"],
            "text": chunks[index]["text"]
        })

    return retrieved_chunks


# -----------------------------
# Generate Answer using Ollama
# -----------------------------
def generate_answer(question, retrieved_chunks):
    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context += f"\n[Source {i} | Page {chunk['page']}]\n"
        context += chunk["text"]
        context += "\n"

    prompt = f"""
You are a Resume RAG Assistant.

Your job is to answer questions only using the resume context provided below.

Rules:
1. Use only the provided resume context.
2. If the answer is not available in the resume, say: "This information is not available in the resume."
3. Be clear and professional.
4. Mention the page number when useful.
5. Do not invent skills, projects, experience, education, or achievements.

Resume Context:
{context}

User Question:
{question}

Answer:
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI assistant that answers questions based only on the uploaded resume."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📄 Resume RAG Chatbot")
st.write("Upload your resume and ask questions based on it.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of chunks to retrieve", 2, 8, 4)
    st.write("LLM Model:", LLM_MODEL)
    st.write("Embedding Model:", EMBEDDING_MODEL)

uploaded_file = st.file_uploader(
    "Upload your resume PDF",
    type=["pdf"]
)

if uploaded_file is not None:
    with st.spinner("Reading resume and building RAG index..."):
        pages = extract_text_from_pdf(uploaded_file)
        chunks = chunk_resume_text(pages)
        embeddings = create_embeddings(chunks)

        st.session_state["pages"] = pages
        st.session_state["chunks"] = chunks
        st.session_state["embeddings"] = embeddings

    st.success("Resume processed successfully!")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Pages", len(pages))

    with col2:
        st.metric("Chunks", len(chunks))

    with col3:
        st.metric("Embedding Size", embeddings.shape[1])

    with st.expander("Preview extracted resume text"):
        for page in pages:
            st.subheader(f"Page {page['page']}")
            st.write(page["text"][:1500])

    st.divider()

    st.subheader("Ask questions about the resume")

    question = st.text_input(
        "Your question",
        placeholder="Example: What projects are mentioned in this resume?"
    )

    if st.button("Ask"):
        if question.strip() == "":
            st.warning("Please enter a question.")
        else:
            with st.spinner("Searching resume and generating answer..."):
                retrieved_chunks = retrieve_relevant_chunks(
                    question=question,
                    chunks=st.session_state["chunks"],
                    embeddings=st.session_state["embeddings"],
                    top_k=top_k
                )

                answer = generate_answer(question, retrieved_chunks)

            st.subheader("Answer")
            st.write(answer)

            with st.expander("Retrieved Resume Chunks"):
                for i, chunk in enumerate(retrieved_chunks, start=1):
                    st.markdown(f"### Source {i} | Page {chunk['page']}")
                    st.write(f"Similarity Score: `{chunk['score']:.4f}`")
                    st.write(chunk["text"])

else:
    st.info("Please upload a resume PDF to start.")