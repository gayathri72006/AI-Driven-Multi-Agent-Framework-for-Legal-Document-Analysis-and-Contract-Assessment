import streamlit as st
import numpy as np
import faiss
import ollama
import json
import re
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx
import pyttsx3


#  Load Embedding Model

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_model()


# Initialize Voice Engine

if "engine" not in st.session_state:
    st.session_state.engine = pyttsx3.init()
    st.session_state.engine.setProperty("rate",170)

def speak(text):
    st.session_state.engine.say(text)
    st.session_state.engine.runAndWait()


#  File Reader

def read_file(uploaded_file):
    text = ""
    if uploaded_file.name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            text += page.extract_text()
    elif uploaded_file.name.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    else:
        text = uploaded_file.read().decode("utf-8")
    return text


#  Chunking

def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks


#  Create FAISS Index

def create_vector_db(chunks):
    embeddings = embed_model.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings


#  RAG Retrieval

def retrieve(query, chunks, index):
    query_vec = embed_model.encode([query])
    D, I = index.search(np.array(query_vec), k=3)
    return [chunks[i] for i in I[0]]


#  Summarization Agent

def summarize_agent(text):
    prompt = f"Summarize the following legal document clearly:\n{text}"
    response = ollama.chat(model="llama3", messages=[{"role":"user","content":prompt}])
    return response["message"]["content"]

#  Clause Classification Agent

def classify_clauses(text):
    categories = ["Indemnity","Termination","Confidentiality","Arbitration",
                  "Liability","Force Majeure","Payment"]
    results = {cat: len(re.findall(cat, text, re.IGNORECASE)) for cat in categories}
    return results

#  Risk Detection Agent

def detect_risks(text):
    high = len(re.findall(r"unlimited liability|penalty|terminate immediately", text, re.IGNORECASE))
    medium = len(re.findall(r"indemnify|damages|breach", text, re.IGNORECASE))
    low = len(re.findall(r"notice period|confidential", text, re.IGNORECASE))
    return high, medium, low


# Risk Score Formula

def calculate_risk_score(high, medium, low):
    score = (5*high + 3*medium + 1*low)
    max_score = max(score, 1)
    normalized = (score / (max_score + 5)) * 100
    return round(normalized,2)

#  Legal QA Agent

def qa_agent(question, context):
    prompt = f"Answer the legal question based only on context:\n{context}\n\nQuestion:{question}"
    response = ollama.chat(model="llama3", messages=[{"role":"user","content":prompt}])
    return response["message"]["content"]

#  Streamlit UI

st.title("Multi-Agent Legal Intelligence System")

uploaded_file = st.file_uploader("Upload Legal Document", type=["pdf","docx","txt"])

if uploaded_file:
    text = read_file(uploaded_file)
    chunks = chunk_text(text)
    index, embeddings = create_vector_db(chunks)

    st.success("Document Processed Successfully")

    
    # Multi-Agent Processing
    
    summary = summarize_agent(text)
    clause_data = classify_clauses(text)
    high, medium, low = detect_risks(text)
    risk_score = calculate_risk_score(high, medium, low)

   
    # Structured Output
    
    output_json = {
        "summary": summary,
        "clause_distribution": clause_data,
        "risk_score": risk_score,
        "risk_breakdown": {
            "high": high,
            "medium": medium,
            "low": low
        }
    }

    
    # Display Summary
    
    st.subheader(" Summary")
    st.write(summary)
    if st.button(" Listen to Summary"):
        speak(summary)

    
    # Display Risk Score
    
    st.subheader("Risk Score")
    st.metric("Risk Score (%)", risk_score)
    if st.button(" Listen to Risk Score"):
        speak(f"The risk score of this document is {risk_score} percent")

    
    # Clause Distribution
    
    st.subheader(" Clause Distribution")
    st.json(clause_data)

    
    # Structured JSON Output
    
    st.subheader("Structured JSON Output")
    st.json(output_json)

    
    # Dashboard Chart 1 - Clauses
    
    fig1 = plt.figure()
    plt.bar(clause_data.keys(), clause_data.values())
    plt.xticks(rotation=45)
    st.pyplot(fig1)


    # Dashboard Chart 2 - Risk Pie
   
    fig2 = plt.figure()
    plt.pie([high, medium, low], labels=["High","Medium","Low"], autopct="%1.1f%%")
    st.pyplot(fig2)

   
    # RAG QA Section
  
    st.subheader(" Ask Legal Question")
    question = st.text_input("Enter your question")

    if question:
        context = " ".join(retrieve(question, chunks, index))
        answer = qa_agent(question, context)
        st.write(answer)
        if st.button(" Listen to Answer"):
            speak(answer)
