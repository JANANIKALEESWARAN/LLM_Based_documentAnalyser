import torch
import pdfplumber
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import json
import os

class RAGAnalyzer:
    def __init__(self, model_name="mistral"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self._embedder = None
        self.index = None
        self.chunks = []
        self.ollama_url = "http://localhost:11434/api/generate"

    @property
    def embedder(self):
        if self._embedder is None:
            # Note: We still use sentence-transformers for local light-weight embeddings
            # This is faster than calling Ollama for every chunk during indexing.
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedder

    def extract_text(self, pdf_file):
        text = ""
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                content = page.extract_text()
                if content:
                    text += content + "\n"
        return text

    def chunk_text(self, text, chunk_size=500):
        self.chunks = []
        for i in range(0, len(text), chunk_size):
            self.chunks.append(text[i:i+chunk_size])
        return self.chunks

    def build_index(self, chunks):
        chunk_embeddings = self.embedder.encode(chunks)
        dimension = chunk_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(np.array(chunk_embeddings))
        return self.index

    def ask_question(self, question):
        if self.index is None or not self.chunks:
            return "Please upload and process a document first."

        # 1. Retrieve context
        question_embedding = self.embedder.encode([question])
        distances, indices = self.index.search(np.array(question_embedding), k=3)
        retrieved_text = "\n".join([self.chunks[i] for i in indices[0]])

        # 2. Construct Prompt
        prompt = f"""
You are a financial analyst.

Answer the question using ONLY the information from the document context.
Give a direct answer in 1-2 sentences.
Do NOT create numbered points.
Do NOT generate lists.

Document Context:
{retrieved_text}

Question:
{question}

Final Answer:
"""
        
        # 3. Call Ollama API
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(self.ollama_url, json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "Error: No response from Ollama.").strip()
        except requests.exceptions.RequestException as e:
            return f"Error communicating with Ollama: {str(e)}. Make sure Ollama is running."

    def load_model(self):
        """
        No-op for Ollama as the model is managed by the Ollama service.
        Checks if Ollama is reachable.
        """
        try:
            # Just test if the service is up
            requests.get("http://localhost:11434/", timeout=5)
            return True
        except:
            raise Exception("Ollama service not found at http://localhost:11434. Please start Ollama.")
