import streamlit as st
from rag_logic import RAGAnalyzer
import os
import tempfile

# Set page configuration
st.set_page_config(
    page_title="Financial Statement Analyzer",
    page_icon="📊",
    layout="wide"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        color: #1f2933;
    }

    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #ffffff;
        color: #1f2933;
        border: 1px solid #d1d5db;
        font-weight: 500;
    }

    .stButton>button:hover {
        background-color: #2563eb;
        color: white;
        border: 1px solid #2563eb;
    }

    .stChatMessage {
        background-color: #ffffff !important;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 10px;
    }

    .stSidebar {
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

# Initialize RAG Analyzer with caching
@st.cache_resource
def get_analyzer():
    return RAGAnalyzer()

analyzer = get_analyzer()

if "processed" not in st.session_state:
    st.session_state.processed = False
    st.session_state.messages = []

# Sidebar for controls
with st.sidebar:
    st.title("📊 Settings")
    st.write("Upload your financial document (PDF) to get started.")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file and not st.session_state.processed:
        if st.button("Process Document"):
            with st.status("Processing document...", expanded=True) as status:
                st.write("Extracting text...")
                # Save uploaded file to temp path
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                text = analyzer.extract_text(tmp_path)
                
                st.write("Chunking text...")
                chunks = analyzer.chunk_text(text)
                
                st.write("Building FAISS index...")
                analyzer.build_index(chunks)
                
                st.write("Verifying Ollama connection...")
                analyzer.load_model()
                
                os.unlink(tmp_path)  # Delete temp file
                st.session_state.processed = True
                status.update(label="Document processed successfully!", state="complete", expanded=False)
                st.success("You can now ask questions!")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main UI
st.title("🚀 Financial RAG Analyzer")
st.subheader("Analyze financial PDFs with Mistral (via Ollama).")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the document..."):
    if not st.session_state.processed:
        st.error("Please upload and process a document first in the sidebar.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                response = analyzer.ask_question(prompt)
                st.markdown(response)
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Mistral (Ollama), Sentence-Transformers, and FAISS.")
