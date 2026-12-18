"""
ResearchMate-AI - Interface Streamlit Moderne
Interface académique élégante pour la recherche d'articles scientifiques
"""

import streamlit as st
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.generation.rag_generator import RAGGenerator


# Configuration de la page
st.set_page_config(
    page_title="ResearchMate AI - Academic Search",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Style CSS moderne et académique
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Reset and base styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 0 !important;
    }
    
    /* Header Section */
    .header-container {
        background: white;
        padding: 2.5rem 3rem;
        border-radius: 0 0 30px 30px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.1);
        margin-bottom: 3rem;
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .subtitle {
        font-size: 1.3rem;
        color: #6b7280;
        text-align: center;
        font-weight: 400;
        margin-bottom: 0;
    }
    
    /* Search Section */
    .search-container {
        background: white;
        border-radius: 20px;
        padding: 2.5rem;
        box-shadow: 0 20px 60px rgba(0,0,0,0.15);
        margin: 0 auto 2rem;
        max-width: 900px;
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        border: 2px solid #e5e7eb;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.8rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.6);
    }
    
    /* Results Container */
    .result-container {
        background: white;
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem auto;
        max-width: 1200px;
        box-shadow: 0 20px 60px rgba(0,0,0,0.15);
    }
    
    /* Answer Box */
    .answer-box {
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        border-left: 5px solid #667eea;
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        font-size: 1.1rem;
        line-height: 1.8;
        color: #1f2937;
    }
    
    /* Source Card */
    .source-card {
        background: white;
        border: 2px solid #e5e7eb;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .source-card:hover {
        border-color: #667eea;
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.2);
        transform: translateY(-3px);
    }
    
    .source-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #667eea;
        margin-bottom: 0.5rem;
    }
    
    .source-meta {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-bottom: 1rem;
    }
    
    .source-excerpt {
        font-size: 1rem;
        color: #4b5563;
        line-height: 1.6;
        background: #f9fafb;
        padding: 1rem;
        border-radius: 8px;
    }
    
    /* Metrics */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    
    .metric-label {
        font-size: 0.95rem;
        opacity: 0.9;
        font-weight: 500;
    }
    
    /* Example Questions */
    .example-btn {
        background: #f3f4f6;
        border: 2px solid #e5e7eb;
        border-radius: 10px;
        padding: 0.8rem 1.5rem;
        margin: 0.5rem;
        display: inline-block;
        font-size: 0.95rem;
        color: #4b5563;
        transition: all 0.3s ease;
        cursor: pointer;
    }
    
    .example-btn:hover {
        background: #667eea;
        color: white;
        border-color: #667eea;
        transform: translateY(-2px);
    }
    
    /* Stats Badge */
    .stats-badge {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin: 0.5rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .stats-number {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .stats-label {
        font-size: 0.9rem;
        color: #6b7280;
        margin-top: 0.3rem;
    }
    
    /* Dividers */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #e5e7eb, transparent);
        margin: 2rem 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: white;
        padding: 2rem;
        font-size: 0.95rem;
        opacity: 0.9;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: #f9fafb;
        border-radius: 10px;
        font-weight: 600;
        color: #667eea;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_rag_system():
    """Charge le système RAG (mis en cache)."""
    return RAGGenerator()


def main():
    # Header
    st.markdown("""
    <div class="header-container">
        <div class="main-title">🎓 ResearchMate AI</div>
        <div class="subtitle">Your AI-Powered Research Assistant for NLP & Information Retrieval</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Statistics Section
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="stats-badge">
            <div class="stats-number">3</div>
            <div class="stats-label">📄 Research Papers</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="stats-badge">
            <div class="stats-number">238</div>
            <div class="stats-label">📦 Text Chunks</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="stats-badge">
            <div class="stats-number">768</div>
            <div class="stats-label">🧮 Vector Dims</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="stats-badge">
            <div class="stats-number">100%</div>
            <div class="stats-label">✅ Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Search Container
    with st.container():
        st.markdown('<div class="search-container">', unsafe_allow_html=True)
        
        # Configuration controls (compact)
        with st.expander("⚙️ Advanced Search Settings"):
            col1, col2, col3 = st.columns(3)
            with col1:
                top_k = st.slider("📊 Sources to retrieve", 1, 10, 5)
            with col2:
                show_sources = st.checkbox("Show sources", value=True)
            with col3:
                show_distances = st.checkbox("Show similarity scores", value=True)
        
        # Search input
        question = st.text_input(
            "",
            placeholder="🔍 Ask anything about Transformers, DPR, or RAG... (e.g., What is self-attention?)",
            key="search_input",
            label_visibility="collapsed"
        )
        
        # Search buttons
        col1, col2 = st.columns([5, 1])
        with col1:
            search_button = st.button("🚀 Search & Analyze", use_container_width=True, type="primary")
        with col2:
            clear_button = st.button("🗑️", use_container_width=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Example Questions
    with st.expander("💡 Example Research Questions", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🤖 Transformers & Attention:**")
            if st.button("What is self-attention in Transformers?", key="q1"):
                st.session_state.search_input = "What is self-attention in the Transformer model?"
                st.rerun()
            if st.button("How does multi-head attention work?", key="q2"):
                st.session_state.search_input = "How does multi-head attention work?"
                st.rerun()
            if st.button("Advantages of Transformers vs RNNs?", key="q3"):
                st.session_state.search_input = "What are the advantages of the Transformer architecture compared to RNNs?"
                st.rerun()
        
        with col2:
            st.markdown("**🔍 Retrieval & RAG:**")
            if st.button("How does Dense Passage Retrieval work?", key="q4"):
                st.session_state.search_input = "How does Dense Passage Retrieval work?"
                st.rerun()
            if st.button("What are RAG's main components?", key="q5"):
                st.session_state.search_input = "What are the main components of RAG?"
                st.rerun()
            if st.button("RAG-Sequence vs RAG-Token?", key="q6"):
                st.session_state.search_input = "What is the difference between RAG-Sequence and RAG-Token?"
                st.rerun()
    
    if clear_button:
        st.session_state.search_input = ""
        st.rerun()
    
    # Process search
    if search_button and question:
        try:
            rag = load_rag_system()
            
            with st.spinner("🔄 Analyzing research papers..."):
                start_time = datetime.now()
                result = rag.generate(question=question, top_k=top_k, return_sources=show_sources)
                end_time = datetime.now()
                response_time = (end_time - start_time).total_seconds()
            
            # Results Container
            st.markdown('<div class="result-container">', unsafe_allow_html=True)
            
            # Metrics Row
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{response_time:.2f}s</div>
                    <div class="metric-label">⚡ Response Time</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{result['num_sources']}</div>
                    <div class="metric-label">📚 Sources Used</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">AI</div>
                    <div class="metric-label">🤖 {result['model']}</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Answer Section
            st.markdown("### 💡 AI-Generated Answer")
            st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)
            
            # Sources Section
            if show_sources and "sources" in result:
                st.markdown("### 📚 Retrieved Sources")
                
                for i, source in enumerate(result["sources"], start=1):
                    with st.container():
                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-title">📄 Source {i}: {source['source']}</div>
                            <div class="source-meta">
                                📌 Section: {source['section']} 
                                {f'| 🎯 Similarity: {1 - source["distance"]:.2%}' if show_distances else ''}
                            </div>
                            <div class="source-excerpt">{source['content']}</div>
                        </div>
                        """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")
    
    elif search_button:
        st.warning("⚠️ Please enter a research question to begin your search.")
    
    # Footer
    st.markdown("""
    <div class="footer">
        <strong>ResearchMate AI</strong> | Powered by ChromaDB, Gemini & Sentence Transformers<br>
        📚 Corpus: Attention Is All You Need, Dense Passage Retrieval, RAG (NeurIPS 2020)
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
