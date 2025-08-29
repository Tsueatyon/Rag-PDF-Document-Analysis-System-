import streamlit as st
import requests
import os
import logging
from typing import Dict, Any

# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Streamlit page configuration
st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "uploading" not in st.session_state:
    st.session_state.uploading = False
if "querying" not in st.session_state:
    st.session_state.querying = False
if "http_session" not in st.session_state:
    st.session_state.http_session = requests.Session()
if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name = None
if "answer" not in st.session_state:
    st.session_state.answer = None
if "documents" not in st.session_state:
    st.session_state.documents = []
if "query_history" not in st.session_state:
    st.session_state.query_history = []

# Base URL for FastAPI backend
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


def make_request(endpoint: str, data: Dict[str, Any] = None, files: Dict[str, Any] = None) -> Dict[str, Any]:
    """Make HTTP request to FastAPI backend with proper error handling."""
    try:
        url = f"{BACKEND_URL}{endpoint}"
        logger.debug(f"Making request to: {url}")

        if files:
            # Longer timeout for file uploads
            response = st.session_state.http_session.post(url, files=files, timeout=180)
        else:
            response = st.session_state.http_session.post(url, json=data, timeout=60)

        response.raise_for_status()
        return response.json()

    except requests.exceptions.Timeout:
        logger.error("Request timed out")
        return {"error": "Request timed out. Please try again."}
    except requests.exceptions.ConnectionError:
        logger.error("Connection error")
        return {"error": "Could not connect to the server. Please ensure the backend is running."}
    except requests.exceptions.HTTPError as e:
        logger.error(f"HTTP error: {e}")
        return {"error": f"Server error: {e.response.status_code}"}
    except requests.RequestException as e:
        logger.error(f"Request failed: {str(e)}")
        return {"error": f"Request failed: {str(e)}"}


def display_query_history():
    """Display query history in sidebar."""
    if st.session_state.query_history:
        st.sidebar.header("📝 Query History")
        for i, (query, answer) in enumerate(reversed(st.session_state.query_history[-5:])):
            with st.sidebar.expander(f"Q{len(st.session_state.query_history) - i}: {query[:50]}..."):
                st.write(f"**Q:** {query}")
                st.write(f"**A:** {answer[:200]}...")


# Main UI
st.title("📚 Academic Research Assistant")
st.markdown("""
Welcome to your AI-powered research assistant! Upload academic PDFs and ask questions to get intelligent answers 
based on the document content using advanced RAG (Retrieval-Augmented Generation) technology.
""")

# Sidebar for file info and history
with st.sidebar:
    st.header("📄 Document Status")
    if st.session_state.uploaded_file_name:
        st.success(f"✅ **Current Document:**\n{st.session_state.uploaded_file_name}")
        if st.button("🗑️ Clear Document"):
            st.session_state.uploaded_file_name = None
            st.session_state.answer = None
            st.session_state.documents = []
            st.session_state.query_history = []
            st.rerun()
    else:
        st.info("No document uploaded yet")

    display_query_history()

# Main content area with tabs
tab1, tab2 = st.tabs(["📤 Upload & Query", "📊 Results"])

with tab1:
    # Upload Section
    st.header("📤 Upload PDF Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        help="Upload an academic paper, research document, or any PDF you'd like to analyze"
    )

    if uploaded_file:
        file_size = len(uploaded_file.getvalue()) / (1024 * 1024)  # Convert to MB
        st.info(f"📁 **Selected:** {uploaded_file.name} ({file_size:.1f} MB)")

        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("🚀 Upload & Process", disabled=st.session_state.uploading):
                with st.spinner("📊 Processing PDF... This may take a moment for large documents."):
                    st.session_state.uploading = True
                    files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                    result = make_request("/upload", files=files)
                    st.session_state.uploading = False

                    if "error" in result:
                        st.error(f"❌ Upload failed: {result['error']}")
                    else:
                        st.success(f"✅ {result['message']}")
                        st.session_state.uploaded_file_name = uploaded_file.name
                        st.session_state.answer = None
                        st.session_state.documents = []
                        st.balloons()
                        st.rerun()

    # Query Section
    st.header("🤔 Ask Questions")

    if not st.session_state.uploaded_file_name:
        st.warning("⚠️ Please upload a PDF document first before asking questions.")
        st.stop()

    # Query input with suggestions
    st.markdown("**Sample questions you can ask:**")
    sample_questions = [
        "What is the main research question?",
        "What are the key findings?",
        "What methodology was used?",
        "What are the limitations of this study?",
        "Who are the main authors and their affiliations?"
    ]

    selected_sample = st.selectbox("Choose a sample question (optional):",
                                   [""] + sample_questions)

    query = st.text_area(
        "Enter your question:",
        value=selected_sample,
        placeholder="E.g., What is self-attention? How does the proposed method work?",
        height=100
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("🔍 Get Answer", disabled=st.session_state.querying or not query.strip()):
            if not query.strip():
                st.error("❌ Please enter a valid question")
            else:
                with st.spinner("🤖 Analyzing document and generating answer..."):
                    st.session_state.querying = True
                    logger.debug(f"Sending query: {query}")

                    # Send query as JSON data, not as a query parameter
                    result = make_request("/query", data={"query": query.strip()})
                    st.session_state.querying = False

                    if "error" in result:
                        st.error(f"❌ Query failed: {result['error']}")
                        st.session_state.answer = None
                        st.session_state.documents = []
                    else:
                        st.session_state.answer = result["answer"]
                        st.session_state.documents = result["documents"]
                        # Add to history
                        st.session_state.query_history.append((query.strip(), result["answer"]))
                        st.success("✅ Answer generated successfully!")
                        st.rerun()

with tab2:
    # Display Answer and Sources
    if st.session_state.get("answer"):
        st.header("🤖 AI Answer")

        # Clean up the answer if it's a list or has extra formatting
        answer = st.session_state.answer
        if isinstance(answer, list):
            answer = " ".join(answer)

        st.markdown(f"""
        <div style="background-color: #f0f2f6; padding: 20px; border-radius: 10px; border-left: 5px solid #2563eb;">
        <h4 style="color: #2563eb; margin-top: 0;">Answer:</h4>
        <p style="font-size: 16px; line-height: 1.6; margin-bottom: 0;">{answer}</p>
        </div>
        """, unsafe_allow_html=True)

        # Display Retrieved Sources
        if st.session_state.get("documents"):
            st.header("📖 Source Documents")
            st.markdown("*The following document excerpts were used to generate the answer:*")

            for i, doc in enumerate(st.session_state.documents):
                with st.expander(f"📄 Source {i + 1} (Click to expand)", expanded=i == 0):
                    st.markdown(f"```\n{doc}\n```")

            # Export functionality
            st.header("💾 Export Results")
            export_text = f"""
Query: {st.session_state.query_history[-1][0] if st.session_state.query_history else 'N/A'}

Answer: {answer}

Sources:
{chr(10).join([f"{i + 1}. {doc[:200]}..." for i, doc in enumerate(st.session_state.documents)])}
            """
            st.download_button(
                "📥 Download Results as Text",
                export_text,
                file_name="research_results.txt",
                mime="text/plain"
            )
    else:
        st.info("📋 No results to display yet. Please upload a document and ask a question in the Upload & Query tab.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; font-size: 14px;">
    🔬 Powered by LangChain, FAISS, and Hugging Face Transformers<br>
    Built for academic research and document analysis
    </div>
    """,
    unsafe_allow_html=True
)