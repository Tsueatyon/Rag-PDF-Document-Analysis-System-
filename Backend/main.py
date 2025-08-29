import shutil
import os
import uuid
from typing import TypedDict, List, Dict
from pydantic import BaseModel

from fastapi import FastAPI, File, UploadFile, Request, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware

from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch


# --------------------------
# Pydantic Models
# --------------------------
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    documents: List[str]


class UploadResponse(BaseModel):
    message: str
    session_id: str


# --------------------------
# FastAPI Setup
# --------------------------
app = FastAPI(title="Academic Research Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:8501")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(SessionMiddleware, secret_key=os.getenv("SECRET_KEY", "supersecret"))

# --------------------------
# Model Setup
# --------------------------
print("Loading embeddings model...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("Loading language model...")
# Use a more capable model for better answers
model_name = "facebook/bart-large-cnn"  # Good for summarization and QA
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model = model.to(device)


def generate_answer(context: str, question: str) -> str:
    """Generate answer using BART model."""
    # Format input for BART
    input_text = f"Answer the question based on the context.\n\nContext: {context}\n\nQuestion: {question}\n\nAnswer:"

    # Tokenize
    inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=1024, truncation=True)
    inputs = inputs.to(device)

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_length=300,
            min_length=20,
            num_beams=4,
            temperature=0.7,
            do_sample=True,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return answer.strip()


# --------------------------
# RAG Functions
# --------------------------
def retrieve_documents(query: str, retriever, k: int = 5) -> List[Document]:
    """Retrieve relevant documents."""
    documents = retriever.invoke(query, search_kwargs={"k": k})

    # Filter and rank documents
    filtered_docs = []
    for doc in documents:
        content = doc.page_content.strip()
        # Skip low-quality chunks
        if (len(content) > 100 and
                not content.startswith('[') and  # Skip references
                not content.isdigit() and  # Skip page numbers
                not content.lower().startswith('figure') and
                not content.lower().startswith('table') and
                len(content.split()) > 15):  # Ensure substantial content
            filtered_docs.append(doc)

    # Return top filtered documents
    return filtered_docs[:3] if filtered_docs else documents[:3]


def process_query(query: str, retriever) -> Dict[str, any]:
    """Process a query through the RAG pipeline."""
    # Retrieve documents
    documents = retrieve_documents(query, retriever)

    # Create context
    context_parts = []
    for i, doc in enumerate(documents):
        content = doc.page_content.strip()
        # Limit context size
        if len(content) > 1000:
            content = content[:1000] + "..."
        context_parts.append(f"[Source {i + 1}] {content}")

    context = "\n\n".join(context_parts)

    # Generate answer
    try:
        answer = generate_answer(context, query)

        # Post-process answer
        if len(answer) < 10:
            answer = "I couldn't find enough information in the document to answer this question comprehensively."

        return {
            "query": query,
            "answer": answer,
            "documents": [doc.page_content for doc in documents],
            "context_used": context
        }
    except Exception as e:
        print(f"Error generating answer: {e}")
        return {
            "query": query,
            "answer": "I encountered an error while processing your question. Please try rephrasing it.",
            "documents": [doc.page_content for doc in documents],
            "context_used": context
        }


# --------------------------
# Session Management
# --------------------------
SESSIONS: Dict[str, Dict] = {}


def get_session_id(request: Request) -> str:
    if "session_id" not in request.session:
        request.session["session_id"] = str(uuid.uuid4())
    return request.session["session_id"]


# --------------------------
# Routes
# --------------------------
@app.get("/")
async def root():
    return {"message": "Academic Research Assistant API is running!", "device": device}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "sessions": len(SESSIONS), "device": device}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...), request: Request = None):
    session_id = get_session_id(request)

    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        os.makedirs("uploads", exist_ok=True)
        file_path = f"uploads/{session_id}_{file.filename}"

        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        print(f"Processing PDF: {file.filename} for session: {session_id}")

        # Load PDF with better strategy
        loader = UnstructuredPDFLoader(
            file_path,
            mode="elements",
            strategy="hi_res",
            extract_images_in_pdf=False,
        )
        docs = loader.load()

        if not docs:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF")

        # Enhanced preprocessing
        processed_docs = []
        for doc in docs:
            content = doc.page_content.strip()

            # Skip low-quality content
            if (len(content) < 50 or
                    content.isdigit() or
                    content.lower().startswith(('figure', 'table', 'eq.', 'equation')) or
                    content.count('\n') > content.count(' ') or  # Skip content with too many line breaks
                    len(content.split()) < 8):
                continue

            # Clean content
            content = ' '.join(content.split())  # Normalize whitespace
            doc.page_content = content
            processed_docs.append(doc)

        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=400,
            separators=["\n\n", "\n", ". ", "! ", "? ", " "],
            length_function=len,
        )
        all_splits = text_splitter.split_documents(processed_docs)

        # Further filter splits
        final_splits = []
        for split in all_splits:
            content = split.page_content.strip()
            if len(content) > 80 and len(content.split()) > 12:
                final_splits.append(split)

        print(f"Created {len(final_splits)} high-quality document chunks")

        if len(final_splits) == 0:
            raise HTTPException(status_code=400, detail="No meaningful content could be extracted from the PDF")

        # Create vector store
        vector_store = FAISS.from_documents(final_splits, embeddings)
        retriever = vector_store.as_retriever(
            search_type="mmr",  # Use MMR for better diversity
            search_kwargs={"k": 8, "fetch_k": 20}
        )

        SESSIONS[session_id] = {
            "vector_store": vector_store,
            "retriever": retriever,
            "filename": file.filename,
            "chunks": len(final_splits)
        }

        # Cleanup
        try:
            os.remove(file_path)
        except:
            pass

        return UploadResponse(
            message=f"PDF '{file.filename}' processed successfully. Created {len(final_splits)} searchable chunks.",
            session_id=session_id
        )

    except Exception as e:
        print(f"Error processing PDF: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_pdf(query_request: QueryRequest, request: Request = None):
    session_id = get_session_id(request)
    query = query_request.query.strip()

    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if session_id not in SESSIONS:
        raise HTTPException(status_code=400, detail="No PDF uploaded in this session")

    try:
        retriever = SESSIONS[session_id]["retriever"]
        print(f"Processing query: '{query}' for session: {session_id}")

        result = process_query(query, retriever)

        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            documents=result["documents"]
        )

    except Exception as e:
        print(f"Error processing query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    if session_id in SESSIONS:
        del SESSIONS[session_id]
        return {"message": f"Session {session_id} cleared successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)