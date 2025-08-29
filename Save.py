import shutil
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from fastapi import FastAPI,File,UploadFile
from fastapi.middleware.cors import CORSMiddleware
import os


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:3000")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
generator = pipeline("text2text-generation", model="google/flan-t5-base", device=-1, max_length=512)
llm = HuggingFacePipeline(pipeline=generator)

# Define state schema for StateGraph
class RAGState(TypedDict):
    query: str
    documents: List[Document]
    answer: str

# Node 1: Retrieve documents
def retrieve(state: RAGState) -> RAGState:
    query = state["query"]
    documents = retriever.invoke(query)  # Updated to use invoke
    return {"query": query, "documents": documents, "answer": state.get("answer", "")}

# Node 2: Generate answer
def generate(state: RAGState) -> RAGState:
    query = state["query"]
    documents = state["documents"]
    context = "\n".join([doc.page_content for doc in documents])
    prompt_template = """
    Using the following context, answer the question concisely. Cite the relevant document section.
    Context: {context}
    Question: {question}
    Answer:
    """
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    input_text = prompt.format(context=context, question=query)
    answer = llm.invoke(input_text)
    return {"query": query, "documents": documents, "answer": answer}

# Build StateGraph
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("generate", generate)

# Define edges
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# Set entry point
workflow.set_entry_point("retrieve")

# Compile the graph
app = workflow.compile()

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store, retriever
    # Save uploaded file
    os.makedirs("uploads", exist_ok=True)
    file_path = f"uploads/{file.filename}"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Process PDF
    loader = UnstructuredPDFLoader(file_path, mode="elements", strategy="fast", extract_images_in_pdf=True,
                                   ocr_languages="eng")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_splits = text_splitter.split_documents(docs)
    vector_store = FAISS.from_documents(all_splits, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 5})
    return {"message": f"PDF {file.filename} processed successfully"}


@app.post("/query")
async def query_pdf(query: str):
    if vector_store is None or retriever is None:
        return {"error": "No PDF uploaded"}
    result = app.invoke({"query": query})
    return {
        "query": query,
        "answer": result["answer"],
        "documents": [doc.page_content for doc in result["documents"]]
    }