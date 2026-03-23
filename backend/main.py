import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from backend.services.ingest import ingest_pdf
from backend.services.query import query_rag

# ── Load environment variables ─────────────────────────
load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "clinical_documents")

# ── Globals ───────────────────────────────────────────
embed_model = None
qdrant_client = None

from qdrant_client.models import VectorParams, Distance

@asynccontextmanager
async def lifespan(app: FastAPI):
    global embed_model, qdrant_client

    print("Loading embedding model...")
    embed_model = SentenceTransformer("BAAI/bge-base-en-v1.5")
    print("✅ Embedding model loaded")

    print("Connecting to Qdrant...")
    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    collections = [c.name for c in qdrant_client.get_collections().collections]

    if COLLECTION_NAME not in collections:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )
        print("✅ Collection created")

    yield

# ── App ───────────────────────────────────────────────
app = FastAPI(
    title="Clinical AI System",
    description="RAG + Qdrant + Groq",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ───────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3

class Source(BaseModel):
    doc_id: str
    filename: str
    score: float

class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[Source]
    chunks_retrieved: int

class IngestResponse(BaseModel):
    message: str
    doc_id: str
    chunks_created: int

# ── Routes ────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running"}

@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    file_bytes = await file.read()

    result = ingest_pdf(
        file_bytes=file_bytes,
        filename=file.filename,
        embed_model=embed_model,
        qdrant=qdrant_client,
        collection_name=COLLECTION_NAME,
    )
    return result

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    result = query_rag(
        question=req.question,
        top_k=req.top_k,
        embed_model=embed_model,
        qdrant=qdrant_client,
        collection_name=COLLECTION_NAME,
        groq_api_key=GROQ_API_KEY,
    )
    return result