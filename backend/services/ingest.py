import io
import uuid
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

BGE_DOC_PREFIX = "Represent this clinical document for retrieval: "


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    step  = chunk_size - overlap
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + chunk_size])
        if len(chunk.split()) >= 30:
            chunks.append(chunk)
    return chunks


def ingest_pdf(
    file_bytes: bytes,
    filename: str,
    embed_model: SentenceTransformer,
    qdrant: QdrantClient,
    collection_name: str,
) -> dict:
    """
    Full ingestion pipeline:
    PDF bytes → text → chunks → embeddings → Qdrant
    """

    # ── Step 1: Extract text ──────────────────────────────────────────
    reader = PdfReader(io.BytesIO(file_bytes))
    text   = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    if not text.strip():
        raise ValueError(
            "Could not extract text from PDF. "
            "File may be a scanned image."
        )

    # ── Step 2: Chunk ─────────────────────────────────────────────────
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("Document too short to process.")

    # ── Step 3: Generate unique doc ID ────────────────────────────────
    doc_id = str(uuid.uuid4())[:8].upper()

    # ── Step 4: Embed ─────────────────────────────────────────────────
    texts_to_embed = [BGE_DOC_PREFIX + c for c in chunks]
    embeddings     = embed_model.encode(
        texts_to_embed,
        normalize_embeddings=True,
        batch_size=8,
        show_progress_bar=False,
    )

    # ── Step 5: Get current vector count for ID offset ────────────────
    try:
        info     = qdrant.get_collection(collection_name)
        start_id = info.vectors_count or 0
    except:
        start_id = 0

    # ── Step 6: Build Qdrant points ───────────────────────────────────
    points = [
        PointStruct(
            id      = start_id + i,
            vector  = embeddings[i].tolist(),
            payload = {
                "doc_id"  : doc_id,
                "filename": filename,
                "text"    : chunks[i],
                "chunk_id": f"{doc_id}_chunk_{i+1}",
            }
        )
        for i in range(len(chunks))
    ]

    # ── Step 7: Upsert to Qdrant ──────────────────────────────────────
    qdrant.upsert(
        collection_name=collection_name,
        points=points,
    )

    return {
        "doc_id"        : doc_id,
        "filename"      : filename,
        "chunks_created": len(chunks),
        "message"       : "Document ingested successfully",
    }