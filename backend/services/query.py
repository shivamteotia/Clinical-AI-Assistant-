import requests
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

SYSTEM_INSTRUCTION = """You are a clinical assistant.
Answer ONLY from context. Always cite document ID."""


def call_groq(prompt: str, api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"

    data = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    resp = requests.post(url, headers=headers, json=data)

    return resp.json()["choices"][0]["message"]["content"]


def query_rag(
    question,
    top_k,
    embed_model,
    qdrant,
    collection_name,
    groq_api_key
):

    query_vector = embed_model.encode(question).tolist()

    results = qdrant.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=top_k
    )

    context = ""
    sources = []

    for hit in results:
        payload = hit.payload
        context += payload["text"] + "\n\n"
        sources.append({
            "doc_id": payload["doc_id"],
            "filename": payload["filename"],
            "score": round(hit.score, 3)
        })

    prompt = f"""
Context:
{context}

Question: {question}
"""

    answer = call_groq(prompt, groq_api_key)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "chunks_retrieved": len(results),
    }