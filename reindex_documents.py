
import sys
import os
import json
import uuid
import asyncio
import aiofiles
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

# Configuration matching server.py
COLLECTION_NAME = "knowledge_base"
QDRANT_PATH = "./qdrant_storage"
DOC_STORE_PATH = "data/documents.json"
UPLOAD_DIR = "uploads" # Assume relative to cwd

print(f"📦 Connecting to Qdrant at {QDRANT_PATH}...")
try:
    client = QdrantClient(path=QDRANT_PATH)
    
    # Re-create collection to clear old bad data
    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )
    print(f"✅ Re-created collection: {COLLECTION_NAME}")

    print("🧠 Loading Embedding Model...")
    embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", model_kwargs={"use_safetensors": True})

    def get_embedding(text: str):
        return embedding_model.encode(text).tolist()

    def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap
        return chunks

    def extract_text_from_pdf(file_path: str) -> str:
        content = ""
        try:
            reader = PdfReader(file_path)
            for page in reader.pages:
                content += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return content

    # Read Documents JSON
    if not os.path.exists(DOC_STORE_PATH):
        print("❌ valid data/documents.json not found.")
        sys.exit(0)

    with open(DOC_STORE_PATH, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    print(f"Found {len(docs)} documents to re-index.")

    total_points = 0
    for doc in docs:
        filename = os.path.basename(doc['url'])
        # Try finding file
        possible_paths = [
            os.path.join(UPLOAD_DIR, filename),
            os.path.join("data", filename),
            doc['url'] if os.path.exists(doc['url']) else None
        ]
        
        file_path = next((p for p in possible_paths if p and os.path.exists(p)), None)
        
        if not file_path:
            print(f"⚠️ File not found for: {doc['name']} ({filename})")
            continue
            
        print(f"📄 Processing: {doc['name']}...")
        
        # Extract content
        if file_path.lower().endswith(".pdf"):
            content = extract_text_from_pdf(file_path)
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                
        # Chunk and Embed - Larger chunks
        chunks = chunk_text(content, chunk_size=3500, overlap=500)
        points = []
        for i, chunk in enumerate(chunks):
            text_to_embed = f"{doc['name']} (Part {i+1})\n{chunk}"
            vector = get_embedding(text_to_embed)
            point_id = str(uuid.uuid4())
            
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "title": doc['name'],
                        "content": chunk,
                        "chunk_index": i,
                        "total_chunks": len(chunks),
                        "source": doc.get('source', 'Admin'),
                        "curriculum": doc.get('curriculum'),
                        "year": doc.get('year')
                    }
                )
            )
        
        if points:
            client.upsert(collection_name=COLLECTION_NAME, points=points)
            total_points += len(points)
            print(f"   ✅ Indexed {len(points)} chunks.")

    print(f"\n🎉 Finished! Total {total_points} chunks indexed.")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
