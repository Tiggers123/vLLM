
import sys
import asyncio
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "knowledge_base"
path = "./qdrant_storage"

print(f"Connecting to Qdrant at {path}...")
client = QdrantClient(path=path)
model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

query = "001101"
print(f"Querying for: {query}")

vector = model.encode(query).tolist()

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,
    limit=5
).points

print(f"Found {len(results)} results:")
for hit in results:
    payload = hit.payload
    content = payload.get('content', '')
    title = payload.get('title', '')
    print(f"\n--- Score: {hit.score:.4f} ---")
    print(f"Title: {title}")
    # Show context around valid match if possible
    if query in content:
        print(f"✅ EXACT MATCH FOUND IN CONTENT!")
        start = content.find(query)
        print(f"Snippet: ...{content[start:start+100]}...")
    else:
        print(f"Content Start: {content[:100]}...")
