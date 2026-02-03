
import sys
import os
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Setup
COLLECTION_NAME = "knowledge_base"
path = "./qdrant_storage"

print(f"Checking Qdrant at {path}...")
try:
    client = QdrantClient(path=path)
    
    if not client.collection_exists(COLLECTION_NAME):
        print(f"❌ Collection '{COLLECTION_NAME}' does not exist!")
        sys.exit(0)

    count = client.count(COLLECTION_NAME)
    print(f"✅ Collection '{COLLECTION_NAME}' has {count.count} points.")

    if count.count > 0:
        model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
        vector = model.encode("001101").tolist()
        
        print("Searching for '001101'...")
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=3
        ).points
        
        for hit in results:
            print(f"Score: {hit.score}")
            payload = hit.payload
            content = payload.get('content', '')[:200]
            print(f"Content: {content}...")
            print("-" * 20)
    else:
        print("⚠️ Database is empty. That explains why it can't find anything.")
        
except Exception as e:
    print(f"❌ Error: {e}")
