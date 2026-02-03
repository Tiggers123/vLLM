
import json
import os
import aiofiles
from typing import List, Dict, Optional
from datetime import datetime

DOCUMENT_STORE_PATH = "data/documents.json"

class DocumentStore:
    def __init__(self, file_path: str = DOCUMENT_STORE_PATH):
        self.file_path = file_path

    async def _ensure_file(self):
        if not os.path.exists(self.file_path):
            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            async with aiofiles.open(self.file_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps([], ensure_ascii=False))

    async def _read_data(self) -> List[Dict]:
        try:
            await self._ensure_file()
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                return json.loads(content) if content else []
        except:
            return []

    async def _write_data(self, data: List[Dict]):
        await self._ensure_file()
        async with aiofiles.open(self.file_path, 'w', encoding='utf-8') as f:
            await f.write(json.dumps(data, indent=4, ensure_ascii=False))

    async def add_document(self, doc_id: str, name: str, url: str, source: str = "Admin", curriculum: Optional[str] = None, year: Optional[str] = None):
        data = await self._read_data()
        new_doc = {
            "id": doc_id,
            "name": name,
            "url": url,
            "source": source,
            "curriculum": curriculum,
            "year": year,
            "status": "Indexed",
            "createdAt": datetime.now().isoformat()
        }
        data.append(new_doc)
        await self._write_data(data)
        return new_doc

    async def get_documents(self) -> List[Dict]:
        return await self._read_data()

    async def get_document(self, doc_id: str) -> Optional[Dict]:
        data = await self._read_data()
        for doc in data:
            if doc["id"] == doc_id:
                return doc
        return None

    async def delete_document(self, doc_id: str) -> bool:
        data = await self._read_data()
        new_data = [doc for doc in data if doc["id"] != doc_id]
        if len(new_data) < len(data):
            await self._write_data(new_data)
            return True
        return False
