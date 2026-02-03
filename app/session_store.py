
import json
import os
import aiofiles
from typing import Dict, Optional
from datetime import datetime

SESSION_STORE_PATH = "data/sessions.json"

class SessionStore:
    def __init__(self, file_path: str = SESSION_STORE_PATH):
        self.file_path = file_path

    async def _ensure_file(self):
        if not os.path.exists(self.file_path):
            os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
            async with aiofiles.open(self.file_path, 'w', encoding='utf-8') as f:
                await f.write(json.dumps({}, ensure_ascii=False))

    async def _read_data(self) -> Dict:
        try:
            await self._ensure_file()
            async with aiofiles.open(self.file_path, 'r', encoding='utf-8') as f:
                content = await f.read()
                return json.loads(content) if content else {}
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    async def _write_data(self, data: Dict):
        await self._ensure_file()
        async with aiofiles.open(self.file_path, 'w', encoding='utf-8') as f:
            await f.write(json.dumps(data, indent=4, ensure_ascii=False))

    async def get_session(self, session_id: str) -> Dict:
        data = await self._read_data()
        if session_id not in data:
            data[session_id] = {
                "curriculum": None,
                "year": None,
                "history": [],
                "transcript_data": None,
                "has_transcript": False,
                "created_at": datetime.now().isoformat()
            }
            await self._write_data(data)
        return data[session_id]

    async def update_session(self, session_id: str, updates: Dict):
        data = await self._read_data()
        if session_id in data:
            data[session_id].update(updates)
            await self._write_data(data)
    
    async def add_message(self, session_id: str, role: str, content: str):
        data = await self._read_data()
        if session_id in data:
            if "history" not in data[session_id]:
                data[session_id]["history"] = []
            
            data[session_id]["history"].append({
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat()
            })
            await self._write_data(data)
    
    async def get_history(self, session_id: str, limit: Optional[int] = None):
        session = await self.get_session(session_id)
        history = session.get("history", [])
        return history[-limit:] if limit else history
