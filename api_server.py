import os
import time
import json
import uuid
import sys
import subprocess
import asyncio
import re
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pypdf import PdfReader
import aiofiles

# Stores
from app.session_store import SessionStore
from app.document_store import DocumentStore

from mcp.client.sse import sse_client
from mcp import ClientSession
from openai import AsyncOpenAI
import httpx
import traceback

# Configuration
VLLM_API_BASE = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct-AWQ"
MCP_SERVER_PATH = "mcp_server/server.py"

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
TRANSCRIPT_DIR = os.path.join(UPLOAD_DIR, "transcripts")
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)

# Global State
openai_client = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_BASE)
session_store = SessionStore()
doc_store = DocumentStore()
mcp_process = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage MCP Server Lifecycle via SSE"""
    global mcp_process
    
    # Start cleanup task
    cleanup_task = asyncio.create_task(cleanup_old_transcripts())
    
    print("🚀 Starting MCP Server (Port 8100)...")
    try:
        cmd = [sys.executable, MCP_SERVER_PATH]
        mcp_process = subprocess.Popen(
            cmd,
            cwd=os.getcwd(),
            stdout=sys.stdout,
            stderr=sys.stderr
        )
        async with httpx.AsyncClient() as client:
            for i in range(15):  # Try for 15 seconds
                try:
                    # Check if server is up by hitting the SSE endpoint (expecting 200 or 405)
                    # Note: SSE endpoint expects GET with Accept header, but a simple check is fine.
                    # Actually, connecting to the port is enough.
                    resp = await client.get("http://localhost:8100/sse", timeout=2.0)
                    if resp.status_code == 200:
                        print("✅ MCP Server Started (Port 8100)")
                        break
                except Exception:
                    await asyncio.sleep(1)
                    print(".", end="", flush=True)
            else:
                 print("\n⚠️ MCP Server took too long to respond. Continuing anyway...")

        print("To verify SWAGGER UI: http://localhost:5000/docs")
        yield
    finally:
        print("🛑 Shutting down...")
        if mcp_process:
            mcp_process.terminate()
            try:
                # Wait for process to actually exit to release file locks
                mcp_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print("⚠️ MCP Server didn't exit in time, forcing kill...")
                mcp_process.kill()
                mcp_process.wait()
        
        # Cancel cleanup task
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass

app = FastAPI(title="Local RAG Server (SSE)", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


async def cleanup_old_transcripts():
    """Background task to delete transcripts older than 24 hours."""
    print("🕒 Transcript Auto-Cleanup Task Started")
    while True:
        try:
            now = time.time()
            cutoff = now - (24 * 3600)  # 24 hours ago
            
            if os.path.exists(TRANSCRIPT_DIR):
                for session_id in os.listdir(TRANSCRIPT_DIR):
                    session_path = os.path.join(TRANSCRIPT_DIR, session_id)
                    if os.path.isdir(session_path):
                        # check files inside
                        for filename in os.listdir(session_path):
                            file_path = os.path.join(session_path, filename)
                            if os.path.isfile(file_path):
                                mtime = os.path.getmtime(file_path)
                                if mtime < cutoff:
                                    print(f"🗑️ Deleting expired transcript: {file_path}")
                                    try:
                                        os.remove(file_path)
                                    except Exception as e:
                                        print(f"Error deleting {file_path}: {e}")
                        
                        # Remove empty session dir
                        if not os.listdir(session_path):
                             try:
                                os.rmdir(session_path)
                             except: pass
                             
            # Wait for 1 hour before next check
            await asyncio.sleep(3600) 
        except asyncio.CancelledError:
            print("🛑 Transcript cleanup task cancelled.")
            break
        except Exception as e:
            print(f"⚠️ Error in transcript cleanup: {e}")
            await asyncio.sleep(3600)

class ChatRequest(BaseModel):
    session_id: str
    message: str
    history: List[Dict[str, str]] = []

def extract_text_from_pdf(file_path: str) -> str:
    content = ""
    try:
        reader = PdfReader(file_path)
        # Iterate over ALL pages to ensure nothing is missed
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                content += f"--- Page {i+1} ---\n{text}\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return content

@asynccontextmanager
async def get_mcp_session():
    try:
        async with sse_client("http://localhost:8100/sse") as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
    except Exception as e:
        print(f"MCP Connection Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=503, detail=f"MCP Error: {str(e)}")

@app.get("/api/documents")
async def get_documents(source: Optional[str] = None):
    docs = await doc_store.get_documents()
    if source: docs = [d for d in docs if d["source"] == source]
    return docs

@app.post("/api/documents")
async def upload_document(
    file: UploadFile = File(...), 
    source: str = Form("Admin"),
    curriculum: str = Form(""),
    year: str = Form("")
):
    try:
        async with get_mcp_session() as mcp_session:
            file_ext = os.path.splitext(file.filename)[1].lower()
            store_id = str(uuid.uuid4())
            safe_filename = f"{store_id}{file_ext}"
            file_path = os.path.join(UPLOAD_DIR, safe_filename)
            content = await file.read()
            async with aiofiles.open(file_path, "wb") as f: await f.write(content)
            
            text_content = extract_text_from_pdf(file_path) if file_ext == ".pdf" else content.decode("utf-8", errors="ignore")
            
            await mcp_session.call_tool("add_document", arguments={"title": file.filename, "content": text_content})
            
            new_doc = await doc_store.add_document(doc_id=store_id, name=file.filename, url=f"/uploads/{safe_filename}", source=source, curriculum=curriculum, year=year)
            return new_doc
    except HTTPException: raise
    except Exception as e:
        raise HTTPException(500, str(e))

@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    await doc_store.delete_document(doc_id)
    return {"success": True}

@app.post("/api/transcripts")
async def upload_transcript(file: UploadFile = File(...), session_id: str = Form(...)):
    try:
        session_dir = os.path.join(TRANSCRIPT_DIR, session_id)
        os.makedirs(session_dir, exist_ok=True)
        file_path = os.path.join(session_dir, file.filename)
        content = await file.read()
        async with aiofiles.open(file_path, "wb") as buffer: await buffer.write(content)
        
        raw_text = extract_text_from_pdf(file_path)
        prompt = (
            f"Extract ALL course data from this multi-page transcript as JSON.\n"
            f"Format: {{ 'extracted_courses': [ {{ 'course_code': '001101', 'course_name': 'Fund English 1', 'credits': 3, 'grade': 'A', 'semester': '1', 'academic_year': '2565' }} ] }}\n"
            f"- Information may be split across pages.\n"
            f"- If semester/year is not explicitly clear for a row, infer from context or previous rows header.\n"
            f"- 'semester' should be '1', '2', or '3' (Summer).\n"
            f"- 'academic_year' should be Thai year (e.g., 2565).\n"
            f"- Extract EVERY course listed. Do not skip any.\n\n"
            f"{raw_text[:30000]}"  # Increased limit for 5+ pages
        )
        
        response = await openai_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        json_text = response.choices[0].message.content
        if "```json" in json_text: json_text = json_text.split("```json")[1].split("```")[0].strip()
        elif "```" in json_text: json_text = json_text.split("```")[1].strip()
        
        extracted_data = json.loads(json_text)
        await session_store.update_session(session_id, {"transcript_data": extracted_data, "has_transcript": True})
        return {"status": "processed", "course_count": len(extracted_data.get('extracted_courses', []))}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/api/transcripts")
async def get_all_transcripts():
    if not os.path.exists(TRANSCRIPT_DIR): return []
    try:
        all_files = []
        for session_id in os.listdir(TRANSCRIPT_DIR):
            session_path = os.path.join(TRANSCRIPT_DIR, session_id)
            if os.path.isdir(session_path):
                for filename in os.listdir(session_path):
                    file_path = os.path.join(session_path, filename)
                    if os.path.isfile(file_path):
                        all_files.append({"session_id": session_id, "filename": filename, "path": f"/uploads/transcripts/{session_id}/{filename}", "size": os.path.getsize(file_path), "source": "customer"})
        return all_files
    except: return []

@app.get("/api/transcripts/{session_id}")
async def get_transcripts_sid(session_id: str):
    session_dir = os.path.join(TRANSCRIPT_DIR, session_id)
    if not os.path.exists(session_dir): return []
    try:
        files = []
        for filename in os.listdir(session_dir):
            file_path = os.path.join(session_dir, filename)
            if os.path.isfile(file_path):
                files.append({"filename": filename, "path": f"/uploads/transcripts/{session_id}/{filename}", "size": os.path.getsize(file_path), "source": "customer"})
        return files
    except: return []

@app.delete("/api/transcripts/{session_id}/{filename}")
async def delete_transcript(session_id: str, filename: str):
    file_path = os.path.join(TRANSCRIPT_DIR, session_id, filename)
    if os.path.exists(file_path): os.remove(file_path)
    return {"status": "deleted"}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id
    session = await session_store.get_session(session_id)
    
    async with get_mcp_session() as mcp_session:
        msg_lower = request.message.lower()
        
        # 1. GRADE / SUMMARY CHECK
        grade_keywords = ["grade", "gpa", "score", "เกรด", "ผลการเรียน", "ดูคะแนน", "สรุปเกรด"]
        if any(kw in msg_lower for kw in grade_keywords) and "check" not in msg_lower and "audit" not in msg_lower:
             if session.get("has_transcript"):
                res = await mcp_session.call_tool("summarize_grades", arguments={
                    "transcript_json": json.dumps(session.get("transcript_data"))
                })
                # Clean up <think> tags just in case
                if hasattr(res, 'content') and res.content:
                     raw = res.content[0].text
                else:
                     raw = str(res)
                     
                clean_result = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
                
                # Direct return of the tool output (it will be formatted markdown)
                return {"response": clean_result}
             else:
                return {"response": "กรุณาอัพโหลดไฟล์ใบแสดงผลการเรียน (Transcript) ก่อนนะครับ เพื่อให้ผมสรุปเกรดให้ได้"}

        # 2. AUDIT / CREDIT CHECK
        audit_keywords = ["audit", "check", "calculate", "remaining", "missing", "credit", "ตรวจสอบ", "เช็ค", "คำนวณ", "ครบไหม", "เหลือ", "ขาด", "จบไหม"]
        if any(kw in msg_lower for kw in audit_keywords):
            if session.get("has_transcript"):
                res = await mcp_session.call_tool("audit_transcript", arguments={
                    "transcript_json": json.dumps(session.get("transcript_data")),
                    "curriculum": session.get("curriculum") or "CPE",
                    "year": session.get("year") or "2563",
                    "study_plan": session.get("study_plan") or "Normal"
                })
                # Attempt to strip think tags
                raw = res.content[0].text
                audit_result = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
                
                # Use the audit result as context for the LLM
                context = f"*** AUDIT RESULT / CREDIT CHECK STATUS ***\n{audit_result}"
                
                # Override system prompt for Audit scenario
                system_prompt = (
                    "You are a helpful academic advisor. The user has asked for a credit check or registration audit.\n"
                    "You have received a detailed 'AUDIT RESULT' containing Markdown Tables from the system tool.\n\n"
                    "**YOUR TASK**:\n"
                    "1. **MANDATORY**: You MUST present the audit details using the **EXACT MARKDOWN TABLE FORMAT** provided in the context. **DO NOT** convert tables into lists or plain text.\n"
                    "2. If the user asked for a general check, output the **Entire Table** exactly as it appears in the context.\n"
                    "3. If the user asked about a **specific category**, you may extract specific details, but if listing multiple items or scores, **USE A TABLE**.\n"
                    "4. Respond in **Thai Language** only.\n"
                    "5. Be encouraging and helpful. (e.g., 'From the table above, you can see that...')\n\n"
                    f"Context:\n{context}"
                )
                
                # Skip the normal RAG search and fall through to LLM call
                messages = [{"role": "system", "content": system_prompt}]
                messages.append({"role": "user", "content": request.message})
                
                llm_res = await openai_client.chat.completions.create(model=MODEL_NAME, messages=messages)
                raw_content = llm_res.choices[0].message.content
                clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
                return {"response": clean_content}

            else:
                return {"response": "กรุณาอัพโหลดไฟล์ใบแสดงผลการเรียน (Transcript) หรือไฟล์ 'ระบบงานทะเบียนศึกษา.pdf' ของคุณเข้ามาก่อนนะครับ เพื่อให้ผมสามารถตรวจสอบวิชาและหน่วยกิตให้ได้ครับ"}
        
        # --- Normal RAG Chat (Else block logic inverted for clarity in flow, but here we just continue if not audit) ---
                
        # Normal RAG Chat
        search_res = await mcp_session.call_tool("search_documents", arguments={"query": request.message})
        context = search_res.content[0].text
        
         # Enhanced System Prompt with Language Rules
        system_prompt = (
            "You are a helpful academic assistant for CPE (Computer Engineering) students.\n"
            "Your goal is to answer questions based ONLY on the provided Context.\n\n"
            "CRITICAL INSTRUCTION - LANGUAGE (คำสั่งสำคัญเรื่องภาษา):\n"
            "1. **Analyze the language of the User's Question**.\n"
            "2. **If the user asks in Thai**: YOU MUST RESPOND IN THAI ONLY (ตอบเป็นภาษาไทยเท่านั้น). \n"
            "   - **NEVER use Chinese characters (ห้ามใช้ภาษาจีนเด็ดขาด).**\n"
            "   - Translate any English or Chinese text from the context into Thai.\n"
            "3. **If the user asks in English**: Respond in English.\n"
            "4. Keep the response concise and helpful.\n"
            "5. **Format Study Plans as Tables** (จัดรูปแบบแผนการเรียนเป็นตาราง):\n"
            "   - If the user asks for a **Study Plan (แผนการเรียน)** or **Course List (รายวิชา)**, specific for a semester/year, YOU MUST DISPLAY IT AS A **MARKDOWN TABLE**.\n"
            "   - The table should have columns like: 'Course Code' (รหัสวิชา), 'Course Name' (ชื่อวิชา), 'Credits' (หน่วยกิต).\n"
            "   - **CLEAN COURSE NAMES**: If the name includes an extra code (e.g., 'ENGL 101 Fundamental English 1'), REMOVE the extra code. Show ONLY the name (e.g., 'Fundamental English 1').\n"
            "   - **SIMPLE CREDITS**: In the 'Credits' (หน่วยกิต) column, show **ONLY the main integer** (e.g., '3'). **DO NOT** show the full detail like '3(3-0-6)'.\n"
            "   - **MISSING COURSE CODES**: If a course has no specific code (e.g., 'Major Elective', 'Free Elective', 'Innovative Co-creator'), put a hyphen ('-') in the 'Course Code' column.\n\n"
            f"Context:\n{context}"
        )
        
        messages = [{"role": "system", "content": system_prompt}]
        messages.append({"role": "user", "content": request.message})
        
        llm_res = await openai_client.chat.completions.create(model=MODEL_NAME, messages=messages)
        raw_content = llm_res.choices[0].message.content
        
        # Remove <think> tags (The Fix!)
        clean_content = re.sub(r'<think>.*?</think>', '', raw_content, flags=re.DOTALL).strip()
        
        return {"response": clean_content}

if __name__ == "__main__":
    import uvicorn
    # Use import string ("api_server:app") with reload=True to enable auto-reloading
    uvicorn.run("api_server:app", host="0.0.0.0", port=5000, reload=True)
