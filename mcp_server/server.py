
from mcp.server.fastmcp import FastMCP
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid
from typing import List
import httpx
import json
import os
import asyncio
import sys
import aiofiles
from pypdf import PdfReader
from openai import AsyncOpenAI

# --- LLM Configuration (for flexible Audit) ---
VLLM_API_BASE = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "Qwen/Qwen2.5-32B-Instruct-AWQ"
llm_client = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_BASE)

# กำหนดชื่อ Server
mcp = FastMCP("CPE Intelligent Advisor MCP")

# --- Qdrant Configuration ---
COLLECTION_NAME = "knowledge_base"
print("📦 Connecting to Qdrant Local Storage...", file=sys.stderr)
client = QdrantClient(path="./qdrant_storage") 
print("🧠 Loading Embedding Model (Multilingual-MPNet)...", file=sys.stderr)
embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", model_kwargs={"use_safetensors": True})
print("✅ Embedding Model Loaded!", file=sys.stderr)

# --- CPE API Configuration ---
CPE_API_BASE = "https://api.cpe.eng.cmu.ac.th/api/v1/curriculum"
API_TOKEN = os.getenv("CPE_API_TOKEN")

# --- Grading Constants ---
PASS_GRADES = {"A", "B+", "B", "C+", "C", "D+", "D", "S", "P"}
FAIL_GRADES = {"F", "U", "W", "I"}

# --- Helper Functions (Qdrant) ---
def ensure_collection():
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )
        print(f"Created collection: {COLLECTION_NAME}")

def get_embedding(text: str) -> List[float]:
    return embedding_model.encode(text).tolist()

def extract_text_from_pdf(file_path: str) -> str:
    content = ""
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            content += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading PDF: {e}")
    return content

async def get_local_curriculum_text(curriculum: str, year: str) -> str:
    """Search for a matching curriculum document in data/documents.json and return its text."""
    print(f"DEBUG: Searching for curriculum: '{curriculum}', year: '{year}'")
    try:
        doc_store_path = "data/documents.json"
        if not os.path.exists(doc_store_path): 
            print("DEBUG: documents.json not found")
            return None
        
        async with aiofiles.open(doc_store_path, 'r', encoding='utf-8') as f:
            content = await f.read()
            docs = json.loads(content) if content else []
        
        print(f"DEBUG: Loaded {len(docs)} docs from store.")
            
        # Find document matching curriculum and year
        target_doc = None
        for doc in docs:
            # Loose matching with strip() to handle "CPE " vs "CPE"
            doc_curr = str(doc.get("curriculum", "")).strip().upper()
            target_curr = str(curriculum).strip().upper()
            doc_year = str(doc.get("year", "")).strip()
            target_year = str(year).strip()
            
            print(f"DEBUG: Checking doc '{doc.get('name')}' -> Cur: '{doc_curr}' vs '{target_curr}', Year: '{doc_year}' vs '{target_year}'")
            
            if doc_curr == target_curr and doc_year == target_year:
                target_doc = doc
                print(f"DEBUG: Match found! {doc.get('id')}")
                break
        
        if target_doc:
            # Resolve file path
            # doc['url'] is like /uploads/filename.pdf
            filename = os.path.basename(target_doc["url"])
            possible_paths = [
                os.path.join("uploads", filename),
                os.path.join("data", filename),
                os.path.join("data", target_doc.get("name", ""))
            ]
            
            print(f"DEBUG: Looking for file in: {possible_paths}")
            
            for p in possible_paths:
                if os.path.exists(p):
                    print(f"📄 Found curriculum file at: {p}")
                    if p.lower().endswith(".pdf"):
                        return extract_text_from_pdf(p)
                    else:
                        async with aiofiles.open(p, "r", encoding="utf-8", errors="ignore") as f:
                            return await f.read()
            print("DEBUG: File path check failed. No file exists.")
        else:
             print("DEBUG: No matching document found in JSON.")

    except Exception as e:
        print(f"Error reading local curriculum: {e}")
    return None

# --- Tools (Knowledge Base) ---
@mcp.tool()
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        # Move start forward by chunk_size - overlap
        start += chunk_size - overlap
    return chunks

@mcp.tool()
def add_document(title: str, content: str) -> str:
    ensure_collection()
    
    # improved chunking strategy - Larger chunks to keep context together
    chunks = chunk_text(content, chunk_size=3500, overlap=500)
    points = []
    
    print(f"DEBUG: Splitting '{title}' into {len(chunks)} chunks.")
    
    for i, chunk in enumerate(chunks):
        text_to_embed = f"{title} (Part {i+1})\n{chunk}"
        vector = get_embedding(text_to_embed)
        point_id = str(uuid.uuid4())
        
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "title": title,
                    "content": chunk,
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                }
            )
        )
        
    # Batch upsert is more efficient
    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        
    return f"Successfully added document: '{title}' ({len(chunks)} chunks)"

@mcp.tool()
async def search_documents(query: str) -> str:
    ensure_collection()
    # Offload embedding to thread to avoid blocking the event loop
    query_vector = await asyncio.to_thread(get_embedding, query)
    try:
        # 1. Vector Search (Semantic)
        vector_results = await asyncio.to_thread(
            lambda: client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_vector,
                limit=5  # Increased from 2 to 5
            ).points
        )
        
        # 2. Keyword Search (Exact/Token Match) - Good for Course Codes "001101"
        from qdrant_client.models import Filter, FieldCondition, MatchText
        
        keyword_results = []
        try:
            # Simple heuristic: if query looks like a code or specific term
            scroll_res = await asyncio.to_thread(
                lambda: client.scroll(
                    collection_name=COLLECTION_NAME,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="content", match=MatchText(text=query))]
                    ),
                    limit=3
                )[0] # scroll returns (points, offset)
            )
            keyword_results = scroll_res
        except Exception as e:
            print(f"Keyword search failed (non-critical): {e}")

        # 3. Merge Results (Deduplicate by ID)
        seen_ids = set()
        final_hits = []
        
        # Add vector results first (usually most relevant semantically)
        for hit in vector_results:
            if hit.id not in seen_ids:
                final_hits.append(hit)
                seen_ids.add(hit.id)
        
        # Add keyword results (if new)
        for hit in keyword_results:
            if hit.id not in seen_ids:
                # Add a synthetic high score for keyword matches if missing
                if not hasattr(hit, 'score') or hit.score is None:
                    hit.score = 0.99 
                final_hits.append(hit)
                seen_ids.add(hit.id)
                
    except AttributeError:
        return "Error: Database configuration issue (Method not found)."
    except Exception as e:
        return f"Error searching documents: {str(e)}"

    if not final_hits:
        return "No relevant documents found."
    
    results = []
    total_chars = 0
    MAX_TOTAL_CHARS = 12000 # Increased context window for LLM

    # Sort merged results by score (descending)
    final_hits.sort(key=lambda x: x.score if x.score is not None else 0, reverse=True)

    for hit in final_hits:
        if not hit.payload:
            continue

        title = hit.payload.get('title', 'Unknown Title')
        content = hit.payload.get('content', 'No content')
        score = hit.score if hit.score is not None else 0.0

        # Format the current hit
        current_hit_str = f"Title: {title}\n(Score: {score:.2f})\nContent: {content}"

        # Check limit
        if total_chars + len(current_hit_str) > MAX_TOTAL_CHARS:
            break

        results.append(current_hit_str)
        total_chars += len(current_hit_str)
        
    return "\n\n---\n\n".join(results)

# --- Tools (Audit Service) ---
@mcp.tool()
async def audit_transcript(transcript_json: str, curriculum: str, year: str, study_plan: str) -> str:
    print(f"🔧 MCP Audit Request: {curriculum} {year} ({study_plan})")
    
    # 1. Try to use Local Curriculum Document first (LLM Reasoning)
    local_curriculum_text = await get_local_curriculum_text(curriculum, year)
    if local_curriculum_text:
        print(f"📄 Found local curriculum document for {curriculum} {year}. Using LLM for Audit.")
        
        # Optimize Transcript Data to save tokens
        try:
            t_data = json.loads(transcript_json)
            # Flatten to simple list: "261102: Computer Programming (3) - B+"
            simplified_transcript = []
            
            # Handle possible keys from different extraction versions
            courses = t_data.get('extracted_courses', [])
            if not courses:
                courses = t_data.get('courses', [])
            
            if not courses:
                print("⚠️ Warning: No courses found in transcript object.")
                simplified_transcript.append("No courses found in transcript data.")
            else:
                for c in courses:
                    # Robust field access
                    c_id = c.get('course_code') or c.get('course_id') or 'N/A'
                    c_name = c.get('course_name') or c.get('course_name_en') or 'N/A'
                    c_credit = c.get('credits') or c.get('total_credit') or 0
                    c_grade = c.get('grade') or c.get('grade_en') or 'N/A'
                    
                    entry = f"{c_id}: {c_name} ({c_credit}) - Grade: {c_grade}"
                    simplified_transcript.append(entry)
            
            transcript_str = "\n".join(simplified_transcript)
            print(f"DEBUG: Simplified transcript length: {len(transcript_str)} chars")
            print(f"DEBUG: First 3 courses: {simplified_transcript[:3]}") # Debug print
            
        except Exception as e:
            print(f"Error parsing transcript for shrinking: {e}")
            transcript_str = transcript_json[:2000] # Fallback
            
        # Token Saving Strategy:
        # 1. Use simplified transcript.
        # 2. Limit Curriculum to 10,000 chars (approx 3000 tokens).
        # Total tokens should now be well under 8192.
        truncated_curriculum = local_curriculum_text[:10000]
        
        prompt = (
            f"You are an expert Academic Advisor. Perform a detailed credit audit matching this EXACT format.\n"
            f"Task: Compare the Student's Transcript against the Curriculum requirements.\n\n"
            f"--- Curriculum Document (Excerpt) ---\n{truncated_curriculum}\n\n"
            f"--- Student Transcript ---\n{transcript_str}\n\n"
            f"--- Instruction ---\n"
            f"1. Search the Curriculum text for 'Credit Requirements' or 'Structure' tables (Unit: Credit).\n"
            f"2. Identify requirements for: General Ed, Specific (Core/Major), and **Free Electives** (Important: Find the exact number!).\n"
            f"3. Compare with credits earned in the Transcript.\n"
            f"   - **IMPORTANT**: Matches must be exact or close variations. If a category has no matching courses in the transcript, 'Earned Credits' MUST BE 0.\n"
            f"   - **DO NOT HALLUCINATE**: Do NOT assume the student has passed everything. Only count courses present in the 'Student Transcript' list.\n"
            f"4. **CRITICAL**: Generate the output in the following Markdown format. **YOU MUST REPLACE 'XX' and '...' WITH REAL NUMBERS FOUND IN THE TEXT**:\n\n"
            f"### สรุปผลการตรวจสอบการลงทะเบียน\n\n"
            f"#### หมวดวิชาศึกษาทั่วไป (ใส่ตัวเลขรวมที่เจอในหลักสูตร หน่วยกิต)\n"
            f"| กลุ่มวิชา | หน่วยกิตขั้นต่ำที่ต้องลง | หน่วยกิตที่ลง | หน่วยกิตที่ได้ | หน่วยกิตที่ขาด |\n"
            f"|---|:---:|:---:|:---:|:---:|\n"
            f"| ด้านการพัฒนาทักษะการเป็นผู้เรียนรู้ | ... | ... | ... | ... |\n"
            f"| ด้านการพัฒนาทักษะการเป็นผู้ร่วมสร้างสรรค์นวัตกรรม | ... | ... | ... | ... |\n"
            f"| ด้านการพัฒนาทักษะการเป็นพลเมืองที่เข้มแข็ง | ... | ... | ... | ... |\n"
            f"| กลุ่มวิชาเลือก | ... | ... | ... | ... |\n\n"
            f"#### หมวดวิชาเฉพาะ (ใส่ตัวเลขรวมที่เจอในหลักสูตร หน่วยกิต)\n"
            f"| หมวดวิชา | หน่วยกิตขั้นต่ำที่ต้องลง | หน่วยกิตที่ลง | หน่วยกิตที่ได้ | หน่วยกิตที่ขาด |\n"
            f"|---|:---:|:---:|:---:|:---:|\n"
            f"| วิชาแกน | ... | ... | ... | ... |\n"
            f"| วิชาเอกบังคับ | ... | ... | ... | ... |\n"
            f"| วิชาเอกเลือก | ... | ... | ... | ... |\n\n"
            f"#### หมวดวิชาเลือกเสรี (ใส่ตัวเลขเกณฑ์ขั้นต่ำที่เจอ หน่วยกิต)\n"
            f"| รายการ | ค่า |\n"
            f"|---|---|\n"
            f"| หน่วยกิตขั้นต่ำที่ต้องลง | ... (Must match curriculum, e.g. 6) |\n"
            f"| หน่วยกิตที่ลง | ... |\n"
            f"| หน่วยกิตที่ได้ | ... |\n"
            f"| หน่วยกิตที่ขาด | ... |\n\n"
            f"#### สรุปหน่วยกิตสะสมรวม\n"
            f"| รายการ | ค่า |\n"
            f"|---|---|\n"
            f"| หน่วยกิตสะสมทั้งหมด | ... |\n"
            f"| หน่วยกิตคำนวณทั้งหมด | ... |\n"
            f"| หน่วยกิตที่ต้องเรียนขั้นต่ำ | ... |\n"
            f"| หน่วยกิตที่ขาด | ... |\n\n"
            f"**Rules**:\n"
            f"- **DO NOT leave any 'XX' or '...' in the output.** Calculate or extract every number.\n"
            f"- If 'Free Elective' requirement is not explicitly found, check for 'Elective' or assume standard 6 if unsure but prefer finding it.\n"
            f"- Use Thai Language ONLY.\n"
            f"- **Grading Criteria**:\n"
            f"  - **Passed Grades** (Include in 'Earned'): {', '.join(sorted(PASS_GRADES))}\n"
            f"  - **Failed Grades** (Do NOT include in 'Earned'): {', '.join(sorted(FAIL_GRADES))}\n"
        )
        try:
            response = await llm_client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error during LLM Audit: {str(e)}"

    # 2. No Local Document Found - Return Clear Error
    print(f"❌ No local curriculum document found for {curriculum} {year}.")
    return (
        f"❌ ไม่พบเอกสารหลักสูตรสำหรับ {curriculum} ปี {year} ในระบบ\n\n"
        f"กรุณาอัปโหลดไฟล์คู่มือหลักสูตร (PDF) ที่หน้า 'Knowledge Base' หรือ '/api/documents' โดยระบุ:\n"
        f"- Curriculum: {curriculum}\n"
        f"- Year: {year}\n\n"
        f"เมื่ออัปโหลดแล้ว ระบบจะสามารถตรวจสอบหน่วยกิตเทียบกับเอกสารให้คุณได้ทันทีครับ"
    )


@mcp.tool()
async def summarize_grades(transcript_json: str) -> str:
    """
    Summarizes grades from the transcript JSON:
    1. Group by Semester/Year
    2. Calculate GPA per semester
    3. Calculate Cumulative GPA (GPAX)
    4. Generate specific Markdown report
    """
    try:
        data = json.loads(transcript_json)
        courses = data.get('extracted_courses', [])
        if not courses:
            courses = data.get('courses', [])
            
        if not courses:
            return "ไม่พบข้อมูลรายวิชาในไฟล์ Transcript"

        # Helper mapping for Grades
        grade_points = {
            "A": 4.0, "B+": 3.5, "B": 3.0, "C+": 2.5, "C": 2.0, "D+": 1.5, "D": 1.0, "F": 0.0
        }
        
        # Group by Semester
        semesters = {}
        processed_courses = []
        
        # Filter valid courses and sort key
        for c in courses:
            year = c.get('academic_year', 'Unknown')
            sem = c.get('semester', 'Unknown')
            key = f"{year}-{sem}"
            
            if key not in semesters:
                semesters[key] = {"courses": [], "attempted": 0.0, "earned": 0.0, "points": 0.0}
            
            semesters[key]["courses"].append(c)
        
        # Sort keys (Year then Semester)
        sorted_keys = sorted(semesters.keys())
        
        output = []
        output.append("### สรุปเกรดจากไฟล์ระบบงานทะเบียนการศึกษา")
        
        total_attempted = 0.0
        total_earned = 0.0
        total_points = 0.0
        
        passed_count = 0
        failed_count = 0
        
        for key in sorted_keys:
            sem_data = semesters[key]
            year, sem = key.split('-')
            
            sem_attempted = 0.0
            sem_earned = 0.0
            sem_points = 0.0
            
            output.append(f"\n#### ภาคการศึกษา {sem} / {year}")
            output.append(f"| ลำดับ | รหัสวิชา | ชื่อวิชา | หน่วยกิต | ผลการเรียน |")
            output.append(f"|---:|:---|:---|:---:|:---:|")
            
            for idx, c in enumerate(sem_data["courses"], 1):
                code = c.get('course_code') or c.get('course_id') or '-'
                name = c.get('course_name') or c.get('course_name_en') or '-'
                credit = float(c.get('credits') or c.get('total_credit') or 0)
                grade = c.get('grade') or c.get('grade_en') or '-'
                
                # Calculation
                if grade in grade_points:
                    sem_points += credit * grade_points[grade]
                    sem_attempted += credit
                    if grade != 'F':
                        sem_earned += credit
                elif grade in ['S', 'P']:
                    sem_earned += credit
                
                # Stats
                if grade in PASS_GRADES: passed_count += 1
                elif grade in FAIL_GRADES: failed_count += 1
                
                output.append(f"| {idx} | {code} | {name} | {int(credit) if credit.is_integer() else credit} | {grade} |")
            
            # Semester GPA
            sem_gpa = sem_points / sem_attempted if sem_attempted > 0 else 0.0
            
            # Cumulative updates
            total_attempted += sem_attempted
            total_points += sem_points
            total_earned += sem_earned
            
            gpax = total_points / total_attempted if total_attempted > 0 else 0.0
            
            output.append(f"\n**สรุปเทอม (Semester {sem}/{year})**: Attempted {int(sem_attempted)} | Earned {int(sem_earned)} | GPA {sem_gpa:.2f} | GPAX {gpax:.2f}")
            output.append("---")

        # Global Stats
        output.insert(1, f"- **จำนวนวิชาทั้งหมดที่พบ**: {passed_count + failed_count}")
        output.insert(2, f"- **ผ่าน (นับหน่วยกิต)**: {passed_count}")
        output.insert(3, f"- **ไม่ผ่าน/ไม่นับหน่วยกิต (F/W/I/U)**: {failed_count}")
        output.insert(4, f"- **หน่วยกิตสะสม (ได้)**: {int(total_earned)}")
        output.insert(5, "")

        return "\n".join(output)

    except Exception as e:
        return f"เกิดข้อผิดพลาดในการคำนวณเกรด: {str(e)}"

if __name__ == "__main__":
    import uvicorn
    # Run the SSE app explicitly on port 8100
    uvicorn.run(mcp.sse_app, host="0.0.0.0", port=8100)
