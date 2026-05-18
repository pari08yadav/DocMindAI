import os
import requests
import numpy as np
import PyPDF2
import openpyxl
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import json
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, EmailStr
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from typing import List

from models import User, ChatMessage, get_db
from agent import build_graph, DUMMY_ORDERS
from auth import hash_password, verify_password, create_access_token, get_current_user, get_current_admin, get_current_superadmin

from dotenv import load_dotenv
load_dotenv()

# --- CONFIGURATION ---
OLLAMA_URL = os.getenv("OLLAMA_URL", "https://fastcric.com/genai/api/chat")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1:8b")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "./models/all-MiniLM-L6-v2")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = BASE_DIR
INDEX_FILE = os.path.join(BASE_DIR, "doc_index.npz")
ALLOWED_EXTENSIONS = {".pdf", ".xlsx", ".xls"}

app = FastAPI(title="DocMindAI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print(f"Loading embedding model: {EMBED_MODEL_NAME}...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

# --- In-memory index (loaded once at startup) ---
index_chunks: list = []
index_embeddings: np.ndarray = None


# --- Index persistence ---
def save_index(chunks: list, embeddings: np.ndarray):
    np.savez_compressed(INDEX_FILE, embeddings=embeddings, chunks=np.array(chunks, dtype=object))
    print(f"Index saved: {len(chunks)} chunks → {INDEX_FILE}")

def load_index():
    global index_chunks, index_embeddings
    if not os.path.exists(INDEX_FILE):
        print("No index file found. Index is empty.")
        index_chunks, index_embeddings = [], None
        return
    data = np.load(INDEX_FILE, allow_pickle=True)
    index_embeddings = data["embeddings"]
    index_chunks = data["chunks"].tolist()
    print(f"Index loaded: {len(index_chunks)} chunks from {INDEX_FILE}")

def rebuild_index():
    global index_chunks, index_embeddings
    chunks = []
    for fname in os.listdir(UPLOAD_DIR):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue
        fpath = os.path.join(UPLOAD_DIR, fname)
        try:
            text = extract_text_from_pdf(fpath) if ext == ".pdf" else extract_text_from_excel(fpath)
            chunks += [text[i:i+500] for i in range(0, len(text), 450)]
        except Exception as e:
            print(f"Error reading {fname}: {e}")

    if not chunks:
        index_chunks, index_embeddings = [], None
        if os.path.exists(INDEX_FILE):
            os.remove(INDEX_FILE)
        print("Index cleared — no documents found.")
        return

    print(f"Building index for {len(chunks)} chunks...")
    embeddings = embed_model.encode(chunks, show_progress_bar=True)
    index_chunks = chunks
    index_embeddings = embeddings
    save_index(chunks, embeddings)


# --- Text extraction ---
def extract_text_from_pdf(path: str) -> str:
    text = ""
    with open(path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    return text

def extract_text_from_excel(path: str) -> str:
    text = ""
    wb = openpyxl.load_workbook(path, data_only=True)
    for sheet in wb.worksheets:
        for row in sheet.iter_rows(values_only=True):
            row_text = " | ".join(str(c) for c in row if c is not None)
            if row_text:
                text += row_text + "\n"
    return text


# --- Pydantic Schemas ---
class SignupRequest(BaseModel):
    name: str
    email: EmailStr
    password: str

class QuestionRequest(BaseModel):
    question: str

class RenameRequest(BaseModel):
    new_name: str


# --- HTML Page Routes ---
def read_html(filename: str) -> str:
    with open(os.path.join(BASE_DIR, filename)) as f:
        return f.read()

@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(read_html("index.html"))

@app.get("/login", response_class=HTMLResponse)
async def login_page():
    return HTMLResponse(read_html("login.html"))

@app.get("/signup", response_class=HTMLResponse)
async def signup_page():
    return HTMLResponse(read_html("signup.html"))

@app.get("/chat", response_class=HTMLResponse)
async def chat_page():
    return HTMLResponse(read_html("chat.html"))

@app.get("/admin", response_class=HTMLResponse)
async def admin_page():
    return HTMLResponse(read_html("admin.html"))


# --- Auth Routes ---
@app.post("/signup", status_code=201)
async def signup(data: SignupRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == data.email).first():
        raise HTTPException(status_code=400, detail="Email already registered.")
    user = User(name=data.name, email=data.email, hashed_password=hash_password(data.password))
    db.add(user)
    db.commit()
    return {"message": "Account created successfully."}

@app.post("/login")
async def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == form.username).first()
    if not user or not verify_password(form.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token({"sub": user.email})
    return {"access_token": token, "token_type": "bearer", "name": user.name, "role": user.role}


@app.get("/admin/me")
async def get_me(current_user: User = Depends(get_current_admin)):
    return {"id": current_user.id, "name": current_user.name, "email": current_user.email, "role": current_user.role}


@app.get("/admin/files")
async def list_files(current_user: User = Depends(get_current_admin)):
    files = []
    for fname in os.listdir(UPLOAD_DIR):
        ext = os.path.splitext(fname)[1].lower()
        if ext in ALLOWED_EXTENSIONS:
            fpath = os.path.join(UPLOAD_DIR, fname)
            files.append({"name": fname, "size": os.path.getsize(fpath)})
    return files

@app.post("/admin/upload")
async def upload_files(files: List[UploadFile] = File(...), current_user: User = Depends(get_current_admin)):
    saved = []
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"{file.filename}: only PDF and Excel files allowed.")
        dest = os.path.join(UPLOAD_DIR, file.filename)
        with open(dest, "wb") as f:
            f.write(await file.read())
        saved.append(file.filename)
    rebuild_index()
    return {"uploaded": saved}

@app.delete("/admin/files/{filename}")
async def delete_file(filename: str, current_user: User = Depends(get_current_admin)):
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid file type.")
    fpath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail="File not found.")
    os.remove(fpath)
    rebuild_index()
    return {"deleted": filename}

@app.put("/admin/files/{filename}")
async def rename_file(filename: str, body: RenameRequest, current_user: User = Depends(get_current_admin)):
    old_ext = os.path.splitext(filename)[1].lower()
    new_ext = os.path.splitext(body.new_name)[1].lower()
    if old_ext not in ALLOWED_EXTENSIONS or new_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Invalid file type.")
    old_path = os.path.join(UPLOAD_DIR, filename)
    new_path = os.path.join(UPLOAD_DIR, body.new_name)
    if not os.path.exists(old_path):
        raise HTTPException(status_code=404, detail="File not found.")
    if os.path.exists(new_path):
        raise HTTPException(status_code=400, detail="A file with that name already exists.")
    os.rename(old_path, new_path)
    rebuild_index()
    return {"renamed": body.new_name}


# --- User Management Routes ---
@app.get("/admin/users")
async def list_users(current_user: User = Depends(get_current_admin), db: Session = Depends(get_db)):
    users = db.query(User).all()
    return [{"id": u.id, "name": u.name, "email": u.email, "role": u.role} for u in users]

class UpdateRoleRequest(BaseModel):
    role: str  # "user" or "admin"

@app.put("/admin/users/{user_id}/role")
async def update_user_role(user_id: int, body: UpdateRoleRequest, current_user: User = Depends(get_current_superadmin), db: Session = Depends(get_db)):
    if body.role not in ("user", "admin"):
        raise HTTPException(status_code=400, detail="Role must be 'user' or 'admin'.")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    if user.role == "superadmin":
        raise HTTPException(status_code=400, detail="Cannot change superadmin role.")
    if user.id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot change your own role.")
    user.role = body.role
    db.commit()
    return {"id": user.id, "name": user.name, "role": user.role}

@app.delete("/admin/users/{user_id}")
async def delete_user(user_id: int, current_user: User = Depends(get_current_superadmin), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    if user.role == "superadmin":
        raise HTTPException(status_code=400, detail="Cannot delete superadmin.")
    if user.id == current_user.id:
        raise HTTPException(status_code=400, detail="You cannot delete your own account.")
    db.query(ChatMessage).filter(ChatMessage.user_id == user_id).delete()
    db.delete(user)
    db.commit()
    return {"deleted": user_id}


# --- Chat Routes ---
@app.get("/history")
async def get_history(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    messages = db.query(ChatMessage).filter(ChatMessage.user_id == current_user.id).order_by(ChatMessage.timestamp).all()
    return [{"role": m.role, "content": m.content} for m in messages]

@app.post("/ask")
async def ask_question(request: QuestionRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_query = request.question

    # Build and run LangGraph agent
    graph = build_graph(embed_model, index_chunks, index_embeddings, OLLAMA_URL, CHAT_MODEL)
    state = graph.invoke({"question": user_query, "route": "rag", "order_id": None, "context": "", "answer": ""})

    route = state["route"]
    context = state["context"]
    answer_from_agent = state.get("answer", "")

    def stream_response():
        full_answer = []
        try:
            # Order status: agent already has the answer, stream it word by word
            if route == "order_status":
                for word in answer_from_agent.split(" "):
                    token = word + " "
                    full_answer.append(token)
                    yield f"data: {json.dumps({'token': token})}\n\n"

            # RAG: send context to Ollama and stream response
            else:
                if not context:
                    msg = "No documents indexed yet. Ask admin to upload files."
                    yield f"data: {json.dumps({'token': msg})}\n\n"
                    full_answer.append(msg)
                else:
                    prompt = f"Context:\n{context}\n\nQuestion: {user_query}\nAnswer based ONLY on the context:"
                    payload = {
                        "model": CHAT_MODEL,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": True
                    }
                    with requests.post(OLLAMA_URL, json=payload, stream=True) as r:
                        r.raise_for_status()
                        for line in r.iter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                full_answer.append(token)
                                yield f"data: {json.dumps({'token': token})}\n\n"
                            if chunk.get("done"):
                                break

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            return

        # Save to DB
        answer = "".join(full_answer)
        db.add(ChatMessage(user_id=current_user.id, role="user", content=user_query))
        db.add(ChatMessage(user_id=current_user.id, role="bot", content=answer))
        db.commit()
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(stream_response(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# --- Load index on startup ---
load_index()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
