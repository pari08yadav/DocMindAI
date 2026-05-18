# DocMindAI

An AI-powered document intelligence chatbot built with FastAPI, LangGraph, and Ollama. Upload PDF or Excel files, and ask questions about their content. Also supports real-time order status lookups via a LangGraph agent.

---

## Features

- JWT-based authentication with role support (`user`, `admin`, `superadmin`)
- Upload, rename, and delete PDF / Excel documents
- RAG (Retrieval-Augmented Generation) pipeline using local sentence embeddings
- LangGraph agent that routes questions to either RAG or order status lookup
- Streaming chat responses via Server-Sent Events (SSE)
- Chat history persisted per user in SQLite
- Admin panel for user and document management

---

## Project Structure

```
DocMindAI/
├── agent.py          # LangGraph agent (router, RAG node, order status node)
├── auth.py           # JWT auth, password hashing, role guards
├── models.py         # SQLAlchemy models (User, ChatMessage) + DB setup
├── service.py        # FastAPI app, all routes, streaming chat
├── models/           # Local sentence-transformer embedding model
│   └── all-MiniLM-L6-v2/
├── admin.html
├── chat.html
├── index.html
├── login.html
├── signup.html
├── requirements.txt
├── .env              # Local environment variables (never commit)
└── .gitignore
```

---

## Prerequisites

- Python 3.10+
- An Ollama-compatible API endpoint (configured via `OLLAMA_URL` in `.env`)

---

## Setup

**1. Clone the repository**

```bash
git clone <repo-url>
cd DocMindAI
```

**2. Create and activate a virtual environment**

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Copy the example below into a `.env` file in the project root and update the values:

```env
# Auth
SECRET_KEY=your-secret-key-change-in-production
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60

# Ollama / LLM
OLLAMA_URL=https://your-ollama-endpoint/api/chat
CHAT_MODEL=llama3.1:8b

# Embedding model
EMBED_MODEL_NAME=./models/all-MiniLM-L6-v2
```

> **Never commit `.env` to version control.** It is already listed in `.gitignore`.

**5. Run the server**

```bash
uvicorn service:app --host 0.0.0.0 --port 8000 --reload
```

The app will be available at `http://localhost:8000`.

---

## API Overview

### Auth

| Method | Endpoint  | Description          |
|--------|-----------|----------------------|
| POST   | `/signup` | Register a new user  |
| POST   | `/login`  | Login, returns JWT   |

### Chat

| Method | Endpoint   | Description                        |
|--------|------------|------------------------------------|
| POST   | `/ask`     | Ask a question (streaming SSE)     |
| GET    | `/history` | Get chat history for current user  |

### Admin — Files

| Method | Endpoint                    | Description              |
|--------|-----------------------------|--------------------------|
| GET    | `/admin/files`              | List uploaded files      |
| POST   | `/admin/upload`             | Upload PDF / Excel files |
| DELETE | `/admin/files/{filename}`   | Delete a file            |
| PUT    | `/admin/files/{filename}`   | Rename a file            |

### Admin — Users *(superadmin only)*

| Method | Endpoint                        | Description         |
|--------|---------------------------------|---------------------|
| GET    | `/admin/users`                  | List all users      |
| PUT    | `/admin/users/{user_id}/role`   | Update a user role  |
| DELETE | `/admin/users/{user_id}`        | Delete a user       |

---

## Roles

| Role         | Permissions                                      |
|--------------|--------------------------------------------------|
| `user`       | Chat, view own history                           |
| `admin`      | All user permissions + file and user management  |
| `superadmin` | All admin permissions + role changes and deletes |

---

## How RAG Works

1. Admin uploads PDF or Excel files via `/admin/upload`.
2. Text is extracted and split into 500-character chunks with a 50-character overlap.
3. Chunks are embedded using the local `all-MiniLM-L6-v2` model and saved to `doc_index.npz`.
4. On each `/ask` request, the top-3 most similar chunks are retrieved and sent as context to the LLM.

---

## LangGraph Agent

Each question is routed by the agent:

- **Order status** — detected by keywords (`order`, `track`, `shipment`, etc.) or an order ID pattern (`ORD001`). Returns structured order info from a dummy order database.
- **RAG** — all other questions are answered using the indexed document context.

---

## License

MIT
