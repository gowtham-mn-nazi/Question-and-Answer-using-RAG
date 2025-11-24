# db.py
import os
from pymongo import MongoClient, ASCENDING
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB", "rag_app")

if not MONGO_URI:
    print("⚠️  MONGO_URI not found in .env — using default mongodb://localhost:27017")
    MONGO_URI = "mongodb://localhost:27017"

_client = MongoClient(MONGO_URI)
_db = _client[MONGO_DB]

# Collections
_messages = _db["messages"]
_documents = _db["documents"]

# Ensure indexes for basic queries (idempotent)
try:
    _messages.create_index([("created_at", ASCENDING)])
    _documents.create_index([("filename", ASCENDING)], unique=True)
except Exception:
    pass


def save_message(role: str, text: str, meta: dict = None):
    """Save a chat message (role: 'user' | 'assistant' | 'system')."""
    if not role or not text:
        return None
    doc = {
        "role": role,
        "text": text,
        "meta": meta or {},
        "created_at": datetime.utcnow()
    }
    res = _messages.insert_one(doc)
    return str(res.inserted_id)


def get_history(limit: int = 200):
    """Return recent message history (most recent first)."""
    docs = list(_messages.find().sort("created_at", -1).limit(limit))
    # Convert ObjectId to str and created_at to isoformat if present
    for d in docs:
        d["_id"] = str(d["_id"])
        if "created_at" in d:
            d["created_at"] = d["created_at"].isoformat()
    return docs


def save_document(filename: str, metadata: dict, chunks_count: int = None):
    """Save or update document metadata."""
    if not filename:
        return None
    payload = {
        "filename": filename,
        "metadata": metadata or {},
        "chunks_count": chunks_count or 0,
        "updated_at": datetime.utcnow()
    }
    # Upsert so repeated uploads update the metadata
    res = _documents.update_one({"filename": filename}, {"$set": payload}, upsert=True)
    return res.upserted_id or res.modified_count


def get_documents():
    docs = list(_documents.find().sort("updated_at", -1))
    for d in docs:
        d["_id"] = str(d["_id"])
        if "updated_at" in d:
            d["updated_at"] = d["updated_at"].isoformat()
    return docs