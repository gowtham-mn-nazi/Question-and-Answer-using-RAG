# main.py
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os
import asyncio
import traceback

from rag_engine import rag
from rag_engine import llm
from rag_engine import db

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static folder for uploaded files & images
os.makedirs("uploaded/images", exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploaded"), name="uploads")


def delete_images(image_paths: list):
    for p in image_paths:
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception as e:
            print(f"[DELETE ERROR] {e}")


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    os.makedirs("uploaded", exist_ok=True)
    safe_filename = os.path.basename(file.filename)
    file_path = os.path.join("uploaded", safe_filename)

    try:
        with open(file_path, "wb") as f:
            f.write(await file.read())
    except Exception as e:
        return JSONResponse({"success": False, "error": f"Write failed: {str(e)}"}, status_code=500)

    try:
        chunks_count = rag.process_document(file_path)
        # Save metadata to Mongo via db.save_document is already called from process_document,
        # but we'll ensure a record is present (and store local path for convenience)
        db.save_document(safe_filename, {"local_path": file_path}, chunks_count=chunks_count)

        return {"success": True, "chunks": chunks_count, "file": file_path}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"success": False, "error": f"Processing failed: {str(e)}"}, status_code=500)


@app.post("/ask")
async def ask(payload: dict):
    question = payload.get("question", "")
    model = payload.get("model", "llama3:8b")
    if not isinstance(question, str) or not question.strip():
        return JSONResponse({"error": "Question cannot be empty"}, status_code=400)

    try:
        result = rag.answer_question(question, model=model)

        # Save chat message pair
        db.save_message("user", question, {"model": model})
        db.save_message("assistant", result.get("answer", ""), {"model": model})

        # Convert image local paths (if any) to public URLs
        images_to_delete = []
        for c in result["citations"]:
            new_imgs = []
            for img in c.get("images", []):
                local_path = img.get("path")
                if local_path:
                    images_to_delete.append(local_path)
                    public_path = local_path.replace("uploaded/", "/uploads/")
                    new_imgs.append({
                        "path": local_path,
                        "url": f"http://localhost:8000{public_path}",
                        "page": img.get("page")
                    })
            c["images"] = new_imgs

        # delete images async after response
        asyncio.create_task(asyncio.to_thread(delete_images, images_to_delete))

        return {"answer": result["answer"], "citations": result["citations"]}
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/ask/stream")
async def ask_stream(request: Request):
    data = await request.json()
    question = data.get("question", "")
    model = data.get("model", "llama3:8b")
    if not question.strip():
        return JSONResponse({"error": "Question cannot be empty"}, status_code=400)

    try:
        rag_result = rag.answer_question(question, model=model)
        context = "\n\n".join([c["preview"] for c in rag_result["citations"]])

        # Save history
        db.save_message("user", question, {"stream": True})
        # We'll save assistant after answer generation below.

        def stream_gen():
            resp = llm.generate_answer(context, question, model=model)
            # Save assistant message (non-atomic but fine for most cases)
            db.save_message("assistant", resp, {"stream": True})
            for token in resp.split():
                yield token + " "

        return StreamingResponse(stream_gen(), media_type="text/plain")
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/history")
def history(limit: int = 200):
    return {"messages": db.get_history(limit)}


@app.get("/documents")
def documents():
    return {"documents": db.get_documents()}