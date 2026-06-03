from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .schemas import QARequest, QAResponse, QueryRequest, QueryResponse
from .vlm_service import ARTIFACTS_DIR, IMAGES_DIR, VLMService

app = FastAPI(title="Industrial Inspection VLM API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = VLMService()

app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")
app.mount("/artifacts", StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts")
app.mount("/app", StaticFiles(directory=str(Path(__file__).resolve().parent.parent / "frontend"), html=True), name="app")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
def upload_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported")
    record = service.add_image(file.file.read(), file.filename)
    return {
        "image_id": record["image_id"],
        "filename": record["filename"],
        "url": f"/images/{record['stored_name']}",
    }

@app.post("/retrieve", response_model=QueryResponse)
def retrieve(request: QueryRequest):
    return {"query": request.text, "results": service.search(request.text, request.top_k)}

@app.post("/qa", response_model=QAResponse)
def qa(request: QARequest):
    try:
        return service.answer_question(request.image_id, request.question)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
