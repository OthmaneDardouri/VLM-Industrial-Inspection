from __future__ import annotations
import json
import uuid
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from transformers import Blip2ForConditionalGeneration, Blip2Processor
import open_clip

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
INDEX_FILE = DATA_DIR / "index.json"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


class VLMService:
    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self.clip_model = self.clip_model.to(self.device).eval()
        self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")

        self.blip_processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
        self.blip_model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-opt-2.7b",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.blip_model = self.blip_model.to(self.device)
        self.index: List[Dict] = self._load_index()

    def _load_index(self) -> List[Dict]:
        if INDEX_FILE.exists():
            return json.loads(INDEX_FILE.read_text())
        return []

    def _save_index(self) -> None:
        INDEX_FILE.write_text(json.dumps(self.index, indent=2))

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> np.ndarray:
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)
        features = self.clip_model.encode_image(image_tensor)
        features = features / features.norm(dim=-1, keepdim=True)
        return features[0].detach().cpu().numpy()

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        text_tokens = self.clip_tokenizer([text]).to(self.device)
        features = self.clip_model.encode_text(text_tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features[0].detach().cpu().numpy()

    def add_image(self, image_bytes: bytes, filename: str) -> Dict:
        image_id = str(uuid.uuid4())
        suffix = Path(filename).suffix or ".png"
        stored_name = f"{image_id}{suffix}"
        image_path = IMAGES_DIR / stored_name
        image_path.write_bytes(image_bytes)
        embedding = self.encode_image(image_path)
        record = {
            "image_id": image_id,
            "filename": filename,
            "stored_name": stored_name,
            "embedding": embedding.tolist(),
        }
        self.index.append(record)
        self._save_index()
        return record

    def search(self, text: str, top_k: int = 3) -> List[Dict]:
        if not self.index:
            return []
        text_emb = self.encode_text(text).reshape(1, -1)
        image_embs = np.array([row["embedding"] for row in self.index])
        scores = cosine_similarity(text_emb, image_embs)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "image_id": self.index[i]["image_id"],
                "filename": self.index[i]["filename"],
                "score": float(scores[i]),
                "url": f"/images/{self.index[i]['stored_name']}",
            }
            for i in ranked
        ]

    @torch.inference_mode()
    def answer_question(self, image_id: str, question: str) -> Dict:
        item = next((x for x in self.index if x["image_id"] == image_id), None)
        if item is None:
            raise ValueError("Image not found")
        image_path = IMAGES_DIR / item["stored_name"]
        image = Image.open(image_path).convert("RGB")
        prompt = f"Question: {question} Answer:"
        inputs = self.blip_processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        generated_ids = self.blip_model.generate(**inputs, max_new_tokens=40)
        answer = self.blip_processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
        heatmap_url = self._generate_heatmap(image_path, question, item["stored_name"])
        return {"image_id": image_id, "question": question, "answer": answer, "heatmap_url": heatmap_url}

    def _generate_heatmap(self, image_path: Path, text: str, stored_name: str) -> str:
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        edges = cv2.GaussianBlur(edges, (21, 21), 0)
        edges = cv2.normalize(edges.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
        heat = cv2.applyColorMap(edges.astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.65, heat, 0.35, 0)
        out_name = f"heatmap_{Path(stored_name).stem}.jpg"
        out_path = ARTIFACTS_DIR / out_name
        cv2.imwrite(str(out_path), overlay)
        return f"/artifacts/{out_name}"
