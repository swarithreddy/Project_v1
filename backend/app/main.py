"""FastAPI Gateway for the PhishMMF Multimodal Phishing Detection System."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.db.history import HistoryStore
from backend.services.predictor import PhishingPredictor
from shared.version import get_version_metadata

FRONTEND_INDEX = Path("frontend/index.html")

app = FastAPI(
    title="PhishMMF AI Phishing Detector",
    version=get_version_metadata()["model_version"],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_predictor() -> PhishingPredictor:
    return PhishingPredictor()


@lru_cache(maxsize=1)
def get_history_store() -> HistoryStore:
    return HistoryStore()


class AnalyzeRequest(BaseModel):
    subject: str = Field(default="", max_length=500)
    sender: str = Field(default="", max_length=320)
    body: str = Field(default="", max_length=50_000)
    url: str = Field(default="", max_length=2048)
    enable_network: bool = Field(
        default=True,
        description="Enable SSRF-protected live DNS/RDAP and HTML inspection.",
    )
    enable_visual: bool = Field(
        default=False,
        description="Enable SSRF-protected Playwright headless visual layout extraction (4th modality).",
    )


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "versions": get_version_metadata()}


@app.post("/api/v1/analyze")
def analyze_submission(req: AnalyzeRequest) -> dict[str, Any]:
    predictor = get_predictor()
    result = predictor.analyze(
        subject=req.subject,
        body=req.body,
        sender=req.sender,
        url=req.url,
        enable_network=req.enable_network,
        enable_visual=req.enable_visual,
    )
    summary = req.subject.strip() or req.url.strip() or req.body.strip()[:80] or "(empty input)"
    record_id = get_history_store().save(summary, result)
    result["analysis_id"] = record_id
    return result


@app.get("/api/v1/history")
def get_history(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    return {"items": get_history_store().list_recent(limit=limit)}
