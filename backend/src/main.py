"""FastAPI app exposing the LangGraph agent.

Endpoints
---------
GET  /                          health
GET  /api/patients              list patient ids loaded from TREC topics
GET  /api/patients/{pid}        raw patient text
GET  /api/match/{pid}           run the full pipeline, return PatientMatchResponse
POST /api/match                 run on an arbitrary free-text history
POST /api/eval/trec             run the pipeline on N patients and dump predictions.json
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional
import json

from src.schemas import PatientMatchResponse
from src.data_loader import load_trec_topics
from src.graph import app as langgraph_app

app = FastAPI(title="Clinical Trials Matchmaker API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load both years of TREC topics (key prefix to disambiguate)
DATA_DIR = Path(__file__).parent.parent / "data"
patients_data: dict = {}

for fname in ["topics2021.xml", "topics2022.xml"]:
    fpath = DATA_DIR / fname
    if not fpath.exists():
        continue
    year = "2021" if "2021" in fname else "2022"
    try:
        loaded = load_trec_topics(fpath)
        # Prefix IDs with the year to avoid collisions, but ALSO keep raw 2021 IDs for backwards compat
        for k, v in loaded.items():
            patients_data[f"{year}-{k}"] = v
            if year == "2021":
                patients_data[k] = v  # legacy key
        print(f"✅ Loaded TREC {year}: {len(loaded)} patients")
    except Exception as e:
        print(f"⚠️  Could not load {fname}: {e}")


# ----------------------------------------------------------------------- ENDPOINTS

@app.get("/")
def root():
    return {"status": "ok", "version": app.version, "patients_loaded": len(patients_data)}


@app.get("/api/patients")
def list_patients():
    return {"count": len(patients_data), "ids": sorted(patients_data.keys())}


@app.get("/api/patients/{pid}")
def get_patient(pid: str):
    if pid not in patients_data:
        raise HTTPException(404, f"Patient {pid} not found")
    return {"patient_id": pid, "text": patients_data[pid]}


def _run_pipeline(patient_id: str, patient_text: str) -> PatientMatchResponse:
    result = langgraph_app.invoke({
        "patient_id": patient_id,
        "patient_text": patient_text,
    })
    return PatientMatchResponse(
        patient_id=patient_id,
        patient_profile=result["profile"],
        search_queries=[c for c, _ in result.get("queries", [])],
        n_trials_retrieved=len(result.get("raw_trials", [])),
        n_trials_evaluated=len(result.get("prefiltered_trials", [])),
        trials=result.get("trial_evaluations", []),
        dossiers=result.get("dossiers", []),
    )


@app.get("/api/match/{patient_id}", response_model=PatientMatchResponse)
def match_by_id(patient_id: str):
    if patient_id not in patients_data:
        raise HTTPException(404, f"Patient {patient_id} not found")
    try:
        return _run_pipeline(patient_id, patients_data[patient_id])
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        raise HTTPException(500, f"Pipeline error: {e}")


class MatchRequest(BaseModel):
    patient_id: Optional[str] = "ad-hoc"
    patient_text: str


@app.post("/api/match", response_model=PatientMatchResponse)
def match_freeform(req: MatchRequest):
    if not req.patient_text or len(req.patient_text.strip()) < 20:
        raise HTTPException(400, "patient_text must be at least 20 characters")
    try:
        return _run_pipeline(req.patient_id or "ad-hoc", req.patient_text)
    except Exception as e:
        print(f"❌ Pipeline error: {e}")
        raise HTTPException(500, f"Pipeline error: {e}")


# -------- TREC autoevaluation ---------------------------------------------------------

class TrecEvalRequest(BaseModel):
    year: str = "2021"               # "2021" or "2022"
    patient_ids: Optional[List[str]] = None  # restrict; else all
    top_k: int = 10
    out_path: str = "predictions.json"


@app.post("/api/eval/trec")
def eval_trec(req: TrecEvalRequest):
    """Run the pipeline on a TREC topic set and dump a predictions JSON.

    Output format: one entry per patient with the top-K ranked trial NCT IDs.
    See `scripts/eval_trec.py` for the same logic + metric computation.
    """
    prefix = f"{req.year}-"
    ids = req.patient_ids or sorted([k for k in patients_data if k.startswith(prefix)])
    ids = [k for k in ids if k in patients_data]

    if not ids:
        raise HTTPException(404, f"No patients loaded for year {req.year}")

    out = []
    for pid in ids:
        try:
            response = _run_pipeline(pid, patients_data[pid])
            top = response.trials[:req.top_k]
            out.append({
                "patient_id": pid.split("-", 1)[1] if "-" in pid else pid,
                "primary_condition": response.patient_profile.primary_condition,
                "trials": [
                    {
                        "rank": i + 1,
                        "nct_id": t.id,
                        "score": t.score,
                        "label": t.overall_status_label,
                    }
                    for i, t in enumerate(top)
                ],
            })
        except Exception as e:
            print(f"   ! Skipped {pid}: {e}")
            out.append({"patient_id": pid, "error": str(e), "trials": []})

    Path(req.out_path).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return {"written": req.out_path, "n_patients": len(out)}
