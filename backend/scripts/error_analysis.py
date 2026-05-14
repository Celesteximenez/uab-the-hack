"""Análisis de errores: qué ensayos relevantes nos hemos perdido y por qué.

Lee un JSON de predicciones + qrels, encuentra los relevantes que NO están en el top-K,
recupera sus metadatos desde ClinicalTrials.gov y agrega patrones:
- Distribución de fases en los misses
- Distribución de estados de reclutamiento
- Si el ensayo menciona la condición principal del paciente en su campo `conditions`
- Si es interventional vs observational

Salida: desglose por paciente + patrones agregados para guiar las próximas mejoras.

Uso:
    python -m scripts.error_analysis --pred predictions_5p_v3.json --qrels data/qrels2021.txt --top-k 20
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

import requests

sys.path.insert(0, str(Path(__file__).parent.parent))


CT_API = "https://clinicaltrials.gov/api/v2/studies"


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = defaultdict(dict)
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        topic, _, nct, rel = parts[0], parts[1], parts[2], parts[3]
        try:
            out[topic][nct] = int(rel)
        except ValueError:
            continue
    return out


def fetch_trials_metadata(nct_ids: List[str]) -> Dict[str, dict]:
    """Batch-fetch trial metadata. We use the per-trial endpoint for reliability."""
    out: Dict[str, dict] = {}
    for nct in nct_ids:
        try:
            url = f"{CT_API}/{nct}"
            resp = requests.get(url, params={"format": "json"}, timeout=15)
            if resp.status_code != 200:
                continue
            data = resp.json()
            proto = data.get("protocolSection", {})
            ident = proto.get("identificationModule", {})
            design = proto.get("designModule", {})
            status_m = proto.get("statusModule", {})
            cond_m = proto.get("conditionsModule", {})
            arms = proto.get("armsInterventionsModule", {})
            interventions = arms.get("interventions", []) or []
            out[nct] = {
                "id": nct,
                "title": ident.get("briefTitle", ""),
                "phase": ", ".join(design.get("phases", []) or []) or "NA",
                "status": status_m.get("overallStatus", "UNKNOWN"),
                "study_type": design.get("studyType", "UNKNOWN"),
                "conditions": cond_m.get("conditions", []) or [],
                "n_interventions": len(interventions),
                "intervention_types": list({(i.get("type") or "") for i in interventions}),
            }
            time.sleep(0.05)  # polite
        except Exception as e:
            print(f"   ! fetch failed for {nct}: {e}")
    return out


def analyse_patient(pid: str, ranked_ncts: List[str], qrels: Dict[str, int], primary_cond: str, top_k: int):
    """Returns (hits, misses_meta_list, summary_dict)."""
    relevant = {nct: rel for nct, rel in qrels.items() if rel > 0}
    top_k_set: Set[str] = set(ranked_ncts[:top_k])

    hits = [nct for nct in relevant if nct in top_k_set]
    missed_ncts = [nct for nct in relevant if nct not in top_k_set]

    # Highly relevant misses are most painful
    missed_rel2 = [n for n in missed_ncts if relevant[n] == 2]
    missed_rel1 = [n for n in missed_ncts if relevant[n] == 1]

    # Sample up to 25 missed trials (most painful = rel=2 first)
    sample_ncts = (missed_rel2 + missed_rel1)[:25]
    metas = fetch_trials_metadata(sample_ncts)

    # Categorize misses
    phase_counter = Counter()
    status_counter = Counter()
    study_type_counter = Counter()
    cond_match_counter = Counter()
    primary_cond_lc = (primary_cond or "").lower()

    for nct, m in metas.items():
        phase_counter[m["phase"]] += 1
        status_counter[m["status"]] += 1
        study_type_counter[m["study_type"]] += 1
        # Does any trial condition mention the patient's primary condition?
        cond_text = " | ".join(m["conditions"]).lower()
        if primary_cond_lc and primary_cond_lc in cond_text:
            cond_match_counter["matches_primary"] += 1
        else:
            cond_match_counter["does_not_match"] += 1

    return {
        "patient_id": pid,
        "primary_condition": primary_cond,
        "n_relevant_total": len(relevant),
        "n_rel2_total": sum(1 for r in relevant.values() if r == 2),
        "n_rel1_total": sum(1 for r in relevant.values() if r == 1),
        "n_hits_in_top_k": len(hits),
        "n_missed_rel2": len(missed_rel2),
        "n_missed_rel1": len(missed_rel1),
        "n_sampled_for_inspection": len(metas),
        "phase_of_missed": phase_counter,
        "status_of_missed": status_counter,
        "study_type_of_missed": study_type_counter,
        "primary_cond_match_in_missed": cond_match_counter,
        "missed_examples": [
            {"id": nct, "phase": m["phase"], "status": m["status"], "study_type": m["study_type"], "title": m["title"][:80]}
            for nct, m in list(metas.items())[:5]
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--qrels", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    preds = json.loads(args.pred.read_text())
    qrels = load_qrels(args.qrels)

    overall_phase = Counter()
    overall_status = Counter()
    overall_study_type = Counter()
    overall_cond_match = Counter()

    for p in preds:
        pid = p["patient_id"]
        # Patient IDs in predictions are like "1" or "2021-1" depending on year prefix
        qrels_pid = pid.split("-")[1] if "-" in pid else pid
        if qrels_pid not in qrels:
            continue
        ranked_ncts = [t["nct_id"] for t in p["trials"]]
        result = analyse_patient(qrels_pid, ranked_ncts, qrels[qrels_pid], p.get("primary_condition", ""), args.top_k)

        print("\n" + "=" * 78)
        print(f"PATIENT {pid}  |  {result['primary_condition']}")
        print(f"  TREC relevants: {result['n_relevant_total']} total ({result['n_rel2_total']} eligible, {result['n_rel1_total']} excluded)")
        print(f"  Hits in top-{args.top_k}: {result['n_hits_in_top_k']}")
        print(f"  Missed: {result['n_missed_rel2']} eligible + {result['n_missed_rel1']} excluded")
        print(f"  Inspected (sample): {result['n_sampled_for_inspection']} missed")
        print(f"  Phase of missed: {dict(result['phase_of_missed'])}")
        print(f"  Status of missed: {dict(result['status_of_missed'])}")
        print(f"  Study type: {dict(result['study_type_of_missed'])}")
        print(f"  Primary condition match in missed: {dict(result['primary_cond_match_in_missed'])}")
        print(f"  Examples:")
        for ex in result["missed_examples"]:
            print(f"    - {ex['id']} [{ex['phase']}/{ex['status']}/{ex['study_type']}] {ex['title']}")

        overall_phase.update(result["phase_of_missed"])
        overall_status.update(result["status_of_missed"])
        overall_study_type.update(result["study_type_of_missed"])
        overall_cond_match.update(result["primary_cond_match_in_missed"])

    print("\n" + "=" * 78)
    print("OVERALL PATTERNS OF MISSED RELEVANT TRIALS")
    print("=" * 78)
    print(f"  Phase distribution: {dict(overall_phase.most_common())}")
    print(f"  Status distribution: {dict(overall_status.most_common())}")
    print(f"  Study type distribution: {dict(overall_study_type.most_common())}")
    print(f"  Primary condition match: {dict(overall_cond_match)}")


if __name__ == "__main__":
    main()
