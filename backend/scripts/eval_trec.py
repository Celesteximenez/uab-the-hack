"""CLI para ejecutar el agente sobre un archivo TREC de topics y:

1. Generar predictions.json (top-K ensayos por paciente).
2. Calcular Recall@20 / NDCG@10 si se proporciona un archivo qrels.

Uso:
    python -m scripts.eval_trec --year 2021 --top-k 20
    python -m scripts.eval_trec --year 2021 --qrels data/qrels2021.txt --top-k 20

Formato qrels (estándar TREC): una línea por (topic, _, NCTId, relevancia).
  Ejemplo: `1 0 NCT01234567 2`
  Relevancia: 0 = no relevante, 1 = excluido (relacionado), 2 = elegible.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Hacemos `src` importable al ejecutar `python scripts/eval_trec.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_trec_topics
from src.graph import app as agent


# ---------- MÉTRICAS ----------------------------------------------------------

def recall_at_k(predicted: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top = predicted[:k]
    hits = sum(1 for n in top if n in relevant)
    return hits / len(relevant)


def dcg(relevances: list) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(relevances))


def ndcg_at_k(predicted: list, qrels: dict, k: int) -> float:
    """qrels: NCTId -> relevancia graduada para este paciente."""
    if not qrels:
        return 0.0
    rels = [qrels.get(n, 0) for n in predicted[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return (dcg(rels) / idcg) if idcg > 0 else 0.0


def load_qrels(path: Path) -> dict:
    """Devuelve {topic_id: {nct_id: relevancia}}."""
    out = defaultdict(dict)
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


# ---------- EJECUCIÓN ---------------------------------------------------------

def run(year: str, patient_ids, top_k: int, qrels_path: Path, out_path: Path, limit: int):
    topics_file = Path(__file__).parent.parent / "data" / f"topics{year}.xml"
    if not topics_file.exists():
        sys.exit(f"Archivo de topics no encontrado: {topics_file}")

    patients = load_trec_topics(topics_file)
    if patient_ids:
        patients = {k: v for k, v in patients.items() if k in set(patient_ids)}
    if limit:
        patients = dict(list(patients.items())[:limit])

    qrels = load_qrels(qrels_path) if qrels_path and qrels_path.exists() else {}

    predictions = []
    metrics = {"recall@20": [], "ndcg@10": [], "n_evaluated": 0}

    for pid, text in patients.items():
        print(f"\n=== Paciente {pid} ===")
        try:
            result = agent.invoke({"patient_id": pid, "patient_text": text})
        except Exception as e:
            print(f"   ! Error del pipeline: {e}")
            predictions.append({"patient_id": pid, "error": str(e), "trials": []})
            continue

        trials = result.get("trial_evaluations", [])
        ranked_nct = [t.id for t in trials]

        predictions.append({
            "patient_id": pid,
            "primary_condition": result["profile"].primary_condition,
            "trials": [
                {"rank": i + 1, "nct_id": t.id, "score": t.score, "label": t.overall_status_label}
                for i, t in enumerate(trials[:top_k])
            ],
        })

        if qrels and pid in qrels:
            # Relevancia graduada TREC: 0=no relevante, 1=excluido (relacionado), 2=elegible.
            # Para Recall@K usamos el conjunto RELEVANTE (rel > 0).
            relevant_set = {nct for nct, rel in qrels[pid].items() if rel > 0}
            r20 = recall_at_k(ranked_nct, relevant_set, 20)
            n10 = ndcg_at_k(ranked_nct, qrels[pid], 10)
            n_rel = len(relevant_set)
            n_hits = sum(1 for n in ranked_nct[:20] if n in relevant_set)
            metrics["recall@20"].append(r20)
            metrics["ndcg@10"].append(n10)
            metrics["n_evaluated"] += 1
            print(f"   recall@20={r20:.3f} ({n_hits}/{n_rel} relevantes en top-20)  ndcg@10={n10:.3f}")

    out_path.write_text(json.dumps(predictions, indent=2, ensure_ascii=False))
    print(f"\n✅ Predicciones escritas en {out_path}")

    if metrics["n_evaluated"]:
        mean_r = sum(metrics["recall@20"]) / metrics["n_evaluated"]
        mean_n = sum(metrics["ndcg@10"]) / metrics["n_evaluated"]
        print(f"\n📊 MÉTRICAS sobre {metrics['n_evaluated']} pacientes con qrels:")
        print(f"   Recall@20: {mean_r:.4f}")
        print(f"   NDCG@10  : {mean_n:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="2021", choices=["2021", "2022"])
    ap.add_argument("--patients", nargs="*", help="Restringir a IDs de paciente específicos")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--qrels", type=Path, default=None, help="Ruta al archivo qrels de TREC (opcional)")
    ap.add_argument("--out", type=Path, default=Path("predictions.json"))
    ap.add_argument("--limit", type=int, default=0, help="Procesar como máximo N pacientes")
    args = ap.parse_args()
    run(args.year, args.patients, args.top_k, args.qrels, args.out, args.limit)


if __name__ == "__main__":
    main()
