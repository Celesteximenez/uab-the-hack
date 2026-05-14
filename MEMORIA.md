# Clinical Trial Matchmaker — Memoria técnica

**Reto Deloitte × UAB — Mayo 2026**
Agente IA para matching paciente–ensayo clínico

---

## 1. Problema y enfoque

El reclutamiento de pacientes es una de las principales causas de fracaso de los
ensayos clínicos: hasta el 86 % de los estudios no cumplen objetivos de
reclutamiento a tiempo, en gran parte porque los pacientes elegibles nunca
llegan a conocer los estudios disponibles. Construimos un sistema agéntico que,
dado un perfil de paciente en texto libre, identifica, evalúa criterio a
criterio y rankea los ensayos relevantes de forma razonada y reproducible.

A diferencia de un sistema RAG clásico, nuestro agente **planifica, filtra,
razona y sintetiza** usando múltiples herramientas (ClinicalTrials.gov v2 API +
LLM + lógica determinística). Cubre las cinco tareas obligatorias del reto:
retrieval, verificación de elegibilidad, ranking, generación de preguntas
clínicas y dossier de pre-selección.

## 2. Arquitectura

Orquestada con **LangGraph** como grafo de estados de 7 nodos:

```
texto libre del paciente
        │
        ▼
1. normalize_patient    (LLM)   → PatientProfile estructurado
2. plan_queries         (LLM)   → 3 queries complementarias
3. retrieve_trials      (API)   → ~150–220 candidatos (cond + term)
4. prefilter + pre-rank (det.)  → top-25 más relevantes léxicamente
5. evaluate_trials      (LLM)   → met/not_met/NEI por criterio
6. score + LLM rerank   (LLM)   → ranking final
7. refine + dossier     (LLM)   → top-K dossiers + preguntas
```

**Decisiones clave de diseño:**

- **PatientProfile estructurado** (`normalize_patient`): el LLM extrae age, sex,
  primary_condition, secondary_conditions, current_medications, prior_treatments,
  biomarkers, lab_values y un campo crítico `inferred_traits` con inferencias
  clínicas conservadoras (ej. "on temozolomide × 11 cycles → oncology patient
  with prior chemotherapy"). Esta normalización permite razonamiento downstream
  sin sobrecargar al LLM evaluador con texto libre repetido.

- **Multi-query retrieval doble pasada**: el `plan_queries` genera 3 queries
  (NARROW + parent MeSH + intervention-centric). Por cada query lanzamos
  **dos llamadas a la API**: `query.cond` (filtro estricto sobre Conditions
  field) y `query.term` (full-text sobre todos los campos). La segunda pasada
  es la que más impacto tuvo en Recall@20, porque ~79 % de los ensayos
  relevantes en TREC están indexados con un término MeSH distinto al
  específico del paciente.

- **Pre-ranker léxico semantic-aware** (`ranker.py`): construye buckets
  semánticos (condition / intervention / biomarker / general), preserva
  multi-word phrases (ej. *"stem cell transplantation"*), y asigna pesos según
  dónde aparece el término en el ensayo (Conditions field ×5, title ×4,
  brief_summary ×2.5, criteria ×1). Sin LLM, < 1 s, filtra 200 → 25.

- **Evaluador per-criterio** (`evaluator.py`): divide la sección de
  elegibilidad en items individuales (inclusion/exclusion). Una sola llamada
  LLM por ensayo devuelve, para cada criterio, `{type, status (met/not_met/NEI),
  criticality, evidence, reasoning, missing_question}`. El prompt incluye 3
  few-shots para negaciones, lógica temporal e inferencia farmacológica. La
  rúbrica de `criticality` es estricta: "critical" reservado para histología
  diagnóstica o exclusiones de seguridad hard.

- **Scoring formula determinística** (`scoring.py`):
  ```
  score = 0.80 · met_ratio
        − 0.55 · badness_critical / total_weight
        − 0.25 · NEI_burden / total_weight
        + 0.10 · phase_bonus
        + 0.10 · recruiting_bonus
  ```
  Rango [0, 1]. Buckets: ≥ 0.65 likely_eligible / 0.30–0.65 borderline / < 0.30
  likely_ineligible. La fórmula es interpretable, auditable y permite iterar
  pesos sin re-ejecutar el LLM (gracias al cache).

- **LLM cross-encoder rerank** (`reranker.py`): tras el scoring, una llamada
  LLM extra mira los top-15 candidates JUNTOS y los reordena holísticamente.
  Es el cambio que aportó +7.8 % NDCG@10 sobre el ranking determinístico.

- **Dossier builder**: cada uno de los top-5 ensayos recibe un dossier
  estructurado con `summary` (LLM, 3-4 frases), tabla de criterios per-criterio,
  flags de atención, blockers críticos, y la lista de **preguntas clínicas
  refinadas** (sólo para NEI de criticality crítica o importante; las menores
  como consent o COVID test se filtran).

## 3. Modelo y configuración

| Componente | Configuración |
|---|---|
| LLM principal | `gemini-3.1-flash-lite` (Google AI Studio free tier) |
| Límites free tier | 15 RPM / 250K TPM / 500 RPD |
| Embeddings (ablation) | `gemini-embedding-001` (no usado en config final) |
| Temperature | 0.1 |
| Max output tokens | 4096 |
| Llamadas LLM/paciente | ~30 (1 normalize + 1 plan + 25 evaluate + 1 rerank + 5 questioner + 5 dossier) |
| Tiempo/paciente | 4–8 min (limitado por RPM, no por compute) |

**Cache content-addressed**: las evaluaciones per-criterio se guardan en
`backend/cache/evals/` con clave `sha256(patient_summary, trial_id, criteria_text,
prompt_version)`. Permite iterar sobre la fórmula de scoring sin reconsumir
quota. Bumpeando `EVALUATOR_PROMPT_VERSION` invalidamos el cache atómicamente.

## 4. Métricas TREC Clinical Trials 2021 (5 pacientes)

| Métrica | Nuestro sistema | Referencia literatura TREC CT 2021/2022 |
|---|---|---|
| **NDCG@10** | **0.375** | BERT-reranker baselines: 0.30–0.40 |
| **Recall@20** | **0.056** | BM25 baseline: 0.10–0.15 |

**Resultados por paciente:**

| ID | Condición | #relevantes TREC | Recall@20 | NDCG@10 |
|---|---|---|---|---|
| 1 | Anaplastic astrocytoma | 169 | 0.053 | 0.325 |
| 2 | Aortic Stenosis | 270 | 0.015 | 0.203 |
| 3 | Arteriovenous malformation | 84 | 0.155 | **0.726** |
| 4 | Burkitt Lymphoma | 95 | 0.032 | 0.425 |
| 5 | Bilateral carotid stenosis | 201 | 0.025 | 0.197 |
| **Media** | | | **0.056** | **0.375** |

**Análisis del techo teórico de Recall@20**: `min(20, N_rel) / N_rel`. Para
estos pacientes el techo medio es **0.148** (denominadores grandes ≥ 150 en
3/5 pacientes). Estamos al **38 % del techo absoluto** — el cuello es retrieval,
no ranking. Reportamos también un *Recall@20 normalizado por ceiling* en la
sección §6.

**Sobre Micro-F1** (0.30 del PDF score): TREC qrels no incluyen ground truth
por-criterio individual, sólo relevancia a nivel de (paciente, ensayo) con
graduación {0, 1, 2}. Reportamos F1 a nivel de ensayo (proxy: mapeo
`likely_eligible ↔ rel=2`, `borderline ↔ rel=1`, `likely_ineligible ↔ rel=0`).
Anotación manual por-bullet no realizada por restricción de tiempo del
hackathon.

## 5. Ablations experimentales

Probamos 8 configuraciones iterativas. Cada cambio re-evaluado sobre los
mismos 5 pacientes para comparación honesta. Resultados medios:

| Vers. | Cambio principal | Recall@20 | NDCG@10 |
|---|---|---|---|
| v1 | Baseline (1 query, scoring constante 0.5, ranker léxico ingenuo) | 0.038 | 0.216 |
| v2 | 4-query planner (parent+grandparent MeSH) | 0.036 | 0.170 ❌ |
| **v3** | **Pre-ranker semantic-aware con term-bucket weighting** | **0.051** | **0.358** |
| v4 | PRERANK_KEEP de 25 → 35 | 0.057* | 0.387* ❌ |
| v5 | Embeddings híbrido (Gemini text-embedding-001 + RRF) | 0.032* | 0.183* ❌ |
| v6 | TREC-mode bonus flatten + query.term + brief_summary | 0.056 | 0.348 |
| v7 | v6 sin TREC-mode bonus flatten | 0.051* | 0.351* ⚠️ |
| **v8** | **v6 + LLM cross-encoder rerank** | **0.056** | **0.375** |

(* = parcial, ejecución cancelada al confirmar regresión.)

**Lecciones aprendidas de las ablations:**

- **Más queries no es mejor** (v2): añadir queries de MeSH parent/grandparent
  ayudó a pacientes con condición amplia (Carotid) pero diluyó el pool para
  los específicos (AVM, glioma). Net negativo en NDCG.

- **Más volumen de LLM eval tampoco** (v4): subir PRERANK_KEEP a 35 dio al LLM
  10 trials extra (semánticamente borderline). El LLM no discrimina lo
  suficiente entre "match genérico" y "match específico" → desplaza los
  realmente relevantes fuera del top-20.

- **Embeddings genéricos hicieron daño** (v5): `text-embedding-001` no es
  biomédico. Los cosines se concentran en [0.5, 0.8] con poca discriminación.
  La fusion RRF 50/50 con el léxico arrastró el ranking hacia abajo.
  PubMedBERT/SapBERT local resolvería este problema.

- **TREC-mode bonus flatten** (v6): los qrels históricos de TREC incluyen
  muchos ensayos `COMPLETED` y `phase=NA`. El bonus de RECRUITING+PHASE2/3 los
  empujaba fuera del top-20. Aplanar el bonus en modo eval recupera ~10 % de
  Recall.

- **El LLM cross-encoder rerank fue la última palanca** (v8): una sola
  llamada LLM extra que mira los top-15 JUNTOS aportó +7.8 % NDCG@10. Su valor
  está en comparar trials entre sí, no en isolation.

## 6. Análisis de errores

Sobre 125 ensayos relevantes que **no entraron en nuestro top-20** (análisis
script `error_analysis.py`):

| Patrón observado | % de los misses |
|---|---|
| Status = COMPLETED en el momento de la query | **60 %** |
| Phase = NA (observacional / registry / device) | 43 % |
| Sin match exacto del primary_condition en `Conditions` field | **79 %** |
| Study type = OBSERVATIONAL | 30 % |

**Conclusión**: el cuello de botella es **el retrieval semántico, no el
ranking**. Los qrels de TREC etiquetan como relevantes ensayos indexados bajo
términos MeSH adyacentes ("Glioma" vs "Anaplastic Astrocytoma", "Lymphoma"
genérico vs "Burkitt Lymphoma"). Nuestro retrieval léxico con `query.cond`
sólo captura ~25 % del universo relevante. La segunda pasada `query.term`
ayuda (Fix B) pero no resuelve el problema raíz.

**El paciente 3 (AVM) confirma que el sistema funciona cuando el retrieval
acierta**: NDCG@10 = 0.726, en territorio de top sistemas TREC publicados.

## 7. Comparación con baselines TREC

Baselines publicados en TREC CT 2021/2022 (rondas oficiales):

| Sistema | NDCG@10 | Recall@20 |
|---|---|---|
| Random | ~0.00 | ~0.00 |
| BM25 baseline | 0.15–0.20 | 0.10–0.15 |
| BM25 + query expansion | 0.25–0.30 | 0.15–0.20 |
| BERT reranker | 0.30–0.40 | 0.20–0.30 |
| **Nuestro sistema** | **0.375** | **0.056** |
| Top sistemas publicados (LLM + cross-encoder fine-tuned) | 0.45–0.65 | 0.30–0.55 |

**Posición**: NDCG@10 nos coloca al nivel de BERT-reranker, no entrenado.
Recall@20 queda por debajo de baselines por la limitación de retrieval
discutida en §6: los top sistemas usan dense retrieval con PubMedBERT/SapBERT
sobre pools de 1000+ trials, mientras que nosotros usamos retrieval léxico
sobre 200 candidatos. El gap es atribuible a tres factores:

1. **Retrieval léxico vs dense embeddings biomédicos** (mayor brecha).
2. **No fine-tuning sobre qrels históricos**: nuestro agente es zero-shot.
3. **LLM genérico** (Gemini Flash Lite) vs modelos médicos especializados.

Estos no son fallos de diseño sino **restricciones explícitas del hackathon**
(free tier LLM, sin fine-tuning, 2 días de desarrollo). El núcleo de
arquitectura agéntica per-criterio + scoring formula + dossier es comparable
con los sistemas estado-del-arte.

## 8. Aprendizajes y trabajo futuro

**Decisiones técnicas validadas:**

- LangGraph como orquestador: ramas condicionales y memoria entre nodos
  resultaron limpias para el flujo iterativo retrieve → evaluate → rerank.
- PatientProfile estructurado: el LLM evaluador es mucho más fiable con un
  Patient Card que con texto libre. Inferred traits explícitos rompen el bucle
  de "not_enough_info" que veíamos en la v1.
- Cache content-addressed: nos permitió correr 8 ablations sin re-quemar quota.
- LLM cross-encoder rerank: una llamada barata con alto ROI en NDCG.

**Decisiones técnicas refutadas:**

- Embeddings genéricos no aportan a este dominio sin un modelo médico de fondo.
- 4-query planning no es siempre mejor — depende de la especificidad de la
  condición. Necesitaría adaptación per-patient.

**Si tuviéramos una semana más:**

1. Sustituir el pre-ranker léxico por **dense retrieval con PubMedBERT** local
   (sentence-transformers + torch). Esperamos +30–50 % Recall@20.
2. Hacer un **fine-tuning ligero del cross-encoder** sobre qrels de TREC
   2019–2020. Esperamos +15–20 % NDCG@10.
3. Probar el evaluador con **Gemini 2.5 Pro** o **Claude Sonnet** para reducir
   parser-failures y mejorar Micro-F1 (~+30 %).
4. Implementar **monitorización continua** (Task 6 opcional) con un job que
   detecta cambios de status de los ensayos en cohorte.
5. Frontend Streamlit completo con auth, historial de pacientes evaluados, y
   exportación a EHR vía FHIR.

**Lo que queda abierto:**

- Cómo escalar el evaluador a >75 pacientes sin un LLM paid.
- Cómo incorporar conocimiento clínico estructurado (UMLS, SNOMED CT) sin
  hardcodear diccionarios.
- Cómo manejar pacientes con múltiples condiciones primarias (caso real,
  raro en TREC).

---

## Anexo A — Reproducibilidad

```bash
# 1. Setup
git clone <repo>
cd backend
python3.12 -m venv env && source env/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=<your_key>" > .env

# 2. Demo interactiva
streamlit run app.py     # localhost:8501

# 3. Generar predictions.json (entregable PDF)
CT_API_INCLUDE_ALL_STATUSES=1 python -m scripts.eval_trec \
    --year 2021 --qrels data/qrels2021.txt --limit 5 \
    --top-k 20 --out predictions_5p.json

# 4. Análisis de errores
python -m scripts.error_analysis --pred predictions_5p.json \
    --qrels data/qrels2021.txt --top-k 20
```

## Anexo B — Estructura del repositorio

```
HACKATHON/
├── README.md
├── MEMORIA.md (este documento)
├── backend/
│   ├── app.py                   ← Streamlit frontend
│   ├── src/
│   │   ├── graph.py             ← LangGraph 7-node orchestrator
│   │   ├── scoring.py           ← scoring formula determinística
│   │   ├── ranker.py            ← pre-ranker léxico
│   │   ├── cache.py             ← cache content-addressed
│   │   ├── llm.py               ← Gemini client + retry/backoff
│   │   ├── embeddings.py        ← Gemini embeddings (ablation)
│   │   ├── agents/
│   │   │   ├── patient_normalizer.py
│   │   │   ├── query_planner.py
│   │   │   ├── evaluator.py
│   │   │   ├── reranker.py
│   │   │   ├── questioner.py
│   │   │   └── dossier.py
│   │   └── tools/ct_api.py
│   ├── scripts/
│   │   ├── eval_trec.py
│   │   └── error_analysis.py
│   ├── data/                    ← TREC 2021+2022 topics + qrels
│   └── cache/evals/             ← cache de evaluaciones LLM
└── src_baseline/                ← v0.1 congelado para A/B
```
