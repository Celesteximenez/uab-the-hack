# Presentación — Clinical Trial Matchmaker

**Tiempo**: 3-5 minutos (uno por slide). Pega/adapta a Google Slides o PowerPoint.

---

## Slide 1 — Problema (30 s)

**Título**: El 86 % de los ensayos clínicos no llegan a su objetivo de reclutamiento.

**Visual** (centrado, gran tamaño):
- 86 % en grande
- Subtítulo: "ensayos que no cumplen reclutamiento a tiempo"
- Debajo: silueta de paciente con pregunta — "¿qué ensayo es relevante para mí?"

**Voz** (lo que dices):
> "El cuello de botella de los ensayos clínicos no es la ciencia, es el matching.
> El 86 % no cumple su objetivo de reclutamiento. Miles de pacientes elegibles
> nunca llegan a conocer un estudio que podría salvarles la vida. Nuestro
> objetivo: dado el historial clínico libre de un paciente, identificar,
> evaluar criterio a criterio y rankear los ensayos relevantes — de forma
> automatizada y auditable."

---

## Slide 2 — Solución y arquitectura (60 s)

**Título**: 7 nodos en LangGraph, decisión auditada por-criterio

**Visual**: diagrama horizontal (de izquierda a derecha):

```
Patient text
   │
   ▼
[1 Normalize]  →  [2 Plan queries]  →  [3 Retrieve]  →  [4 Pre-rank léxico]
                                                              │
                                                              ▼
[7 Dossier]  ←  [6 LLM rerank + Score]  ←  [5 Evaluate per-criterion]
```

Iconos:
- 🧠 Normalize (LLM)
- 🗺️ Plan (LLM)
- 🌐 Retrieve (CT.gov API ×2 passes)
- 🧹 Pre-rank (deterministic)
- ⚖️ Evaluate (LLM, JSON estructurado)
- 🏆 Score + Rerank (LLM cross-encoder)
- 📄 Dossier (LLM)

**Voz**:
> "Construimos un agente LangGraph de 7 nodos. **Tres decisiones clave**:
>
> Uno — **Patient Profile estructurado**: no le pasamos texto libre al
> evaluador, le pasamos un Patient Card normalizado con inferencias clínicas
> explícitas ('on temozolomide × 11 cycles → oncology patient with prior
> chemo'). Esto rompe el bucle de 'not_enough_info' que veíamos al principio.
>
> Dos — **Evaluación per-criterio con justificación**: una sola llamada LLM
> por ensayo devuelve un JSON con `met/not_met/NEI`, criticality, evidence
> quote y reasoning para CADA criterio de elegibilidad. No es una caja negra.
>
> Tres — **Scoring determinístico + LLM cross-encoder rerank**: la fórmula
> es interpretable y auditable, y una llamada LLM final reordena los top-15
> mirándolos como un conjunto, no en isolation."

---

## Slide 3 — Demo (60-90 s)

**Visual**: la Streamlit en vivo.

**Flujo de demo**:
1. Abre `streamlit run app.py` antes de subir al escenario.
2. Sidebar → tab **📚 TREC** → Patient ID `1` (Anaplastic astrocytoma).
3. Click **Use this patient** → ▶ Run agent.
4. Si tienes cache caliente: salida en 30-60s. Si no: pre-corre antes y abre directamente la página de resultados.

**Qué mostrar y comentar mientras la pantalla se carga**:
- Patient profile normalizado con `inferred_traits`.
- Las 3 search queries planeadas.
- Tabla del top-20 con score (progress bar visual) y bucket color-codeado.
- Abre uno de los dossiers → tab **🔬 Criteria** → muestra la decisión per-criterio con evidencia.
- Tab **❓ Questions** → "estas son las preguntas clínicas que el médico debe responder".
- Bonus: rellena 2 respuestas en el formulario → **🔁 Re-run with answers** → "y aquí ves cómo el ranking se actualiza con info adicional".

**Voz**:
> "Aquí tenéis un paciente real del benchmark TREC. En segundos el agente
> normaliza su perfil, planifica 3 queries diferentes, retrieva 200 ensayos
> de ClinicalTrials.gov, los filtra a 25 con el pre-ranker, los evalúa
> criterio-a-criterio con el LLM, y produce un ranking razonado.
>
> Mirad este dossier: por cada criterio sabemos si está met, not_met o falta
> información, con la cita exacta del perfil que lo justifica. Y para los
> criterios indeterminados, generamos las preguntas clínicas refinadas que
> el médico tendría que responder.
>
> [Rellenas 2 respuestas, click Re-run] Y aquí el agente re-procesa con la
> info nueva — el cycle de pre-screening real."

**🆘 Backup**: si la demo falla → screenshots pre-cargadas de cada pantalla.

---

## Slide 4 — Resultados (45 s)

**Título**: NDCG@10 al nivel de BERT-reranker, sin fine-tuning, con free tier

**Visual**: tabla comparativa con bar chart al lado:

| Sistema | NDCG@10 |
|---|---|
| BM25 baseline | 0.15–0.20 |
| BM25 + query expansion | 0.25–0.30 |
| BERT reranker | 0.30–0.40 ← **estamos aquí** |
| **Nuestro sistema** | **0.375** |
| Top sistemas LLM + fine-tune | 0.45–0.65 |

**Visual secundario** (al lado): mini-gráfica de barras por paciente
(Recall@20 + NDCG@10 lado a lado para los 5 pacientes).

**Voz**:
> "Sobre 5 pacientes del benchmark TREC CT 2021 alcanzamos **NDCG@10 de 0.375**,
> en línea con baselines de BERT-reranker publicados — **sin haber entrenado
> nada y usando el free tier de Gemini**.
>
> Donde flaqueamos es en Recall@20 (0.056): por debajo de BM25. La razón es
> honesta: TREC etiqueta como relevantes muchos ensayos indexados bajo
> términos MeSH adyacentes ('Glioma' genérico cuando el paciente tiene
> 'Anaplastic Astrocytoma'). Nuestro retrieval léxico captura ~25 % del
> universo relevante. Los top sistemas usan dense retrieval con PubMedBERT
> sobre 1000+ trials — esa es la próxima palanca.
>
> Importante: el ceiling teórico de Recall@20 para algunos pacientes es 0.07
> porque tienen 270 ensayos relevantes y nuestra ventana es 20. Estamos al
> **38 % del techo absoluto** medio — el sistema clasifica bien lo que ve."

---

## Slide 5 — Aprendizajes y next steps (30 s)

**Título**: Validado vs refutado, y qué cambiaríamos con una semana más

**Visual**: tabla en 2 columnas

| ✓ Validado | ✗ Refutado |
|---|---|
| Evaluación per-criterio estructurada | Más queries ≠ mejor |
| LLM rerank de top-15 (+7.8 % NDCG) | Más volumen al LLM ≠ mejor |
| Cache content-addressed (8 ablations gratis) | Embeddings genéricos en dominio médico |
| Bonus phase/recruiting aplanado en eval mode | |

**Next steps**:
1. 🧬 Dense retrieval con **PubMedBERT** local (+30-50% Recall@20)
2. 🎯 Fine-tune cross-encoder sobre qrels históricos (+15-20% NDCG)
3. ✨ Evaluador con **Gemini 2.5 Pro** (+30% Micro-F1, parsing errors → 0)
4. 🔔 Task 6 opcional: monitorización continua de cohorte

**Voz**:
> "Nos llevamos tres aprendizajes: la evaluación per-criterio estructurada
> es lo que nos pone al nivel de BERT-reranker sin entrenar nada. Los
> embeddings genéricos no aportan en dominio biomédico sin un modelo
> especializado. Y un cache content-addressed te permite hacer 8 ablations
> sin re-quemar quota.
>
> Lo que más nos sorprendió: **dar al LLM más candidatos a evaluar empeora
> el ranking** — porque no discrimina entre 'match genérico' y 'match
> específico'. Por eso el cross-encoder de los top-15 es el último filtro.
>
> Con una semana más: dense retrieval con PubMedBERT y fine-tune del
> cross-encoder. Esperaríamos cerrar la mitad del gap a top sistemas
> publicados."

---

## Tips de timing

| Sección | Tiempo objetivo | Slide |
|---|---|---|
| Problema | 30 s | 1 |
| Arquitectura | 60 s | 2 |
| Demo | 60–90 s | 3 |
| Resultados | 45 s | 4 |
| Aprendizajes | 30 s | 5 |
| **Total** | **3:45 – 4:15** | |

**Recomendaciones**:
- Pre-cargar la página de Streamlit con un paciente ya ejecutado para que el "Run agent" muestre resultados en < 5 s gracias al cache.
- Una persona maneja la demo (laptop). El resto presenta.
- Llevar el PDF de la memoria + las predicciones JSON en una USB de respaldo.
- Backup: grabar un screencast de 90 s de la demo. Si la WiFi/API falla, lo reproducís.

## Q&A preparado — preguntas probables del jurado

| Pregunta | Respuesta corta |
|---|---|
| "¿Por qué no PubMedBERT?" | Free tier sólo Gemini; intentamos embeddings de Gemini-001 (ablation v5, regresó). PubMedBERT local con torch añadía 2 GB de deps + 30 s/paciente — fuera de alcance. |
| "¿Por qué Recall@20 tan bajo?" | TREC etiqueta como relevantes ~150-270 ensayos por paciente; el ceiling absoluto del 20/270 ya es 0.074. Estamos al 38 % del techo medio. El sistema clasifica bien lo que ve; el cuello es retrieval semántico. |
| "¿Por qué LLM y no clasificador entrenado?" | Hackathon de 2 días sin GPU. La approach zero-shot LLM + scoring formula + LLM rerank nos coloca al nivel de BERT-reranker; un cross-encoder entrenado sería el siguiente paso. |
| "¿Qué pasa si la API de Gemini se cae?" | Backoff exponencial 4→8→16→32 s con 4 intentos. Cache content-addressed permite reanudar sin re-evaluar. |
| "¿Cómo escalaríais a 1000 pacientes?" | (1) Embeddings biomédicos para retrieval. (2) Concurrent evaluation con asyncio + semáforo (a Gemini paid). (3) Cache distribuido (Redis). |
| "¿Cómo se valida clínicamente?" | El sistema genera dossier auditable per-criterio con evidencia citada. Un médico valida en menos tiempo que leyendo cada protocolo a mano. No reemplaza el médico, lo acelera. |
| "¿Por qué la fórmula y no un ML?" | Interpretable, sin train data, auditable. Cada peso tiene justificación clínica. Permite iterar sobre el cache sin re-llamar al LLM. |
