"""Streamlit frontend for the Clinical Trial Matchmaker agent.

Run with:
    streamlit run app.py
"""
import json
import sys
from pathlib import Path

# Make 'src' importable when running `streamlit run app.py` from this folder
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from src.graph import app as agent
from src.data_loader import load_trec_topics

# ---------------------------------------------------------------------------- CONFIG

st.set_page_config(
    page_title="Clinical Trial Matchmaker",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).parent / "data"
TOPICS_FILES = {
    "TREC 2021": DATA_DIR / "topics2021.xml",
    "TREC 2022": DATA_DIR / "topics2022.xml",
}

# ---------------------------------------------------------------------------- CSS

st.markdown("""
<style>
    /* Hero header */
    .hero {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 60%, #06b6d4 100%);
        padding: 2.2rem 2.2rem 1.8rem 2.2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 24px rgba(30,58,138,0.15);
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: white;
    }
    .hero p {
        margin: 0.5rem 0 0 0;
        color: rgba(255,255,255,0.92);
        font-size: 1.05rem;
    }
    .badge-row {
        margin-top: 1rem;
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(255,255,255,0.18);
        padding: 0.25rem 0.75rem;
        border-radius: 16px;
        font-size: 0.82rem;
        color: white;
    }

    /* Section headers */
    .section-h {
        font-size: 1.35rem;
        font-weight: 600;
        margin-top: 1.3rem;
        margin-bottom: 0.6rem;
        color: #0f172a;
        border-left: 4px solid #3b82f6;
        padding-left: 0.7rem;
    }

    /* Profile card */
    .profile-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .profile-row { margin-bottom: 0.35rem; }
    .profile-label {
        color: #475569;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .profile-value {
        color: #0f172a;
        font-size: 0.95rem;
    }

    /* Bucket pills */
    .pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 14px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .pill-eligible    { background: #d1fae5; color: #065f46; }
    .pill-borderline  { background: #fef3c7; color: #92400e; }
    .pill-ineligible  { background: #fee2e2; color: #991b1b; }
    .pill-unknown     { background: #e5e7eb; color: #1f2937; }

    /* Query pills */
    .query-pill {
        background: #eef2ff;
        color: #3730a3;
        padding: 0.35rem 0.85rem;
        border-radius: 10px;
        font-family: monospace;
        font-size: 0.88rem;
        display: inline-block;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }

    /* Dossier card */
    .dossier-meta {
        background: #f1f5f9;
        padding: 0.7rem 1rem;
        border-radius: 8px;
        font-size: 0.88rem;
    }

    /* Make metric labels darker */
    [data-testid="stMetricLabel"] { color: #475569 !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------- HELPERS

@st.cache_data
def load_topics(year_label: str) -> dict:
    """Load + cache TREC topics."""
    f = TOPICS_FILES.get(year_label)
    if not f or not f.exists():
        return {}
    return load_trec_topics(f)


def bucket_pill(label: str) -> str:
    cls = {
        "likely_eligible": "pill pill-eligible",
        "borderline": "pill pill-borderline",
        "likely_ineligible": "pill pill-ineligible",
        "ineligible": "pill pill-ineligible",
    }.get(label, "pill pill-unknown")
    return f'<span class="{cls}">{label.replace("_", " ")}</span>'


def status_emoji(status: str) -> str:
    return {
        "met": "✅",
        "not_met": "❌",
        "not_enough_info": "❔",
    }.get(status, "•")


def criticality_emoji(criticality: str) -> str:
    return {
        "critical": "🔴",
        "important": "🟡",
        "minor": "⚪",
    }.get(criticality, "•")


# ---------------------------------------------------------------------------- SIDEBAR

with st.sidebar:
    st.markdown("### 🩺 Patient input")

    tab_trec, tab_paste, tab_upload = st.tabs(["📚 TREC", "✍️ Paste", "📂 Upload"])

    patient_text = ""
    patient_id = "ad-hoc"

    with tab_trec:
        year = st.selectbox("Year", list(TOPICS_FILES.keys()))
        topics = load_topics(year)
        if topics:
            ids_sorted = sorted(topics.keys(), key=lambda x: int(x) if x.isdigit() else 0)
            selected_id = st.selectbox("Patient ID", ids_sorted)
            preview_text = topics.get(selected_id, "")
            if st.checkbox("Show preview", value=False):
                st.text(preview_text[:600] + ("..." if len(preview_text) > 600 else ""))
            # Mark as the active source if the user lands on this tab
            if st.button("Use this patient", use_container_width=True, key="use_trec"):
                st.session_state["pt_text"] = preview_text
                st.session_state["pt_id"] = selected_id
        else:
            st.warning(f"No topics file for {year}.")

    with tab_paste:
        free_id = st.text_input("Patient ID (optional)", value="ad-hoc", key="free_id")
        free_text = st.text_area(
            "Clinical history (English)",
            placeholder="e.g. 58yo female with HER2+ metastatic breast cancer, prior trastuzumab+pertuzumab, currently on T-DM1, ECOG 1, no brain metastases on recent MRI...",
            height=220,
            key="free_text",
        )
        if st.button("Use this text", use_container_width=True, key="use_paste"):
            st.session_state["pt_text"] = free_text
            st.session_state["pt_id"] = free_id or "ad-hoc"

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop a `.txt` file with the patient history",
            type=["txt", "md"],
            accept_multiple_files=False,
        )
        up_id = st.text_input("Patient ID (optional)", value="uploaded", key="up_id")
        if uploaded is not None:
            try:
                content = uploaded.read().decode("utf-8", errors="ignore")
                with st.expander("File preview"):
                    st.text(content[:600] + ("..." if len(content) > 600 else ""))
                if st.button("Use this file", use_container_width=True, key="use_upload"):
                    st.session_state["pt_text"] = content
                    st.session_state["pt_id"] = up_id or uploaded.name
            except Exception as e:
                st.error(f"Could not read file: {e}")

    patient_text = st.session_state.get("pt_text", "")
    patient_id = st.session_state.get("pt_id", "ad-hoc")

    st.divider()

    if patient_text:
        st.success(f"**Patient ready:** `{patient_id}` &nbsp;·&nbsp; `{len(patient_text)}` chars")
    else:
        st.caption("Pick a patient in one of the tabs above.")

    btn_run = st.button(
        "▶ Run agent",
        type="primary",
        use_container_width=True,
        disabled=not patient_text or len(patient_text.strip()) < 20,
    )
    # Honor "auto re-run after answering questions" by popping the session flag
    run = btn_run or st.session_state.pop("auto_run", False)

    st.divider()
    with st.expander("ℹ️ About"):
        st.markdown(
            "Powered by **LangGraph + Gemini 3.1 Flash Lite**.\n\n"
            "7 nodes: normalize → plan → retrieve → prefilter → evaluate → rerank → dossier.\n\n"
            "Per-criterion eligibility with `met` / `not_met` / `NEI` and deterministic scoring."
        )

# ---------------------------------------------------------------------------- MAIN

# Hero header
st.markdown("""
<div class="hero">
    <h1>🩺 Clinical Trial Matchmaker</h1>
    <p>From a free-text patient history to a ranked, justified list of clinical trials — per-criterion eligibility, dossiers, and clinical questions for missing data.</p>
    <div class="badge-row">
        <span class="badge">LangGraph</span>
        <span class="badge">Gemini 3.1 Flash Lite</span>
        <span class="badge">ClinicalTrials.gov</span>
        <span class="badge">TREC CT 2021 / 2022</span>
        <span class="badge">UAB × Deloitte 2026</span>
    </div>
</div>
""", unsafe_allow_html=True)


if not run:
    st.info(
        "👈 **To start**: pick a patient on the left — choose a TREC topic, "
        "paste a free-text history, or upload a `.txt` file. Then click **▶ Run agent**."
    )
    cA, cB, cC = st.columns(3)
    with cA:
        st.markdown("#### 1️⃣ Normalize")
        st.caption("Extracts a structured Patient Profile from free text (age, condition, meds, biomarkers, conservative clinical inferences).")
    with cB:
        st.markdown("#### 2️⃣ Retrieve + Rank")
        st.caption("Plans 3 queries, retrieves 100-220 trials from ClinicalTrials.gov, pre-ranks lexically + LLM cross-encoder rerank.")
    with cC:
        st.markdown("#### 3️⃣ Evaluate + Dossier")
        st.caption("Per-criterion eligibility (`met`/`not_met`/`NEI`), criticality, evidence quotes, and physician-facing questions for gaps.")
    st.stop()

# ----- Run the pipeline ----------------------------------------------------------------

with st.status("Running 7-node agent...", expanded=True) as status:
    st.write("🧠 Normalizing patient profile...")
    st.write("🗺️ Planning queries → 🌐 retrieving → 🧹 pre-ranking...")
    st.write("⚖️ Evaluating criterion-by-criterion (this is the slow part)...")
    st.write("🏆 Cross-encoder rerank → 📄 dossier...")
    try:
        result = agent.invoke({"patient_id": patient_id, "patient_text": patient_text})
        status.update(label="Pipeline complete ✓", state="complete", expanded=False)
    except Exception as e:
        status.update(label=f"Pipeline failed: {type(e).__name__}", state="error")
        st.error(f"Agent failed: {type(e).__name__}: {e}")
        st.stop()

profile = result.get("profile")
queries = result.get("queries", [])
raw_trials = result.get("raw_trials", [])
prefiltered = result.get("prefiltered_trials", [])
trial_evals = result.get("trial_evaluations", [])
dossiers = result.get("dossiers", [])

# ----- Top metrics + download ----------------------------------------------------------

c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.5])
c1.metric("📚 Queries", len(queries))
c2.metric("🌐 Retrieved", len(raw_trials))
c3.metric("⚖️ LLM-evaluated", len(prefiltered))
c4.metric("🏆 Final ranked", len(trial_evals))

# Build the predictions JSON (single-patient file in the same format that
# scripts/eval_trec.py produces for the TREC submission).
prediction_blob = {
    "patient_id": patient_id,
    "primary_condition": profile.primary_condition if profile else None,
    "trials": [
        {
            "rank": i + 1,
            "nct_id": t.id,
            "score": round(t.score, 4),
            "label": t.overall_status_label,
        }
        for i, t in enumerate(trial_evals[:20])
    ],
}
with c5:
    st.markdown("&nbsp;")  # vertical spacing
    st.download_button(
        label="⬇️ Download predictions.json",
        data=json.dumps(prediction_blob, indent=2, ensure_ascii=False),
        file_name=f"predictions_{patient_id}.json",
        mime="application/json",
        use_container_width=True,
        help="Per-deliverable JSON with the ranked top-20 NCT IDs for this patient.",
    )

# ----- Patient profile -----------------------------------------------------------------

st.markdown('<div class="section-h">🧠 Patient profile (normalized)</div>', unsafe_allow_html=True)

if profile is not None:
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        items = [
            ("Primary condition", profile.primary_condition),
            ("Age / Sex", f"{profile.age or '—'} / {profile.sex or '—'}"),
            ("Comorbidities", ", ".join(profile.secondary_conditions) or "—"),
            ("Current medications", ", ".join(profile.current_medications) or "—"),
            ("Prior treatments", ", ".join(profile.prior_treatments) or "—"),
        ]
        rows = "".join(
            f'<div class="profile-row"><span class="profile-label">{k}:</span> '
            f'<span class="profile-value">{v}</span></div>'
            for k, v in items
        )
        st.markdown(f'<div class="profile-card">{rows}</div>', unsafe_allow_html=True)
    with pcol2:
        items = [
            ("Biomarkers", ", ".join(profile.biomarkers) or "—"),
            ("Labs", ", ".join(profile.lab_values) or "—"),
            ("Performance status", profile.ecog_or_performance or "—"),
        ]
        rows = "".join(
            f'<div class="profile-row"><span class="profile-label">{k}:</span> '
            f'<span class="profile-value">{v}</span></div>'
            for k, v in items
        )
        if profile.inferred_traits:
            traits_html = "<br>".join(f"&nbsp;&nbsp;• {t}" for t in profile.inferred_traits)
            rows += (
                f'<div class="profile-row"><span class="profile-label">Inferred traits:</span><br>'
                f'<span class="profile-value">{traits_html}</span></div>'
            )
        st.markdown(f'<div class="profile-card">{rows}</div>', unsafe_allow_html=True)

    with st.expander("📝 Raw clinical summary"):
        st.write(profile.raw_summary)

# ----- Search queries -------------------------------------------------------------------

if queries:
    st.markdown('<div class="section-h">🗺️ Search strategy</div>', unsafe_allow_html=True)
    pills_html = ""
    for cond, term in queries:
        label = f"condition: {cond}"
        if term:
            label += f"  &nbsp;+ &nbsp;term: {term}"
        pills_html += f'<span class="query-pill">{label}</span>'
    st.markdown(pills_html, unsafe_allow_html=True)

# ----- Ranked trials table --------------------------------------------------------------

st.markdown('<div class="section-h">🏆 Ranked trials (top 20)</div>', unsafe_allow_html=True)

if not trial_evals:
    st.warning("No trials were ranked.")
else:
    rows = []
    for i, t in enumerate(trial_evals[:20], 1):
        rows.append({
            "Rank": i,
            "NCT": t.id,
            "Title": (t.title or "")[:80],
            "Score": round(t.score, 3),
            "Bucket": t.overall_status_label.replace("_", " "),
            "Inc met": f"{t.n_inclusion_met}/{t.n_inclusion_total}",
            "Exc viol": f"{t.n_exclusion_violated}/{t.n_exclusion_total}",
            "NEI": t.n_not_enough_info,
            "Blockers": len(t.critical_blockers),
            "Phase": t.phase or "",
            "Status": t.overall_status or "",
        })
    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score", min_value=0.0, max_value=1.0, format="%.3f"
            ),
            "NCT": st.column_config.LinkColumn(
                "NCT",
                help="Click to open on ClinicalTrials.gov",
                display_text=r"(NCT\d+)",
                # Build URL using NCTId pattern
            ),
        },
    )

# ----- Dossiers -------------------------------------------------------------------------

st.markdown('<div class="section-h">📄 Pre-screening dossiers</div>', unsafe_allow_html=True)

# Top-level summary of all open clinical questions across the top dossiers — this is
# what a clinician should answer to lift the most "not_enough_info" gates.
if dossiers:
    all_questions = []
    for d in dossiers:
        for q in (d.questions_for_physician or []):
            all_questions.append({"trial": d.id, "question": q})

    if all_questions:
        with st.expander(
            f"❓ Open clinical questions ({len(all_questions)}) — answer to refine eligibility",
            expanded=True,
        ):
            st.caption(
                "These questions resolve the *critical* and *important* "
                "**not_enough_info** criteria across the top trials. Answer the ones you "
                "can; click **🔁 Re-run with answers** to feed them back into the agent."
            )

            with st.form("clinical_answers_form", clear_on_submit=False):
                answers = []
                for i, item in enumerate(all_questions):
                    st.markdown(
                        f"**Q{i+1}.** ({item['trial']})  &nbsp; {item['question']}",
                        unsafe_allow_html=True,
                    )
                    a = st.text_input(
                        f"Answer Q{i+1}",
                        key=f"answer_{i}",
                        label_visibility="collapsed",
                        placeholder="Your clinical answer (leave blank if unknown)…",
                    )
                    answers.append(a)
                    st.markdown("")

                col_s1, col_s2 = st.columns([1, 1])
                with col_s1:
                    save_only = st.form_submit_button(
                        "💾 Save answers",
                        use_container_width=True,
                    )
                with col_s2:
                    rerun_with_answers = st.form_submit_button(
                        "🔁 Re-run with answers",
                        type="primary",
                        use_container_width=True,
                    )

                if save_only or rerun_with_answers:
                    answered = [
                        (item, a) for item, a in zip(all_questions, answers) if a.strip()
                    ]
                    if not answered:
                        st.warning("No answers filled in.")
                    else:
                        # Build a Q&A block and append to the patient text in session state.
                        qa_block = "\n\nADDITIONAL CLINICAL DATA (from physician answers):\n"
                        for item, a in answered:
                            qa_block += f"- Q: {item['question']}\n  A: {a.strip()}\n"

                        # Append once per session: avoid stacking the same block twice.
                        cur_text = st.session_state.get("pt_text", patient_text)
                        if "ADDITIONAL CLINICAL DATA" in cur_text:
                            # Replace the previous block (keep only the latest answers)
                            cur_text = cur_text.split("\n\nADDITIONAL CLINICAL DATA")[0]
                        st.session_state["pt_text"] = cur_text + qa_block
                        st.success(
                            f"✓ {len(answered)} answer(s) appended to the patient profile."
                        )
                        if rerun_with_answers:
                            st.session_state["auto_run"] = True
                            st.info("Re-running the agent with the enriched profile...")
                            st.rerun()
                        else:
                            st.caption(
                                "Profile enriched. Click **▶ Run agent** in the sidebar "
                                "to evaluate with the new info."
                            )

if not dossiers:
    st.info("No dossiers generated.")
else:
    for d in dossiers:
        title_truncated = (d.title or "")[:90]
        n_questions = len(d.questions_for_physician or [])
        n_blockers = len(d.critical_blockers or [])
        bucket_label = d.overall_status_label.replace("_", " ")
        header_plain = (
            f"  {d.id}  — {title_truncated}   ·   "
            f"{bucket_label} · score {d.score:.3f}"
            f"   ·   ❓ {n_questions} questions · 🚨 {n_blockers} blockers"
        )
        with st.expander(header_plain):
            # Header inside the expander (rich markdown)
            st.markdown(
                f"**{d.id}** — {title_truncated}  "
                f"&nbsp;&nbsp;{bucket_pill(d.overall_status_label)}  "
                f"&nbsp;`score: {d.score:.3f}`",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"[Open on ClinicalTrials.gov ↗](https://clinicaltrials.gov/study/{d.id})"
            )
            st.markdown("")

            tab_summary, tab_criteria, tab_questions = st.tabs([
                "📋 Summary",
                f"🔬 Criteria ({len(d.criteria_table)})",
                f"❓ Questions ({n_questions})",
            ])

            with tab_summary:
                colA, colB = st.columns([2, 1])
                with colA:
                    st.markdown("**Clinical summary**")
                    st.write(d.summary)
                    if d.critical_blockers:
                        st.markdown("**🚨 Critical blockers**")
                        for b in d.critical_blockers:
                            st.markdown(f"- {b}")
                with colB:
                    st.markdown('<div class="dossier-meta">', unsafe_allow_html=True)
                    st.markdown("**📊 Metadata**")
                    st.markdown(f"- **Phase**: `{d.phase or 'NA'}`")
                    st.markdown(f"- **Recruitment**: `{d.recruitment_status or 'unknown'}`")
                    st.markdown(f"- **Inclusion met**: see Criteria tab")
                    if d.attention_flags:
                        st.markdown("**🚩 Flags**")
                        for f in d.attention_flags:
                            st.markdown(f"- {f}")
                    st.markdown('</div>', unsafe_allow_html=True)

            with tab_criteria:
                crit_rows = []
                for c in d.criteria_table:
                    crit_rows.append({
                        "": f"{status_emoji(c.status)} {criticality_emoji(c.criticality)}",
                        "Type": c.type,
                        "Status": c.status,
                        "Criticality": c.criticality,
                        "Criterion": (c.criterion_text or "")[:160],
                        "Evidence": (c.evidence or "")[:120],
                        "Reasoning": (c.reasoning or "")[:120],
                    })
                st.dataframe(crit_rows, use_container_width=True, hide_index=True)
                st.caption(
                    "Legend: ✅ met &nbsp;·&nbsp; ❌ not_met &nbsp;·&nbsp; ❔ not_enough_info "
                    "&nbsp; | &nbsp; 🔴 critical &nbsp;·&nbsp; 🟡 important &nbsp;·&nbsp; ⚪ minor"
                )

            with tab_questions:
                if d.questions_for_physician:
                    st.markdown(
                        f"**{n_questions} clinical questions to resolve before final eligibility decision:**"
                    )
                    for q in d.questions_for_physician:
                        st.markdown(f"- {q}")
                    st.caption(
                        "These questions target the *critical* and *important* criteria "
                        "where the patient's record was insufficient. Minor questions "
                        "(consent, contraception, COVID test) are filtered out."
                    )
                else:
                    st.success("No critical/important questions pending — all decisive criteria evaluable from the record.")
