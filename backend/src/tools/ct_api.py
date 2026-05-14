"""ClinicalTrials.gov v2 API client.

- Multi-query retrieval with dedupe
- Pulls the fields we need for scoring (phase, status, age, sex, interventions)
- Deterministic prefilter by age/sex BEFORE LLM evaluation
"""
import os
import re
import time
import requests
from typing import List, Dict, Optional, Iterable

# Set CT_API_INCLUDE_ALL_STATUSES=1 for TREC-style evaluation, where the qrels
# universe includes COMPLETED / TERMINATED / etc. By default we filter to
# recruitment-eligible trials (production behavior).
INCLUDE_ALL_STATUSES = os.getenv("CT_API_INCLUDE_ALL_STATUSES", "").strip() in {"1", "true", "yes"}

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"

# Fields we ask the API for. Names follow the v2 field schema.
FIELDS = [
    "NCTId",
    "BriefTitle",
    "OfficialTitle",
    "EligibilityCriteria",
    "MinimumAge",
    "MaximumAge",
    "Sex",
    "Phase",
    "OverallStatus",
    "StudyType",
    "Condition",
    "InterventionName",
    "InterventionType",
    "BriefSummary",
    "LocationCountry",
]


def _flatten_study(study: dict) -> dict:
    """Take the nested v2 response and produce a flat dict we can reason about."""
    protocol = study.get("protocolSection", {})
    ident = protocol.get("identificationModule", {})
    elig = protocol.get("eligibilityModule", {})
    design = protocol.get("designModule", {})
    status = protocol.get("statusModule", {})
    desc = protocol.get("descriptionModule", {})
    cond_mod = protocol.get("conditionsModule", {})
    arms = protocol.get("armsInterventionsModule", {})
    contacts = protocol.get("contactsLocationsModule", {})

    interventions = arms.get("interventions", []) or []
    locations = contacts.get("locations", []) or []
    countries = sorted({loc.get("country") for loc in locations if loc.get("country")})

    return {
        "id": ident.get("nctId", "UNKNOWN"),
        "title": ident.get("briefTitle", "") or ident.get("officialTitle", ""),
        "criteria": elig.get("eligibilityCriteria", "") or "",
        "min_age": elig.get("minimumAge"),
        "max_age": elig.get("maximumAge"),
        "sex": elig.get("sex"),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "phase": ", ".join(design.get("phases", []) or []) or None,
        "study_type": design.get("studyType"),
        "overall_status": status.get("overallStatus"),
        "brief_summary": desc.get("briefSummary", ""),
        "conditions": cond_mod.get("conditions", []) or [],
        "interventions": [
            {"name": i.get("name"), "type": i.get("type")} for i in interventions
        ],
        "countries": countries,
    }


def _fetch_one_query(
    condition: str,
    page_size: int = 25,
    statuses: Optional[List[str]] = None,
    extra_term: Optional[str] = None,
    mode: str = "cond",
) -> List[dict]:
    """One API call. Returns flattened studies.

    mode='cond' (default) uses `query.cond` — strict filter on the Conditions field.
    mode='term'           uses `query.term` — full-text search across all fields
                          (title, summary, criteria...). Captures trials that mention
                          the condition but are indexed under a different name.
    """
    params = {
        "pageSize": page_size,
        "format": "json",
    }
    if mode == "term":
        # OR semantics: condition AND extra_term combined into a single term query
        combined = condition if not extra_term else f"{condition} AND {extra_term}"
        params["query.term"] = combined
    else:  # mode == "cond"
        params["query.cond"] = condition
        if extra_term:
            params["query.term"] = extra_term
    if statuses:
        params["filter.overallStatus"] = ",".join(statuses)

    try:
        resp = requests.get(BASE_URL, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except requests.exceptions.RequestException as e:
        print(f"   ! ClinicalTrials API error ({mode}) for '{condition}': {e}")
        return []

    return [_flatten_study(s) for s in data.get("studies", [])]


def search_clinical_trials(
    queries: Iterable[str],
    max_per_query: int = 25,
    total_cap: int = 30,
    statuses: Optional[List[str]] = None,
    extra_terms: Optional[List[str]] = None,
) -> List[dict]:
    """Multi-query retrieval with dedupe by NCTId.

    `queries` is a list of condition queries (the planner produces these).
    `extra_terms` is an optional parallel list of free-text terms (e.g. interventions)
    that get ANDed with each query.
    """
    if isinstance(queries, str):
        queries = [queries]
    queries = [q for q in queries if q and q.strip()]

    if statuses is None:
        if INCLUDE_ALL_STATUSES:
            statuses = []  # no status filter — match TREC qrels universe
        else:
            # Default: prefer RECRUITING but also accept not-yet-recruiting (still useful for matching)
            statuses = ["RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"]

    seen: Dict[str, dict] = {}
    extra_terms = extra_terms or [None] * len(queries)
    if len(extra_terms) < len(queries):
        extra_terms = extra_terms + [None] * (len(queries) - len(extra_terms))

    # Two-pass retrieval per query: (1) strict cond, (2) loose term.
    # Pass 2 catches trials indexed under a related/broader term that the strict
    # `query.cond` filter misses (this is the #1 reason for low Recall@20 on
    # TREC: most relevant trials are tagged with broader MeSH terms than the
    # patient's specific diagnosis).
    for q, term in zip(queries, extra_terms):
        if len(seen) >= total_cap:
            break
        # Pass 1 — strict condition filter
        results = _fetch_one_query(q, page_size=max_per_query, statuses=statuses, extra_term=term, mode="cond")
        for r in results:
            if r["id"] not in seen and r["criteria"]:
                seen[r["id"]] = r
                if len(seen) >= total_cap:
                    break
        # Pass 2 — full-text term search for the same condition
        if len(seen) < total_cap:
            results = _fetch_one_query(q, page_size=max_per_query, statuses=statuses, extra_term=term, mode="term")
            for r in results:
                if r["id"] not in seen and r["criteria"]:
                    seen[r["id"]] = r
                    if len(seen) >= total_cap:
                        break
        time.sleep(0.1)  # polite

    # If the recruiting-only filter starves us, retry once with ALL statuses
    if len(seen) < 5 and statuses != []:
        print("   ! Few trials with recruiting-only filter, retrying without status filter...")
        for q, term in zip(queries, extra_terms):
            if len(seen) >= total_cap:
                break
            results = _fetch_one_query(q, page_size=max_per_query, statuses=None, extra_term=term)
            for r in results:
                if r["id"] not in seen and r["criteria"]:
                    seen[r["id"]] = r
                    if len(seen) >= total_cap:
                        break
            time.sleep(0.1)

    return list(seen.values())


# -----------------------------------------------------------------------------
# AGE PARSING + PREFILTER
# -----------------------------------------------------------------------------

_AGE_RE = re.compile(r"(\d+)\s*(years?|months?|weeks?|days?)", re.IGNORECASE)


def _parse_age_to_years(value: Optional[str]) -> Optional[float]:
    """ClinicalTrials returns strings like '18 Years', '6 Months', 'N/A'."""
    if not value or value.strip().upper() in {"N/A", "NA", ""}:
        return None
    m = _AGE_RE.search(value)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("year"):
        return n
    if unit.startswith("month"):
        return n / 12.0
    if unit.startswith("week"):
        return n / 52.0
    if unit.startswith("day"):
        return n / 365.0
    return None


def trial_demographic_fits(trial: dict, patient_age: Optional[int], patient_sex: Optional[str]) -> Optional[str]:
    """Returns None if the trial fits, otherwise a reason string for filtering out.

    Conservative: we only drop trials when we KNOW they exclude the patient.
    """
    if patient_age is not None:
        min_a = _parse_age_to_years(trial.get("min_age"))
        max_a = _parse_age_to_years(trial.get("max_age"))
        if min_a is not None and patient_age < min_a:
            return f"patient age {patient_age} < min {min_a}"
        if max_a is not None and patient_age > max_a:
            return f"patient age {patient_age} > max {max_a}"

    if patient_sex and patient_sex.lower() in {"male", "female"}:
        trial_sex = (trial.get("sex") or "ALL").upper()
        if trial_sex in {"MALE", "FEMALE"} and trial_sex != patient_sex.upper():
            return f"trial sex={trial_sex} but patient is {patient_sex}"

    return None


def prefilter_trials(trials: List[dict], age: Optional[int], sex: Optional[str]) -> List[dict]:
    """Drop trials clearly incompatible with patient demographics. Saves LLM tokens."""
    kept = []
    for t in trials:
        reason = trial_demographic_fits(t, age, sex)
        if reason is None:
            kept.append(t)
    return kept


# -----------------------------------------------------------------------------
# CRITERIA SPLITTING
# -----------------------------------------------------------------------------

_INCL_HEADER = re.compile(r"inclusion\s+criteria\s*[:.\-]?", re.IGNORECASE)
_EXCL_HEADER = re.compile(r"exclusion\s+criteria\s*[:.\-]?", re.IGNORECASE)
# Bullet / numbered list item starts
_ITEM_SPLIT = re.compile(r"(?:\n|^)\s*(?:[-•*•]|\d+\.|\d+\)|[a-z]\.|[a-z]\))\s+", re.IGNORECASE)


def split_eligibility(text: str, max_items: int = 30) -> Dict[str, List[str]]:
    """Naive but robust split of an eligibility blob into inclusion / exclusion lists.

    The LLM gets both sections separately so its job is easier and Micro-F1 improves.
    """
    if not text:
        return {"inclusion": [], "exclusion": []}

    # Try to split by sections
    incl_match = _INCL_HEADER.search(text)
    excl_match = _EXCL_HEADER.search(text)

    if incl_match and excl_match:
        if incl_match.start() < excl_match.start():
            incl_text = text[incl_match.end():excl_match.start()]
            excl_text = text[excl_match.end():]
        else:
            excl_text = text[excl_match.end():incl_match.start()]
            incl_text = text[incl_match.end():]
    elif incl_match:
        incl_text = text[incl_match.end():]
        excl_text = ""
    elif excl_match:
        incl_text = text[:excl_match.start()]
        excl_text = text[excl_match.end():]
    else:
        # No headers — treat whole thing as inclusion
        incl_text = text
        excl_text = ""

    def _items(blob: str) -> List[str]:
        if not blob.strip():
            return []
        parts = _ITEM_SPLIT.split(blob)
        items = [p.strip().rstrip(";.,") for p in parts if p and len(p.strip()) > 5]
        # Dedup and cap
        seen = set()
        uniq = []
        for it in items:
            key = it.lower()[:120]
            if key not in seen:
                seen.add(key)
                uniq.append(it)
        return uniq[:max_items]

    return {"inclusion": _items(incl_text), "exclusion": _items(excl_text)}


# --- TEST ---
if __name__ == "__main__":
    trials = search_clinical_trials(["Glioblastoma"], max_per_query=5, total_cap=5)
    print(f"Got {len(trials)} trials")
    for t in trials[:2]:
        print(f"\n{t['id']}  phase={t['phase']}  status={t['overall_status']}  min={t['min_age']} max={t['max_age']} sex={t['sex']}")
        parts = split_eligibility(t["criteria"])
        print(f"  inclusion: {len(parts['inclusion'])}, exclusion: {len(parts['exclusion'])}")
        if parts["inclusion"]:
            print(f"  first inc: {parts['inclusion'][0][:100]}")
