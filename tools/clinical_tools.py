"""
Mock clinical tools that the agent calls during its reasoning loop.

Each tool:
- Has a realistic interface (what a real tool would look like)
- Implements retry logic (1 retry on failure)
- Can simulate transient failures for robustness testing
- Returns a structured dict result or raises a descriptive exception
"""
import time
import random
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Known drug interactions (simplified, for demo purposes)
# In production this would call a real drug database API (e.g., RxNorm, Epocrates)
# ---------------------------------------------------------------------------
KNOWN_INTERACTIONS: Dict[str, List[str]] = {
    "warfarin": ["aspirin", "ibuprofen", "naproxen", "ciprofloxacin", "amiodarone"],
    "metformin": ["alcohol", "contrast dye"],
    "lisinopril": ["potassium", "spironolactone"],
    "digoxin": ["amiodarone", "clarithromycin", "verapamil"],
    "clopidogrel": ["omeprazole", "pantoprazole"],
    "simvastatin": ["amiodarone", "clarithromycin", "erythromycin"],
    "metronidazole": ["alcohol", "warfarin"],
    "fluconazole": ["warfarin", "simvastatin"],
}

# High-severity drug pairs (require immediate escalation)
# NOTE: Pairs are stored as SORTED tuples (alphabetical) to match the lookup logic
HIGH_SEVERITY_PAIRS = {
    tuple(sorted(["warfarin", "amiodarone"])),
    tuple(sorted(["digoxin", "amiodarone"])),
    tuple(sorted(["warfarin", "ciprofloxacin"])),
}


def drug_interaction_check(medications: List[str], max_retries: int = 2) -> Dict[str, Any]:
    """
    Check a list of medication names for known drug interactions.

    Args:
        medications: List of medication names (lowercase preferred)
        max_retries: Number of retry attempts on transient failure

    Returns:
        {
            "status": "ok" | "interactions_found",
            "interactions": [{"drug1": ..., "drug2": ..., "severity": ..., "note": ...}],
            "high_severity_count": int,
            "checked": [list of drugs checked]
        }

    Raises:
        RuntimeError: If the tool fails after all retries
    """
    attempt = 0
    last_error = None

    while attempt < max_retries:
        try:
            # Simulate occasional transient API failure (10% chance)
            if random.random() < 0.10 and attempt == 0:
                raise ConnectionError("Drug database API timeout (simulated)")

            normalized = [m.strip().lower() for m in medications if m and m != "MISSING"]
            interactions = []

            for i, med_a in enumerate(normalized):
                for med_b in normalized[i + 1:]:
                    # Check both directions
                    interacts = (
                        med_b in KNOWN_INTERACTIONS.get(med_a, []) or
                        med_a in KNOWN_INTERACTIONS.get(med_b, [])
                    )
                    if interacts:
                        pair = tuple(sorted([med_a, med_b]))
                        severity = "HIGH" if pair in HIGH_SEVERITY_PAIRS else "MODERATE"
                        interactions.append({
                            "drug1": med_a,
                            "drug2": med_b,
                            "severity": severity,
                            "note": f"Known interaction between {med_a} and {med_b}. Clinician review required."
                        })

            return {
                "status": "interactions_found" if interactions else "ok",
                "interactions": interactions,
                "high_severity_count": sum(1 for i in interactions if i["severity"] == "HIGH"),
                "checked": normalized,
                "tool": "drug_interaction_check",
                "retries_used": attempt
            }

        except ConnectionError as e:
            last_error = str(e)
            attempt += 1
            print(f"  [TOOL] drug_interaction_check failed (attempt {attempt}): {e}. Retrying...")
            time.sleep(1)
        except Exception as e:
            last_error = str(e)
            attempt += 1
            print(f"  [TOOL] drug_interaction_check unexpected error (attempt {attempt}): {e}")
            time.sleep(1)

    raise RuntimeError(
        f"drug_interaction_check failed after {max_retries} attempts. Last error: {last_error}"
    )


def escalate_to_clinician(flag: str, severity: str = "MODERATE",
                           patient_id: str = "UNKNOWN", max_retries: int = 2) -> Dict[str, Any]:
    """
    Escalate a safety concern to the reviewing clinician.
    In production, this would send a notification via EHR system or paging.

    Args:
        flag: Description of the concern to escalate
        severity: "LOW" | "MODERATE" | "HIGH" | "CRITICAL"
        patient_id: Patient identifier for tracking
        max_retries: Retry count

    Returns:
        {
            "status": "escalated",
            "ticket_id": str,
            "severity": str,
            "message": str
        }
    """
    attempt = 0
    last_error = None

    while attempt < max_retries:
        try:
            # Simulate occasional failure
            if random.random() < 0.05 and attempt == 0:
                raise ConnectionError("EHR notification system unreachable (simulated)")

            ticket_id = f"ESC-{patient_id[:6].upper()}-{int(time.time()) % 100000}"

            return {
                "status": "escalated",
                "ticket_id": ticket_id,
                "severity": severity,
                "patient_id": patient_id,
                "flag": flag,
                "message": f"⚠️ [{severity}] Clinician review required: {flag}",
                "tool": "escalate_to_clinician",
                "retries_used": attempt
            }

        except ConnectionError as e:
            last_error = str(e)
            attempt += 1
            print(f"  [TOOL] escalate_to_clinician failed (attempt {attempt}): {e}. Retrying...")
            time.sleep(0.5)

    # Even if escalation tool fails, we don't lose the flag -- we log it locally
    print(f"  [TOOL] WARNING: escalation tool failed. Flag logged locally: {flag}")
    return {
        "status": "escalation_tool_failed_flag_logged_locally",
        "severity": severity,
        "flag": flag,
        "message": f"⚠️ [{severity}] FLAG (escalation tool unavailable): {flag}",
        "tool": "escalate_to_clinician",
        "error": last_error
    }


def lookup_icd_code(diagnosis: str, max_retries: int = 2) -> Dict[str, Any]:
    """
    Look up the ICD-10 code for a diagnosis.
    In production, this would call the CMS ICD-10 API.

    Returns: {"code": "I21.9", "description": "...", "status": "found" | "not_found"}
    """
    # Simplified local lookup table
    ICD_MAP = {
        "myocardial infarction": ("I21.9", "Acute myocardial infarction, unspecified"),
        "ami": ("I21.9", "Acute myocardial infarction, unspecified"),
        "stemi": ("I21.3", "ST elevation myocardial infarction of unspecified site"),
        "nstemi": ("I21.4", "Non-ST elevation myocardial infarction"),
        "heart failure": ("I50.9", "Heart failure, unspecified"),
        "pneumonia": ("J18.9", "Pneumonia, unspecified organism"),
        "sepsis": ("A41.9", "Sepsis, unspecified organism"),
        "diabetes": ("E11.9", "Type 2 diabetes mellitus without complications"),
        "hypertension": ("I10", "Essential (primary) hypertension"),
        "atrial fibrillation": ("I48.91", "Unspecified atrial fibrillation"),
        "copd": ("J44.1", "COPD with acute exacerbation"),
        "stroke": ("I63.9", "Cerebral infarction, unspecified"),
        "ckd": ("N18.9", "Chronic kidney disease, unspecified"),
    }

    attempt = 0
    while attempt < max_retries:
        try:
            diag_lower = diagnosis.lower().strip()
            for key, (code, desc) in ICD_MAP.items():
                if key in diag_lower:
                    return {"status": "found", "code": code, "description": desc,
                            "query": diagnosis, "tool": "lookup_icd_code"}
            return {"status": "not_found", "code": None, "description": None,
                    "query": diagnosis, "tool": "lookup_icd_code"}
        except Exception as e:
            attempt += 1
            time.sleep(0.5)

    return {"status": "error", "code": None, "query": diagnosis, "tool": "lookup_icd_code"}
