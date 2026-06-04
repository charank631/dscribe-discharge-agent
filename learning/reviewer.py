"""
Simulated Doctor Reviewer -- Part 2 of the assignment.

This module simulates a clinician who applies consistent editing policies
to agent-generated discharge summary drafts, producing (draft, edited) pairs
for the learning loop.

Design:
- The doctor has a "hidden" policy (the agent cannot see it directly)
- The policy applies consistent, clinically-motivated corrections
- Different policy "personalities" let us test different scenarios
"""

import difflib
import json
import copy
from typing import Dict, List, Tuple
from agent.state import DischargeSummary, Medication


# ---------------------------------------------------------------------------
# Hidden editing policies (the "ground truth" the doctor applies)
# ---------------------------------------------------------------------------

# What the doctor would correct if found in the draft:
EDITING_POLICIES = {
    "strict_cardiology": {
        # Diagnosis specificity: vague -> specific
        "diagnosis_corrections": {
            "gastroenteritis": "Acute Gastroenteritis with Severe Dehydration",
            "dehydration": "Acute Gastroenteritis with Severe Dehydration",
            "urinary tract infection": "Urinary Tract Infection (Escherichia coli)",
            "uti": "Urinary Tract Infection (Escherichia coli)",
        },
        # Always add these allergies if truly missing
        "standard_allergy_check": True,
        # Expected follow-up template for gastroenteritis
        "follow_up_template": (
            "Gastroenterology follow-up in 1 week. Check serum electrolytes. "
            "Primary care in 3-5 days. Return to ED if fever, severe abdominal pain, or inability to tolerate fluids."
        ),
        # Pending result: always flag stool culture if not mentioned
        "always_pending": ["Stool culture and sensitivity", "Urine culture (final report)"],
    },
    "general_medicine": {
        "diagnosis_corrections": {
            "infection": "Sepsis (source: specify) -- SIRS criteria met",
            "low blood sugar": "Hypoglycemia -- secondary to insulin dosing",
        },
        "standard_allergy_check": False,
        "follow_up_template": "Primary care follow-up in 1 week. Labs in 2 weeks.",
        "always_pending": [],
    }
}


class SimulatedDoctor:
    """
    A stand-in clinician that applies consistent editing policies to drafts.

    The doctor's policy is "hidden" from the agent -- the agent must learn
    to reduce edit distance by improving its extractions.
    """

    def __init__(self, policy_name: str = "strict_cardiology"):
        if policy_name not in EDITING_POLICIES:
            raise ValueError(f"Unknown policy: {policy_name}. "
                             f"Choose from {list(EDITING_POLICIES.keys())}")
        self.policy_name = policy_name
        self.policy = EDITING_POLICIES[policy_name]

    def review_draft(self, draft: DischargeSummary) -> DischargeSummary:
        """
        Apply the editing policy to a draft.
        Returns a corrected DischargeSummary.

        This represents what a real doctor would change.
        """
        # Deep copy -- don't mutate the original
        corrected = draft.model_copy(deep=True)

        # 1. Correct vague diagnoses
        for vague, specific in self.policy["diagnosis_corrections"].items():
            if vague.lower() in corrected.principal_diagnosis.lower():
                corrected.principal_diagnosis = specific

        # 2. Add standard follow-up if missing or too brief
        if corrected.follow_up_instructions in ("MISSING", "", None) or len(corrected.follow_up_instructions) < 50:
            corrected.follow_up_instructions = self.policy["follow_up_template"]

        # 3. Add pending results the doctor always checks
        for pending_item in self.policy.get("always_pending", []):
            if pending_item not in corrected.pending_results:
                corrected.pending_results.append(pending_item)

        # 4. Fix discharge condition if missing
        if corrected.discharge_condition in ("MISSING", "", None):
            corrected.discharge_condition = "Stable -- condition at discharge: see notes"

        # 5. Fix "NONE DOCUMENTED" allergies (doctor verifies with patient)
        if self.policy.get("standard_allergy_check") and \
                corrected.allergies == ["NONE DOCUMENTED"]:
            # In our simulated world, the patient has no known drug allergies (NKDA)
            corrected.allergies = ["NKDA (No Known Drug Allergies) -- verified by clinician"]

        # 6. Remove agent-generated safety flags (doctor resolved them)
        # In a real system, doctor would explicitly address each flag
        resolved_flags = []
        for flag in corrected.clinician_flags:
            if "VERIFY: Allergies" in flag and corrected.allergies != ["NONE DOCUMENTED"]:
                continue  # Resolved
            resolved_flags.append(flag)
        corrected.clinician_flags = resolved_flags

        return corrected

    def get_edit_summary(self, draft: DischargeSummary,
                          corrected: DischargeSummary) -> Dict:
        """
        Summarize what the doctor changed -- useful for Part 2 analysis.
        """
        edits = {}
        fields = ["principal_diagnosis", "follow_up_instructions",
                  "discharge_condition", "allergies", "pending_results"]

        for field in fields:
            draft_val = str(getattr(draft, field, ""))
            corrected_val = str(getattr(corrected, field, ""))
            if draft_val != corrected_val:
                edits[field] = {
                    "before": draft_val[:200],
                    "after": corrected_val[:200]
                }
        return edits


# ---------------------------------------------------------------------------
# Edit distance metric
# ---------------------------------------------------------------------------

def calculate_edit_distance(draft: DischargeSummary, edited: DischargeSummary) -> float:
    """
    Normalized edit distance (similarity ratio) between draft and edited summary.

    Range: 0.0 (completely different) to 1.0 (identical = no edits needed).
    Higher = closer to what the doctor wants = less edit burden.

    Uses character-level SequenceMatcher on the JSON representation.
    """
    # Pydantic v2 compatible
    draft_text = draft.model_dump_json()
    edited_text = edited.model_dump_json()
    return difflib.SequenceMatcher(None, draft_text, edited_text).ratio()


def calculate_section_accuracy(draft: DischargeSummary,
                                edited: DischargeSummary) -> Dict[str, float]:
    """
    Per-section accuracy: 1.0 = exact match, 0.0 = completely different.
    """
    fields = [
        "patient_name", "admission_date", "discharge_date",
        "principal_diagnosis", "hospital_course", "discharge_condition",
        "follow_up_instructions"
    ]
    scores = {}
    for field in fields:
        dv = str(getattr(draft, field, "") or "")
        ev = str(getattr(edited, field, "") or "")
        scores[field] = difflib.SequenceMatcher(None, dv, ev).ratio()
    return scores
