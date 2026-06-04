"""
Output Formatter -- generates a rich, structured discharge summary Markdown.

All MISSING fields are explicitly marked. All flags are prominently shown.
The output is clearly labeled as a DRAFT FOR CLINICIAN REVIEW.
"""

import json
from datetime import datetime
from typing import List, Dict, Any
from agent.state import DischargeSummary, AgentState


def format_discharge_summary(state: AgentState) -> str:
    """
    Generate a complete, formatted discharge summary as Markdown.

    Returns:
        A Markdown string ready to be saved as .md or displayed.
    """
    s: DischargeSummary = state["summary"]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    def val(v, default="⚠️ **MISSING -- Clinician must complete**"):
        """Format a value, highlighting missing ones."""
        if v in (None, "", "MISSING"):
            return default
        return str(v)

    def section(title: str, content: str) -> str:
        return f"\n## {title}\n\n{content}\n"

    def bullet_list(items: List[str], missing_msg: str = "⚠️ **MISSING**") -> str:
        if not items:
            return missing_msg
        return "\n".join(f"- {item}" for item in items)

    # ---- Build document ----
    doc = []

    # Header
    doc.append(f"""# DISCHARGE SUMMARY DRAFT
> ⚠️ **THIS IS AN AI-GENERATED DRAFT FOR CLINICIAN REVIEW ONLY.**
> It must not be used as a final clinical document without physician review and sign-off.
> All flagged items require clinician attention before finalization.

**Generated:** {now}
**Agent Iterations:** {state.get('iteration', '?')}
**Pages Processed:** {sorted(s.pages_processed)}
**Status:** DRAFT -- PENDING CLINICIAN REVIEW
""")

    # Clinician Flags Banner (most important -- show first)
    all_flags = s.clinician_flags + s.escalation_alerts
    if all_flags:
        doc.append("---\n## 🚨 CLINICIAN REVIEW REQUIRED\n")
        doc.append("> The following items were flagged by the agent and require clinician attention:\n")
        for flag in all_flags:
            doc.append(f"> {flag}\n")
        doc.append("\n---\n")

    # Conflicts
    if s.conflicts:
        doc.append("\n## ⚡ CONFLICTING INFORMATION DETECTED\n")
        doc.append("> The following conflicts were found between source documents.\n")
        doc.append("> **Clinician must review original notes and resolve:**\n\n")
        for conflict in s.conflicts:
            doc.append(f"- 🔴 {conflict}\n")
        doc.append("\n---\n")

    # Patient Demographics
    demographics = f"""| Field | Value |
|-------|-------|
| **Patient Name** | {val(s.patient_name)} |
| **Patient ID** | {val(s.patient_id)} |
| **Age** | {val(s.age)} |
| **Gender** | {val(s.gender)} |
| **Date of Birth** | {val(s.dob)} |
| **Admission Date** | {val(s.admission_date)} |
| **Discharge Date** | {val(s.discharge_date)} |"""
    doc.append(section("Patient Demographics", demographics))

    # Diagnoses
    secondary = bullet_list(s.secondary_diagnoses, "None documented")
    diagnoses = f"""**Principal Diagnosis:** {val(s.principal_diagnosis)}

**Secondary Diagnoses:**
{secondary}"""
    doc.append(section("Diagnoses", diagnoses))

    # Hospital Course
    doc.append(section("Hospital Course", val(s.hospital_course)))

    # Procedures
    procedures = bullet_list(s.procedures, "None documented")
    doc.append(section("Procedures", procedures))

    # Allergies
    allergies_text = bullet_list(
        s.allergies,
        "⚠️ **NONE DOCUMENTED -- verify with patient/family**"
    )
    doc.append(section("Allergies", allergies_text))

    # Medications
    doc.append("\n## Medications\n")

    # Admission meds
    if s.medications.admission_meds:
        doc.append("### Admission Medications\n")
        doc.append("| Medication | Dose | Frequency | Route | Source |\n")
        doc.append("|------------|------|-----------|-------|--------|\n")
        for m in s.medications.admission_meds:
            doc.append(
                f"| {m.name} | {m.dosage or 'N/A'} | {m.frequency or 'N/A'} "
                f"| {m.route or 'N/A'} | {m.source} |\n"
            )
    else:
        doc.append("### Admission Medications\n⚠️ **MISSING -- No admission medications found**\n")

    # Discharge meds
    if s.medications.discharge_meds:
        doc.append("\n### Discharge Medications\n")
        doc.append("| Medication | Dose | Frequency | Route | Source |\n")
        doc.append("|------------|------|-----------|-------|--------|\n")
        for m in s.medications.discharge_meds:
            doc.append(
                f"| {m.name} | {m.dosage or 'N/A'} | {m.frequency or 'N/A'} "
                f"| {m.route or 'N/A'} | {m.source} |\n"
            )
    else:
        doc.append("\n### Discharge Medications\n⚠️ **MISSING -- No discharge medications found**\n")

    # Reconciliation changes
    if s.medications.changes:
        doc.append("\n### Medication Changes (Reconciliation)\n")
        doc.append("| Medication | Change | Admission | Discharge | Reason | Flag |\n")
        doc.append("|------------|--------|-----------|-----------|--------|------|\n")
        for chg in s.medications.changes:
            flag_icon = "⚠️" if chg.flagged else "✅"
            doc.append(
                f"| {chg.medication} | **{chg.change_type}** "
                f"| {chg.admission_details or '--'} "
                f"| {chg.discharge_details or '--'} "
                f"| {chg.reason or '--'} "
                f"| {flag_icon} {chg.flag_reason or ''} |\n"
            )

    # Drug interaction alerts
    if s.medications.drug_interaction_alerts:
        doc.append("\n### ⚠️ Drug Interaction Alerts\n")
        for alert in s.medications.drug_interaction_alerts:
            doc.append(f"- 🔴 {alert}\n")

    # Reconciliation flags
    if s.medications.reconciliation_flags:
        doc.append("\n### Reconciliation Flags\n")
        for flag in s.medications.reconciliation_flags:
            doc.append(f"- {flag}\n")

    # Discharge Condition
    doc.append(section("Discharge Condition", val(s.discharge_condition)))

    # Follow-up
    doc.append(section("Follow-up Instructions", val(s.follow_up_instructions)))

    # Pending Results
    if s.pending_results:
        pending = bullet_list(s.pending_results)
        doc.append(section("Pending Results", f"⚠️ **The following results were pending at discharge:**\n\n{pending}"))
    else:
        doc.append(section("Pending Results", "None documented as pending"))

    # Summary footer
    doc.append(f"""
---
## Summary of Flags

| Category | Count |
|----------|-------|
| Missing fields | {sum(1 for f in s.clinician_flags if 'MISSING' in f)} |
| Conflicts | {len(s.conflicts)} |
| Medication flags | {len(s.medications.reconciliation_flags)} |
| Drug interactions | {len(s.medications.drug_interaction_alerts)} |
| Escalations | {len(s.escalation_alerts)} |

---
*Discharge Summary Agent v1.0 -- Synthetic data only -- NOT for clinical use*
""")

    return "".join(doc)


def format_trace(logs: List[Dict[str, Any]]) -> str:
    """
    Format the agent step trace as readable Markdown.
    """
    lines = ["# Agent Step Trace\n\n"]
    lines.append("> This is the full reasoning trace of the discharge summary agent.\n\n")

    for i, log in enumerate(logs, 1):
        step = log.get("step", "Unknown")
        iteration = log.get("iteration", "")
        iter_label = f" (Iteration {iteration})" if iteration else ""

        lines.append(f"## Step {i}: {step}{iter_label}\n\n")
        lines.append(f"**Reasoning:** {log.get('reasoning', 'N/A')}\n\n")
        lines.append(f"**Action:** {log.get('action', 'N/A')}\n\n")

        if "inputs" in log:
            lines.append(f"**Inputs:**\n```json\n{json.dumps(log['inputs'], indent=2, default=str)}\n```\n\n")

        result = log.get("result", "N/A")
        if isinstance(result, (dict, list)):
            lines.append(f"**Result:**\n```json\n{json.dumps(result, indent=2, default=str)}\n```\n\n")
        else:
            lines.append(f"**Result:** {result}\n\n")

        if "next_decision" in log:
            lines.append(f"**Next Decision:** {log['next_decision']}\n\n")

        lines.append("---\n\n")

    return "".join(lines)
