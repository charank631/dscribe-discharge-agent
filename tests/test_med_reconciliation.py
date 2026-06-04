"""
Tests for medication reconciliation logic.
"""

import os
import pytest
from dotenv import load_dotenv
from agent.state import Medication, MedChange, DischargeSummary, AgentState

load_dotenv()


def make_state(summary: DischargeSummary) -> dict:
    """Create a minimal AgentState for testing."""
    return {
        "summary": summary,
        "patient_id": "TEST-001",
        "iteration": 0,
        "max_iterations": 3,
        "logs": [],
        "pdf_path": "",
        "total_pages": 0,
        "pages_to_read": [],
        "all_page_texts": {},
        "page_types": {},
        "stop_reason": "",
        "memory_context": "",
    }


def test_med_reconciliation_stopped_medication():
    """Medication in admission but not discharge should be flagged as STOPPED."""
    from agent.nodes import NodeImplementations
    nodes = NodeImplementations()

    adm_med = Medication(name="Metformin", dosage="500mg", frequency="Twice daily", source="Adm")
    summary = DischargeSummary()
    summary.medications.admission_meds = [adm_med]
    summary.medications.discharge_meds = []  # Not in discharge

    state = make_state(summary)
    result = nodes.reconciler(state)

    changes = result["summary"].medications.changes
    assert len(changes) == 1
    stopped = changes[0]
    assert stopped.change_type == "STOPPED"
    assert stopped.medication == "Metformin"
    assert stopped.flagged is True
    assert "no documented reason" in stopped.flag_reason.lower()


def test_med_reconciliation_added_medication():
    """Medication in discharge but not admission should be ADDED."""
    from agent.nodes import NodeImplementations
    nodes = NodeImplementations()

    new_med = Medication(name="Empagliflozin", dosage="10mg", frequency="Once daily", source="Disc")
    summary = DischargeSummary()
    summary.medications.admission_meds = []
    summary.medications.discharge_meds = [new_med]

    state = make_state(summary)
    result = nodes.reconciler(state)

    changes = result["summary"].medications.changes
    assert len(changes) == 1
    added = changes[0]
    assert added.change_type == "ADDED"
    assert added.medication == "Empagliflozin"


def test_med_reconciliation_dose_change():
    """Dose change should be detected and flagged if no reason given."""
    from agent.nodes import NodeImplementations
    nodes = NodeImplementations()

    adm = Medication(name="Furosemide", dosage="40mg", frequency="Once daily", source="Adm")
    disc = Medication(name="Furosemide", dosage="80mg", frequency="Twice daily",
                      indication=None, source="Disc")

    summary = DischargeSummary()
    summary.medications.admission_meds = [adm]
    summary.medications.discharge_meds = [disc]

    state = make_state(summary)
    result = nodes.reconciler(state)

    changes = result["summary"].medications.changes
    dose_changed = [c for c in changes if c.change_type == "DOSE_CHANGED"]
    assert len(dose_changed) == 1
    assert dose_changed[0].medication == "Furosemide"
    assert dose_changed[0].flagged is True


def test_med_reconciliation_no_change():
    """Unchanged medications should not be flagged."""
    from agent.nodes import NodeImplementations
    nodes = NodeImplementations()

    med = Medication(name="Aspirin", dosage="81mg", frequency="Once daily", source="Adm")
    disc_med = Medication(name="Aspirin", dosage="81mg", frequency="Once daily", source="Disc")

    summary = DischargeSummary()
    summary.medications.admission_meds = [med]
    summary.medications.discharge_meds = [disc_med]

    state = make_state(summary)
    result = nodes.reconciler(state)

    changes = result["summary"].medications.changes
    no_change = [c for c in changes if c.change_type == "NO_CHANGE"]
    assert len(no_change) == 1
    assert no_change[0].flagged is False


def test_drug_interaction_detection():
    """Warfarin + amiodarone should be HIGH severity."""
    from tools.clinical_tools import drug_interaction_check

    result = drug_interaction_check(["warfarin", "amiodarone"])
    assert result["status"] == "interactions_found"
    assert result["high_severity_count"] >= 1
    high = [i for i in result["interactions"] if i["severity"] == "HIGH"]
    assert len(high) >= 1


def test_drug_interaction_no_interaction():
    """Aspirin alone should have no interactions."""
    from tools.clinical_tools import drug_interaction_check

    result = drug_interaction_check(["aspirin"])
    assert result["status"] == "ok"
    assert len(result["interactions"]) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
