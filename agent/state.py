from typing import List, Optional, Dict, Any, TypedDict  # pyrefly: ignore[missing-import]
from pydantic import BaseModel, Field  # pyrefly: ignore[missing-import]


class Medication(BaseModel):
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    indication: Optional[str] = None
    source: str = "Unknown"  # e.g., "Admission Note pg.2", "Discharge Summary"


class MedChange(BaseModel):
    medication: str
    change_type: str          # "ADDED", "STOPPED", "DOSE_CHANGED", "NO_CHANGE"
    admission_details: Optional[str] = None
    discharge_details: Optional[str] = None
    reason: Optional[str] = None
    flagged: bool = False
    flag_reason: Optional[str] = None


class MedReconciliation(BaseModel):
    admission_meds: List[Medication] = Field(default_factory=list)
    discharge_meds: List[Medication] = Field(default_factory=list)
    changes: List[MedChange] = Field(default_factory=list)
    drug_interaction_alerts: List[str] = Field(default_factory=list)
    reconciliation_flags: List[str] = Field(default_factory=list)


class DischargeSummary(BaseModel):
    # Demographics
    patient_name: str = "MISSING"
    patient_id: Optional[str] = "MISSING"
    age: Optional[str] = "MISSING"
    gender: Optional[str] = "MISSING"
    dob: Optional[str] = "MISSING"

    # Dates
    admission_date: str = "MISSING"
    discharge_date: str = "MISSING"

    # Diagnoses
    principal_diagnosis: str = "MISSING"
    secondary_diagnoses: List[str] = Field(default_factory=list)

    # Clinical Info
    hospital_course: str = "MISSING"
    procedures: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=lambda: ["NONE DOCUMENTED"])

    # Medications
    medications: MedReconciliation = Field(default_factory=MedReconciliation)

    # Outcomes
    discharge_condition: str = "MISSING"
    follow_up_instructions: str = "MISSING"
    pending_results: List[str] = Field(default_factory=list)

    # Safety flags
    clinician_flags: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)    # Conflicting info between notes
    escalation_alerts: List[str] = Field(default_factory=list)

    # Source tracking
    pages_processed: List[int] = Field(default_factory=list)


class AgentState(TypedDict):
    pdf_path: str
    patient_id: str
    total_pages: int
    pages_to_read: List[int]
    all_page_texts: Dict[int, str]       # cache: page_number -> extracted text
    page_types: Dict[int, str]           # cache: page_number -> "admission"/"labs"/"meds"/etc
    summary: DischargeSummary
    iteration: int
    max_iterations: int
    stop_reason: str                     # Why we stopped
    logs: List[Dict[str, Any]]
    memory_context: str                  # Injected from learning loop
