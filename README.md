# Clinical Discharge Summary Agent

An agentic AI system that reads patient source-note PDFs and produces structured, clinically safe discharge summary drafts for clinician review.

## Setup & Installation

Follow these steps to set up and run the agent from a fresh repository clone:

### 1. Create a Virtual Environment
Create a virtual environment to isolate the project dependencies:
*   **Windows (PowerShell)**:
    ```powershell
    python -m venv .venv
    ```
*   **macOS / Linux**:
    ```bash
    python3 -m venv .venv
    ```

### 2. Activate the Environment
*   **Windows (PowerShell)**:
    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```
*   **macOS / Linux**:
    ```bash
    source .venv/bin/activate
    ```

### 3. Install Dependencies
Install all required libraries from the requirements file:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Keys
Create a `.env` file in the root directory (you can copy `.env.example`) and add your API keys:
```env
# Recommend Groq for speed, or Gemini for robust multimodal extraction
GROQ_API_KEY=your_groq_key_here
GOOGLE_API_KEY=your_gemini_key_here
```

---

## Running the Agent

With your virtual environment active, run the following:

### 1. Run the Demo
Runs the agent on the patient record using a fast 2-iteration loop to output draft reviews.
```bash
python demo.py
```

### 2. Run the Full Submission Pipeline (with Part 2 Learning Loop)
Runs structured extraction (Part 1) and prompt-optimization (Part 2: 5 simulated doctor correction iterations + final improved run).
```bash
python main.py
```

Outputs are saved to `output/`:
- `{patient_id}_discharge_summary.md` — formatted draft for clinician review
- `{patient_id}_trace.md` — full agent step trace
- `{patient_id}_summary_raw.json` — machine-readable summary
- `learning_loop_results.md` — Part 2 improvement metrics

## System Architecture

### Part 1: The Agent Loop (from scratch — no LangGraph)

```
Initialize (load PDF, extract all text, classify pages)
    ↓
[Planner → Extractor → Reconciler → Reviewer] × max_iterations
    ↓
Stop when: max_iterations reached OR all critical fields populated
```

Each node has structured logging: **Reasoning → Action → Inputs → Result → Next Decision**

**Planner** (`agent/nodes.py`)
- Iteration 1: Smart keyword-based page selection using classified page types
- Iteration 2+: LLM-driven planning — asks "given what's still MISSING, which pages should I read?"
- Hard cap: max 5 pages per iteration

**Extractor** (`agent/nodes.py`)
- Text-first: PyMuPDF extracts text from each page (fast, free, no API call)
- Vision fallback: if page yields < 80 chars (scanned/image PDF), sends page image to LLM
- Conflict detection: if same field has two different values in different pages, flags conflict
- Never overwrites real data with MISSING

**Reconciler** (`agent/nodes.py`)
- Compares admission vs discharge medications by name
- Detects: ADDED, STOPPED, DOSE_CHANGED, NO_CHANGE
- Flags unexplained changes (no documented reason)
- Calls `drug_interaction_check` tool — escalates HIGH severity interactions
- Calls `lookup_icd_code` tool for principal diagnosis

**Reviewer** (`agent/nodes.py`)
- Checks all required fields for MISSING
- Surfaces all conflicts
- Calls `escalate_to_clinician` for CRITICAL missing fields
- Decides: continue loop OR stop (based on remaining gaps + iterations left)

### Mock Tools (`tools/clinical_tools.py`)

| Tool | Purpose | Retry Logic |
|------|---------|-------------|
| `drug_interaction_check` | Checks medication pairs against known interactions | 2 retries, simulates 10% failure rate |
| `escalate_to_clinician` | Flags critical concerns for clinician review | 2 retries, logs locally if tool fails |
| `lookup_icd_code` | Looks up ICD-10 code for diagnoses | 2 retries |

Tools can fail, time out, or return empty — the agent handles all cases without crashing.

### PDF Ingestion (`ingestion/pdf_parser.py`)

- **Full text extraction upfront**: All pages extracted and cached before the loop starts
- **Page classification**: Keyword-based classifier categorizes pages (admission/labs/discharge/meds/etc.)
- **Vision fallback**: Image-only pages rendered at 300 DPI and sent to multimodal LLM
- **3 retries** on every operation, DPI fallback on memory errors

## No-Fabrication Guardrail

**Every field defaults to `"MISSING"`** in the `DischargeSummary` Pydantic model.

The extraction prompt contains:
> "NEVER invent, infer, or guess any clinical fact. If a field is not clearly stated, output exactly the string 'MISSING'."

Fields are only written if the LLM returns a non-empty, non-MISSING value. The output Markdown **explicitly marks** every MISSING field and flags it for clinician completion.

The reconciler flags any medication change where no reason is documented, rather than silently accepting it.

## Handling Failures & Conflicts

| Scenario | Response |
|---------|---------|
| LLM rate limit | Exponential backoff (15s × attempt), up to 3 retries |
| Tool failure | Logged, agent continues without tool result |
| Empty page | Skipped gracefully |
| Planner node crash | Falls back to sequential page scan |
| Conflicting info between notes | Flagged as CONFLICT, not resolved — clinician must verify |
| Missing critical field | Escalated to clinician via `escalate_to_clinician` tool |

## Part 2: Learning from Doctor Edits

### Reward Signal
Normalized edit distance (SequenceMatcher similarity ratio) between agent draft and doctor-corrected version.
- Range: 0.0 (completely different) to 1.0 (identical = no edits needed)
- Higher score = less editing burden on the clinician

### Simulated Doctor (`learning/reviewer.py`)
Applies a **hidden, consistent editing policy**:
- Specificity corrections (e.g., "chest pain" → "Acute Coronary Syndrome — specify STEMI/NSTEMI")
- Adds standard follow-up template if missing
- Always adds pending results the doctor checks (troponin trend, lipid panel)
- Verifies allergy documentation

### Learning Mechanism: Correction Memory (`learning/optimizer.py`)
1. Collect (draft, edited) pairs from the simulated doctor
2. Extract specific field-level corrections
3. Inject corrections as few-shot examples into the next extraction prompt
4. Agent sees: "In past extractions, these corrections were needed: [examples]"

This is a **contextual bandit with prompt-as-policy**: the agent's "action" is the text it generates, and the "reward" is the similarity to the doctor's correction.

### Limitations
- **Style mimicry risk**: Agent may learn to mimic the doctor's phrasing without improving clinical accuracy. Mitigation: use per-field accuracy metrics, not just overall similarity.
- **Cold-start**: First 1-2 iterations have no memory. Similarity scores start at baseline.
- **Simulated doctor is fixed**: Real clinicians vary; a fixed policy may not generalize.
- **Edit distance is gameable**: An agent could reduce edit distance by being vaguer or using the doctor's template. Real evaluation requires clinical review, not just metrics.
- **Safety guarantee**: The no-fabrication rule is enforced at the prompt level, not the reward level. Even if learning improves style, MISSING fields remain MISSING — the model cannot "learn" to invent data.

## Data

- `data/patient 2.pdf` — Provided: 71-page scanned document (image-only PDF). Agent uses vision extraction.

## Libraries Used

```
langchain / langchain-groq / langchain-openai / langchain-google-genai
PyMuPDF (fitz)   — PDF text + image extraction
python-dotenv    — Environment variable management
pydantic         — Type-safe data models
rich             — Terminal output formatting
pytest           — Testing
Pillow           — Image handling
```

## What I Would Do With More Time

1. **Real drug database API** (RxNorm/Epocrates) instead of hardcoded interactions
2. **Vector search** for correction memory (retrieve semantically similar past corrections)
3. **DPO/SFT fine-tuning** on the (draft, corrected) pairs rather than prompt injection
4. **Multi-document patient folders** instead of single PDF
5. **Structured confidence scores** per field (not just MISSING/not-MISSING)
6. **Human-in-the-loop evaluation** — the simulated doctor is a proxy; real clinical review is needed
7. **Audit trail** meeting clinical documentation requirements
