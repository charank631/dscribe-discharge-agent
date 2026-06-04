"""
Agent Nodes -- The four nodes in the agentic loop.

Architecture:
    planner -> extractor -> reconciler -> reviewer -> [loop or stop]

Each node:
- Takes AgentState as input
- Returns partial AgentState updates
- Emits a structured log entry: reasoning -> action -> inputs -> result -> next_decision
- Never invents clinical facts (always marks MISSING)
- Handles tool failures gracefully
"""

import os
import json
import time
import re
from typing import List, Dict, Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage  # pyrefly: ignore[missing-import]
from agent.state import (  # pyrefly: ignore[missing-import]
    AgentState, DischargeSummary, Medication, MedChange, MedReconciliation
)
from tools.clinical_tools import drug_interaction_check, escalate_to_clinician, lookup_icd_code  # pyrefly: ignore[missing-import]


# ---------------------------------------------------------------------------
# LLM Provider Setup
# ---------------------------------------------------------------------------

def _build_llm():
    """
    Build the LLM client. Priority: GROQ -> Google Gemini -> OpenAI-compatible xAI.
    All providers use temperature=0 for deterministic, non-hallucinating output.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    xai_key = os.getenv("XAI_API_KEY", "").strip()

    if groq_key:
        from langchain_groq import ChatGroq  # pyrefly: ignore[missing-import]
        # Llama-4 Scout supports vision and is fast
        print("  [LLM] Using GROQ (Llama-4-Scout) as primary provider.")
        return ChatGroq(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            api_key=groq_key,
            temperature=0,
            max_retries=3,
        ), "groq"

    if google_key and len(google_key) > 20:
        from langchain_google_genai import ChatGoogleGenerativeAI  # pyrefly: ignore[missing-import]
        print("  [LLM] Using Google Gemini as primary provider.")
        return ChatGoogleGenerativeAI(
            model="models/gemini-2.0-flash",
            google_api_key=google_key,
            temperature=0,
            max_retries=5,
        ), "gemini"

    if xai_key:
        from langchain_openai import ChatOpenAI  # pyrefly: ignore[missing-import]
        print("  [LLM] Using xAI Grok as primary provider.")
        return ChatOpenAI(
            model="grok-2-vision-1212",
            api_key=xai_key,
            base_url="https://api.x.ai/v1",
            temperature=0,
        ), "xai"

    raise ValueError(
        "No valid API key found. Set GROQ_API_KEY, GOOGLE_API_KEY, or XAI_API_KEY in .env"
    )


# ---------------------------------------------------------------------------
# Extraction Prompt
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are a clinical data extraction assistant. Your ONLY job is to
extract information that is EXPLICITLY written in the provided clinical note.

CRITICAL RULES:
1. NEVER invent, infer, or guess any clinical fact.
2. If a field is not clearly stated, output exactly the string "MISSING".
3. Output ONLY valid JSON -- no markdown, no explanation, no prose.
4. For medications, extract EVERY medication listed on this page.
5. If you see "pending", "not resulted", or "awaited" for labs -- mark them as pending.
6. Dates must be extracted exactly as written (e.g., "12/03/2024" not "December 3rd").
"""

EXTRACTION_PROMPT_TEMPLATE = """Extract all clinical information from this page of a patient's medical record.

{memory_context}

Return ONLY this JSON structure (use "MISSING" for absent fields, never guess):

{{
  "patient": {{
    "name": "...",
    "id": "...",
    "age": "...",
    "gender": "...",
    "dob": "..."
  }},
  "dates": {{
    "admission": "...",
    "discharge": "..."
  }},
  "diagnoses": {{
    "principal": "...",
    "secondary": ["...", "..."]
  }},
  "hospital_course": "...",
  "procedures": ["...", "..."],
  "allergies": ["...", "..."],
  "admission_medications": [
    {{"name": "...", "dose": "...", "freq": "...", "route": "...", "indication": "..."}}
  ],
  "discharge_medications": [
    {{"name": "...", "dose": "...", "freq": "...", "route": "...", "indication": "..."}}
  ],
  "pending_results": ["...", "..."],
  "discharge_condition": "...",
  "follow_up": "...",
  "page_type": "admission|progress_note|discharge|medications|labs|radiology|unknown"
}}

Page text:
---
{page_text}
---"""


PLANNER_PROMPT = """You are an agent planning which pages of a clinical document to read next
to complete a discharge summary.

Current summary completeness:
{summary_status}

Pages already processed: {processed_pages}
Total pages: {total_pages}
Page type map (page -> type): {page_type_map}
Iteration: {iteration} of {max_iterations}

Decide which pages to read next. Prioritize:
1. Pages you haven't read yet that contain the types of information still MISSING.
2. Discharge and medication pages if diagnoses/meds are incomplete.
3. Lab pages if pending results are suspected.

Return ONLY a JSON object:
{{
  "reasoning": "one sentence explaining what is still missing and why these pages",
  "pages": [list of integer page numbers (0-indexed)],
  "expected_info": "what you expect to find on these pages"
}}

Constraints:
- Choose at most 5 pages per iteration to stay within rate limits.
- Do not re-read pages already processed unless there is a specific reason.
- If all critical fields are filled, return an empty pages list to signal completion.
"""


# ---------------------------------------------------------------------------
# Node Implementations
# ---------------------------------------------------------------------------

class NodeImplementations:
    def __init__(self):
        self.llm, self.provider = _build_llm()
        self._rate_limit_sleep = 2.0   # seconds between API calls (GROQ is generous)

    def _call_llm(self, messages: list, context: str = "extraction") -> str:
        """
        Invoke the LLM with retry on rate-limit errors.
        Returns the text content of the response.
        """
        for attempt in range(3):
            try:
                if attempt > 0:
                    sleep_time = 15 * attempt  # Back off
                    print(f"  [LLM] Retry {attempt}, sleeping {sleep_time}s...")
                    time.sleep(sleep_time)

                res = self.llm.invoke(messages)
                return res.content

            except Exception as e:
                err_str = str(e).lower()
                if any(x in err_str for x in ["429", "rate_limit", "resource_exhausted",
                                                "too many requests"]):
                    print(f"  [LLM] Rate limit hit on attempt {attempt+1}. Will retry...")
                    continue
                elif attempt == 2:
                    print(f"  [LLM] All retries exhausted for {context}: {e}")
                    return ""
                else:
                    print(f"  [LLM] Error attempt {attempt+1}: {e}")

        return ""

    def _parse_json_response(self, content: str) -> Optional[Dict]:
        """
        Robustly parse JSON from LLM response.
        Handles: bare JSON, JSON in markdown code blocks, JSON with surrounding text.
        """
        if not content:
            return None

        # Strip markdown code fences if present
        content = re.sub(r"```(?:json)?", "", content).replace("```", "").strip()

        # Try direct parse
        try:
            val = json.loads(content)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            pass

        # Try finding the first { ... } block
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            try:
                val = json.loads(match.group())
                if isinstance(val, dict):
                    return val
            except json.JSONDecodeError:
                pass

        print(f"  [Parser] Could not parse JSON from response: {content[:200]}")
        return None

    # ------------------------------------------------------------------
    # NODE 1: Planner
    # ------------------------------------------------------------------

    def planner(self, state: AgentState, parser) -> Dict:
        """
        Decides which pages to read next based on what's still MISSING.
        Uses LLM reasoning in iteration > 1; uses smart defaults in iteration 1.
        """
        iteration = state["iteration"]
        summary = state["summary"]
        total_pages = state["total_pages"]
        page_types = state.get("page_types", {})
        processed = set(summary.pages_processed)

        # --- Build summary status ---
        missing_fields = []
        if summary.patient_name == "MISSING": missing_fields.append("patient_name")
        if summary.admission_date == "MISSING": missing_fields.append("admission_date")
        if summary.discharge_date == "MISSING": missing_fields.append("discharge_date")
        if summary.principal_diagnosis == "MISSING": missing_fields.append("principal_diagnosis")
        if summary.hospital_course == "MISSING": missing_fields.append("hospital_course")
        if summary.discharge_condition == "MISSING": missing_fields.append("discharge_condition")
        if summary.follow_up_instructions == "MISSING": missing_fields.append("follow_up_instructions")
        has_adm_meds = len(summary.medications.admission_meds) > 0
        has_disc_meds = len(summary.medications.discharge_meds) > 0
        if not has_adm_meds: missing_fields.append("admission_medications")
        if not has_disc_meds: missing_fields.append("discharge_medications")

        # --- Iteration 1: Smart defaults based on page type map ---
        if iteration == 0:
            pages = self._plan_iteration_zero(page_types, total_pages)
            reasoning = (
                f"Iteration 1 (initial scan): Reading admission and discharge pages "
                f"to get core demographics and diagnoses. Page types identified: "
                f"{', '.join(f'{k}:{v}' for k,v in list(page_types.items())[:8])}..."
            )
            expected = "Patient demographics, principal diagnosis, admission/discharge dates"
        else:
            # Use LLM to decide
            pages, reasoning, expected = self._llm_plan(
                state, missing_fields, processed, page_types, total_pages
            )

        log = {
            "step": "Planner",
            "iteration": iteration + 1,
            "reasoning": reasoning,
            "action": f"Schedule pages {pages} for reading",
            "inputs": {
                "missing_fields": missing_fields,
                "processed_pages": list(processed),
                "iteration": iteration
            },
            "result": f"Selected {len(pages)} pages: {pages}",
            "next_decision": "extractor will read these pages"
        }

        return {
            "pages_to_read": pages,
            "logs": state["logs"] + [log]
        }

    def _plan_iteration_zero(self, page_types: Dict[int, str], total_pages: int) -> List[int]:
        """Smart default for first iteration: find admission + discharge pages."""
        admission_pages = [p for p, t in page_types.items() if t == "admission"]
        discharge_pages = [p for p, t in page_types.items() if t == "discharge"]
        med_pages = [p for p, t in page_types.items() if t == "medications"]

        pages = []
        # Always read first few pages (usually admission)
        pages.extend(range(min(3, total_pages)))
        # Add classified pages
        pages.extend(admission_pages[:2])
        pages.extend(discharge_pages[:2])
        pages.extend(med_pages[:2])

        # Deduplicate and limit to 8
        seen = set()
        result = []
        for p in pages:
            if p not in seen and 0 <= p < total_pages:
                seen.add(p)
                result.append(p)
            if len(result) >= 8:
                break
        return sorted(result)

    def _llm_plan(self, state: AgentState, missing_fields: List[str],
                  processed: set, page_types: Dict, total_pages: int):
        """Use LLM to intelligently plan next pages."""
        summary_status = {
            "missing": missing_fields,
            "has_adm_meds": len(state["summary"].medications.admission_meds),
            "has_disc_meds": len(state["summary"].medications.discharge_meds),
            "pending_results": state["summary"].pending_results,
        }

        # Page type map (only unprocessed pages)
        unprocessed_types = {
            k: v for k, v in page_types.items()
            if k not in processed and 0 <= k < total_pages
        }

        prompt_text = PLANNER_PROMPT.format(
            summary_status=json.dumps(summary_status, indent=2),
            processed_pages=sorted(list(processed)),
            total_pages=total_pages,
            page_type_map=json.dumps(unprocessed_types),
            iteration=state["iteration"] + 1,
            max_iterations=state["max_iterations"]
        )

        messages = [
            SystemMessage(content="You are a clinical document planning assistant. Output only valid JSON."),
            HumanMessage(content=prompt_text)
        ]

        content = self._call_llm(messages, "planner")
        data = self._parse_json_response(content)

        if data and isinstance(data.get("pages"), list):
            # Validate page numbers
            pages = [
                int(p) for p in data["pages"]
                if isinstance(p, (int, float)) and 0 <= int(p) < total_pages
            ][:5]  # Hard cap at 5 pages per iteration
            return (
                pages,
                data.get("reasoning", "LLM-selected pages based on missing fields"),
                data.get("expected_info", "Clinical information for missing fields")
            )

        # Fallback: scan remaining pages in order
        unread = [p for p in range(total_pages) if p not in processed]
        pages = unread[:5]
        return pages, "Fallback: scanning unread pages sequentially", "Any missing information"

    # ------------------------------------------------------------------
    # NODE 2: Extractor
    # ------------------------------------------------------------------

    def extractor(self, state: AgentState, parser) -> Dict:
        """
        Reads selected pages and extracts all required clinical fields.
        Text-first, vision fallback. Merges new data into existing summary.
        """
        summary = state["summary"]
        pages = state["pages_to_read"]
        pdf_path = state["pdf_path"]
        memory_context = state.get("memory_context", "")
        all_page_texts = state.get("all_page_texts", {})
        extraction_results = []

        for pg in pages:
            if pg in summary.pages_processed:
                continue  # Skip already-processed pages

            print(f"  [Extractor] Processing page {pg + 1}...")

            # Get text (from cache or extract)
            text = all_page_texts.get(pg) or parser.extract_text(pdf_path, pg)
            use_vision = parser.is_image_only(text)

            if use_vision:
                print(f"    -> Page {pg+1} appears to be image-only, using vision extraction.")
                data = self._extract_via_vision(pdf_path, pg, parser, memory_context)
            else:
                data = self._extract_via_text(text, memory_context)

            if data and isinstance(data, dict):
                changes = self._merge_data_into_summary(summary, data, pg)
                extraction_results.append({
                     "page": pg + 1,
                     "method": "vision" if use_vision else "text",
                     "page_type": data.get("page_type", "unknown"),
                     "fields_updated": changes
                })
                print(f"    -> Updated fields: {changes}")
            else:
                extraction_results.append({
                    "page": pg + 1,
                    "method": "vision" if use_vision else "text",
                    "result": "extraction_failed_or_empty_page"
                })

            summary.pages_processed.append(pg)

            # Rate limit politeness
            if self.provider == "gemini":
                time.sleep(8)
            else:
                time.sleep(self._rate_limit_sleep)

        log = {
            "step": "Extractor",
            "iteration": state["iteration"] + 1,
            "reasoning": f"Processed pages {pages} to fill missing fields.",
            "action": "Text/Vision extraction per page",
            "inputs": {"pages": pages, "vision_used": [r for r in extraction_results if r.get("method") == "vision"]},
            "result": extraction_results,
            "next_decision": "Pass enriched summary to reconciler"
        }

        return {
            "summary": summary,
            "logs": state["logs"] + [log]
        }

    def _extract_via_text(self, text: str, memory_context: str) -> Optional[Dict]:
        """Use LLM to extract structured data from page text."""
        prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            memory_context=f"## Learning Context (apply these corrections):\n{memory_context}" if memory_context else "",
            page_text=text[:4000]  # Truncate very long pages
        )
        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=prompt)
        ]
        content = self._call_llm(messages, "text_extraction")
        return self._parse_json_response(content)

    def _extract_via_vision(self, pdf_path: str, page_num: int,
                             parser, memory_context: str) -> Optional[Dict]:
        """Use vision LLM to extract data from page image."""
        img_b64 = parser.extract_page_as_image(pdf_path, page_num)
        if not img_b64:
            print(f"    -> Vision extraction failed: could not render page {page_num}")
            return None

        prompt = EXTRACTION_PROMPT_TEMPLATE.format(
            memory_context=f"## Learning Context:\n{memory_context}" if memory_context else "",
            page_text="[Image attached -- extract from the image above]"
        )

        # For GROQ / Gemini / xAI, vision works via image_url content type
        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
            ])
        ]
        content = self._call_llm(messages, "vision_extraction")
        return self._parse_json_response(content)

    def _merge_data_into_summary(self, summary: DischargeSummary,
                                  data: Dict, page_num: int) -> List[str]:
        """
        Merge extracted data into the running summary.
        Only overwrites MISSING fields -- never overwrites real data with MISSING.
        Detects conflicts if same field has two different non-MISSING values.
        Returns list of field names that were updated.
        """
        changes = []
        src = f"page {page_num + 1}"

        # Normalization helpers — avoid false-positive conflicts for minor format differences
        GENDER_NORM = {"f": "female", "m": "male", "female": "female", "male": "male"}
        # Strip qualifiers like " years", "yo", "old" so "72 years" == "72"
        AGE_STRIP_TABLE = str.maketrans("", "", " yearsoldboygirlmonths")

        def _normalize(field: str, val: str) -> str:
            """Normalize a field value for comparison (not for display)."""
            v = val.strip().lower()
            if field == "gender":
                return GENDER_NORM.get(v, v)
            if field == "age":
                return v.translate(AGE_STRIP_TABLE)
            return v

        def update(field: str, new_val: str):
            current = getattr(summary, field, "MISSING")
            if new_val and new_val.upper() != "MISSING" and new_val.strip() != "":
                if current == "MISSING" or current is None:
                    setattr(summary, field, new_val)
                    changes.append(field)
                else:
                    # Normalize both values before comparing to avoid false conflicts
                    curr_norm = _normalize(field, current)
                    new_norm = _normalize(field, new_val)
                    if curr_norm != new_norm:
                        # Real conflict -- different values
                        conflict = (f"CONFLICT on '{field}': "
                                    f"Previously '{current}' vs '{new_val}' (from {src})")
                        if conflict not in summary.conflicts:
                            summary.conflicts.append(conflict)
                            summary.clinician_flags.append(
                                f"⚠️ Conflicting values for {field} -- clinician must verify"
                            )
                        changes.append(f"{field}[CONFLICT]")
                    # else: same meaning, different format -- no conflict

        # Patient
        p = data.get("patient", {}) or {}
        update("patient_name", p.get("name", "MISSING"))
        update("patient_id", p.get("id", "MISSING"))
        update("age", p.get("age", "MISSING"))
        update("gender", p.get("gender", "MISSING"))
        update("dob", p.get("dob", "MISSING"))

        # Dates
        d = data.get("dates", {}) or {}
        update("admission_date", d.get("admission", "MISSING"))
        update("discharge_date", d.get("discharge", "MISSING"))

        # Diagnoses
        dx = data.get("diagnoses", {}) or {}
        update("principal_diagnosis", dx.get("principal", "MISSING"))
        sec = dx.get("secondary", []) or []
        for s in sec:
            if s and s.upper() != "MISSING" and s not in summary.secondary_diagnoses:
                summary.secondary_diagnoses.append(s)
                changes.append("secondary_diagnoses")

        # Clinical
        update("hospital_course", data.get("hospital_course", "MISSING"))
        update("discharge_condition", data.get("discharge_condition", "MISSING"))
        update("follow_up_instructions", data.get("follow_up", "MISSING"))

        # Procedures
        for proc in (data.get("procedures") or []):
            if proc and proc.upper() != "MISSING" and proc not in summary.procedures:
                summary.procedures.append(proc)
                changes.append("procedures")

        # Allergies
        allg = data.get("allergies") or []
        if allg and any(a.upper() != "MISSING" for a in allg):
            new_allg = [a for a in allg if a.upper() != "MISSING"]
            if summary.allergies == ["NONE DOCUMENTED"]:
                summary.allergies = new_allg
                changes.append("allergies")
            else:
                for a in new_allg:
                    if a not in summary.allergies:
                        summary.allergies.append(a)
                        changes.append("allergies")

        # Admission medications
        for m in (data.get("admission_medications") or []):
            if m.get("name") and m["name"].upper() != "MISSING":
                med = Medication(
                    name=m["name"], dosage=m.get("dose"), frequency=m.get("freq"),
                    route=m.get("route"), indication=m.get("indication"), source=src
                )
                # Avoid duplicates by name
                existing_names = {x.name.lower() for x in summary.medications.admission_meds}
                if med.name.lower() not in existing_names:
                    summary.medications.admission_meds.append(med)
                    changes.append("admission_meds")

        # Discharge medications
        for m in (data.get("discharge_medications") or []):
            if m.get("name") and m["name"].upper() != "MISSING":
                med = Medication(
                    name=m["name"], dosage=m.get("dose"), frequency=m.get("freq"),
                    route=m.get("route"), indication=m.get("indication"), source=src
                )
                existing_names = {x.name.lower() for x in summary.medications.discharge_meds}
                if med.name.lower() not in existing_names:
                    summary.medications.discharge_meds.append(med)
                    changes.append("discharge_meds")

        # Pending results
        for pr in (data.get("pending_results") or []):
            if pr and pr.upper() != "MISSING" and pr not in summary.pending_results:
                summary.pending_results.append(pr)
                changes.append("pending_results")

        return changes

    # ------------------------------------------------------------------
    # NODE 3: Reconciler
    # ------------------------------------------------------------------

    def reconciler(self, state: AgentState) -> Dict:
        """
        Real medication reconciliation:
        - Compares admission vs discharge meds by name
        - Flags: added, stopped, dose changes, no-reason changes
        - Calls drug_interaction_check tool
        - Calls escalate_to_clinician for high-severity interactions
        """
        summary = state["summary"]
        meds = summary.medications

        adm_names = {m.name.lower(): m for m in meds.admission_meds}
        disc_names = {m.name.lower(): m for m in meds.discharge_meds}
        changes = []
        flags = []
        tool_calls_log = []

        # --- Check each admission med ---
        for name, adm_med in adm_names.items():
            if name in disc_names:
                disc_med = disc_names[name]
                # Check for dose change
                adm_dose = (adm_med.dosage or "").strip()
                disc_dose = (disc_med.dosage or "").strip()
                if adm_dose and disc_dose and adm_dose.lower() != disc_dose.lower():
                    change = MedChange(
                        medication=adm_med.name,
                        change_type="DOSE_CHANGED",
                        admission_details=f"{adm_dose} {adm_med.frequency or ''}".strip(),
                        discharge_details=f"{disc_dose} {disc_med.frequency or ''}".strip(),
                        reason=disc_med.indication or "MISSING",
                        flagged=True,
                        flag_reason="Dose changed -- reason not documented" if not disc_med.indication else None
                    )
                    changes.append(change)
                    if not disc_med.indication:
                        flags.append(f"⚠️ {adm_med.name}: dose changed with no documented reason")
                else:
                    changes.append(MedChange(
                        medication=adm_med.name,
                        change_type="NO_CHANGE",
                        admission_details=f"{adm_dose} {adm_med.frequency or ''}".strip(),
                        discharge_details=f"{disc_dose} {disc_med.frequency or ''}".strip(),
                    ))
            else:
                # Med was STOPPED at discharge
                change = MedChange(
                    medication=adm_med.name,
                    change_type="STOPPED",
                    admission_details=f"{adm_med.dosage or ''} {adm_med.frequency or ''}".strip(),
                    reason="MISSING",
                    flagged=True,
                    flag_reason="Medication stopped with no documented reason"
                )
                changes.append(change)
                flags.append(f"⚠️ {adm_med.name}: STOPPED at discharge -- reason not documented. Flag for reconciliation.")

        # --- Check for newly added discharge meds ---
        for name, disc_med in disc_names.items():
            if name not in adm_names:
                change = MedChange(
                    medication=disc_med.name,
                    change_type="ADDED",
                    discharge_details=f"{disc_med.dosage or ''} {disc_med.frequency or ''}".strip(),
                    reason=disc_med.indication or "MISSING",
                    flagged=bool(not disc_med.indication),
                    flag_reason="New medication added with no documented indication" if not disc_med.indication else None
                )
                changes.append(change)
                if not disc_med.indication:
                    flags.append(f"⚠️ {disc_med.name}: ADDED at discharge -- indication not documented.")

        meds.changes = changes
        meds.reconciliation_flags = flags

        # --- Call drug_interaction_check tool ---
        all_med_names = list(adm_names.keys()) + [n for n in disc_names if n not in adm_names]
        interaction_result = {"status": "not_called", "interactions": []}
        if len(all_med_names) >= 2:
            print(f"  [Tool] Calling drug_interaction_check for {len(all_med_names)} medications...")
            try:
                interaction_result = drug_interaction_check(all_med_names)
                tool_calls_log.append({
                    "tool": "drug_interaction_check",
                    "inputs": {"medications": all_med_names},
                    "result": interaction_result
                })

                for interaction in interaction_result.get("interactions", []):
                    alert = (f"Drug interaction [{interaction['severity']}]: "
                             f"{interaction['drug1']} + {interaction['drug2']} -- {interaction['note']}")
                    meds.drug_interaction_alerts.append(alert)

                    # Escalate HIGH severity interactions
                    if interaction["severity"] == "HIGH":
                        print(f"  [Tool] Escalating HIGH severity interaction: {alert}")
                        esc_result = escalate_to_clinician(
                            flag=alert,
                            severity="HIGH",
                            patient_id=state.get("patient_id", "UNKNOWN")
                        )
                        summary.escalation_alerts.append(esc_result["message"])
                        tool_calls_log.append({
                            "tool": "escalate_to_clinician",
                            "inputs": {"flag": alert, "severity": "HIGH"},
                            "result": esc_result
                        })

            except RuntimeError as e:
                # Tool failed after all retries -- log it, don't crash
                err_msg = f"drug_interaction_check tool failed: {e}. Skipping interaction check."
                print(f"  [Tool] WARNING: {err_msg}")
                meds.reconciliation_flags.append(f"⚠️ {err_msg}")
                tool_calls_log.append({
                    "tool": "drug_interaction_check",
                    "error": str(e),
                    "result": "TOOL_FAILURE_LOGGED"
                })

        # --- ICD code lookup for principal diagnosis ---
        icd_result = None
        if summary.principal_diagnosis not in ("MISSING", ""):
            try:
                icd_result = lookup_icd_code(summary.principal_diagnosis)
                if icd_result.get("status") == "found":
                    summary.principal_diagnosis = (
                        f"{summary.principal_diagnosis} (ICD-10: {icd_result['code']})"
                    )
                tool_calls_log.append({"tool": "lookup_icd_code", "result": icd_result})
            except Exception as e:
                print(f"  [Tool] ICD lookup failed: {e}")

        log = {
            "step": "Reconciler",
            "iteration": state["iteration"] + 1,
            "reasoning": (
                f"Comparing {len(adm_names)} admission meds vs {len(disc_names)} discharge meds. "
                f"Found {len(changes)} changes, {len(flags)} flags."
            ),
            "action": "Medication reconciliation + drug interaction check",
            "inputs": {
                "admission_meds": list(adm_names.keys()),
                "discharge_meds": list(disc_names.keys())
            },
            "result": {
                "changes": len(changes),
                "flags": flags,
                "interactions": interaction_result.get("interactions", []),
                "tool_calls": tool_calls_log
            },
            "next_decision": "Pass to reviewer for final safety check"
        }

        return {
            "summary": summary,
            "logs": state["logs"] + [log]
        }

    # ------------------------------------------------------------------
    # NODE 4: Reviewer
    # ------------------------------------------------------------------

    def reviewer(self, state: AgentState) -> Dict:
        """
        Final safety gate:
        - Checks every required field for MISSING
        - Identifies unresolved conflicts
        - Escalates critical flags
        - Decides whether to loop back (more data needed) or finish
        """
        summary = state["summary"]
        flags = list(summary.clinician_flags)  # Start with existing flags
        escalations = []

        # --- Check all required fields ---
        REQUIRED_FIELDS = {
            "patient_name": "Patient name",
            "admission_date": "Admission date",
            "discharge_date": "Discharge date",
            "principal_diagnosis": "Principal diagnosis",
            "hospital_course": "Hospital course",
            "discharge_condition": "Discharge condition",
            "follow_up_instructions": "Follow-up instructions",
        }

        for field, label in REQUIRED_FIELDS.items():
            val = getattr(summary, field, "MISSING")
            if val in ("MISSING", None, ""):
                flag = f"🚩 MISSING: {label} not found in source documents -- clinician must complete"
                if flag not in flags:
                    flags.append(flag)

        # Check meds
        if not summary.medications.admission_meds:
            flags.append("🚩 MISSING: No admission medications found in source documents")
        if not summary.medications.discharge_meds:
            flags.append("🚩 MISSING: No discharge medications found -- reconciliation incomplete")

        # Check allergies
        if summary.allergies == ["NONE DOCUMENTED"]:
            flags.append("⚠️ VERIFY: Allergies show 'NONE DOCUMENTED' -- confirm this is accurate in source")

        # --- Conflicts ---
        for conflict in summary.conflicts:
            flags.append(f"🚩 CONFLICT: {conflict}")

        # --- Drug interaction alerts already in summary ---
        for alert in summary.medications.drug_interaction_alerts:
            if alert not in flags:
                flags.append(alert)

        # --- Escalate critical missing fields ---
        critical_missing = [f for f in flags if "MISSING: Principal diagnosis" in f or
                                                 "MISSING: Patient name" in f]
        for crit in critical_missing:
            try:
                esc = escalate_to_clinician(
                    flag=crit, severity="CRITICAL",
                    patient_id=state.get("patient_id", "UNKNOWN")
                )
                escalations.append(esc)
                print(f"  [Tool] CRITICAL escalation: {crit}")
            except Exception as e:
                print(f"  [Tool] Escalation failed for critical flag: {e}")

        summary.clinician_flags = flags
        if escalations:
            for e in escalations:
                summary.escalation_alerts.append(e["message"])

        # --- Decide whether more iterations needed ---
        pages_remaining = total_pages_unread(state)
        critical_fields_missing = any("MISSING: Principal diagnosis" in f or
                                       "MISSING: Admission date" in f for f in flags)

        should_continue = (
            pages_remaining > 0 and
            critical_fields_missing and
            state["iteration"] + 1 < state["max_iterations"]
        )

        stop_reason = (
            "All critical fields populated or no more pages to read"
            if not should_continue
            else f"Continuing: {sum(1 for f in flags if 'MISSING' in f)} critical fields still missing"
        )

        log = {
            "step": "Reviewer",
            "iteration": state["iteration"] + 1,
            "reasoning": (
                f"Safety check: {len(flags)} total flags. "
                f"Critical missing fields: {[f for f in flags if 'MISSING' in f]}. "
                f"Will {'continue looping' if should_continue else 'STOP'}."
            ),
            "action": "Field completeness check + escalation",
            "inputs": {"flags_checked": list(REQUIRED_FIELDS.keys())},
            "result": {
                "flags": flags,
                "escalations": [e.get("ticket_id", "local") for e in escalations],
                "should_continue": should_continue,
                "stop_reason": stop_reason
            },
            "next_decision": "CONTINUE to planner" if should_continue else f"STOP -- {stop_reason}"
        }

        return {
            "summary": summary,
            "iteration": state["iteration"] + 1,
            "stop_reason": stop_reason,
            "logs": state["logs"] + [log]
        }


def total_pages_unread(state: AgentState) -> int:
    """Helper: how many pages remain unread?"""
    processed = set(state["summary"].pages_processed)
    total = state.get("total_pages", 0)
    return sum(1 for p in range(total) if p not in processed)
