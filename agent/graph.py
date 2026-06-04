"""
ClinicalAgent -- Hand-crafted agentic loop (no LangGraph dependency).

The assignment says "a clear from-scratch agent loop is slightly preferred."
This implements the loop directly:

    initialize
        v
    [planner -> extractor -> reconciler -> reviewer] × max_iterations
        v
    (stop when: max_iterations reached OR all critical fields filled)

Each iteration is logged with full trace.
"""

import os
import time
from typing import Dict, Any

from agent.state import AgentState, DischargeSummary
from agent.nodes import NodeImplementations
from ingestion.pdf_parser import PDFParser


class ClinicalAgent:
    """
    The discharge summary agent.

    Args:
        max_iterations: Hard cap on planner-extractor-reconciler-reviewer cycles.
                        Prevents infinite loops. Default: 4.
    """

    def __init__(self, max_iterations: int = 4):
        self.max_iterations = max_iterations
        self.parser = PDFParser()
        self.nodes = NodeImplementations()

    def run(self, pdf_path: str, patient_id: str = "PATIENT",
            memory_context: str = "") -> AgentState:
        """
        Run the full agentic loop on a PDF.

        Args:
            pdf_path: Absolute or relative path to the patient's PDF.
            patient_id: Identifier for logging/escalation.
            memory_context: Optional text from the learning loop to inject
                            into extraction prompts.

        Returns:
            The final AgentState with populated summary and full trace logs.
        """
        print(f"\n{'='*60}")
        print(f"  CLINICAL AGENT -- Patient: {patient_id}")
        print(f"  PDF: {pdf_path}")
        print(f"{'='*60}")

        # ---- Step 0: Initialize ----
        state = self._initialize(pdf_path, patient_id, memory_context)
        print(f"  [OK] Document loaded: {state['total_pages']} pages.")

        # Classify all pages upfront (fast -- no API calls)
        print("  -> Classifying all pages...")
        page_types = self.parser.classify_all_pages(pdf_path)
        state["page_types"] = page_types

        type_summary = {}
        for t in page_types.values():
            type_summary[t] = type_summary.get(t, 0) + 1
        print(f"  -> Page types found: {type_summary}")

        # ---- Agent Loop ----
        for iteration in range(self.max_iterations):
            print(f"\n{'-'*50}")
            print(f"  ITERATION {iteration + 1} / {self.max_iterations}")
            print(f"{'-'*50}")
            state["iteration"] = iteration

            # Check if we should stop early
            if self._is_complete(state):
                print("  [OK] All critical fields populated -- stopping early.")
                state["stop_reason"] = "All critical fields populated -- early stop"
                break

            # Node 1: Planner
            print(f"  [1/4] Planner...")
            try:
                plan_update = self.nodes.planner(state, self.parser)
                state.update(plan_update)
                pages = state["pages_to_read"]
                print(f"       -> Scheduled pages: {[p+1 for p in pages]}")
            except Exception as e:
                print(f"  [FAIL] Planner failed: {e}. Falling back to sequential scan.")
                unread = [p for p in range(state["total_pages"])
                          if p not in state["summary"].pages_processed]
                state["pages_to_read"] = unread[:5]
                state["logs"].append({
                    "step": "Planner",
                    "iteration": iteration + 1,
                    "reasoning": "Planner node failed",
                    "action": "FALLBACK: sequential page scan",
                    "result": f"Error: {e}",
                    "next_decision": "Continue with fallback pages"
                })

            # Node 2: Extractor
            print(f"  [2/4] Extractor (reading {len(state['pages_to_read'])} pages)...")
            try:
                ext_update = self.nodes.extractor(state, self.parser)
                state.update(ext_update)
            except Exception as e:
                print(f"  [FAIL] Extractor failed: {e}. Continuing without this iteration's data.")
                state["logs"].append({
                    "step": "Extractor",
                    "iteration": iteration + 1,
                    "reasoning": "Extractor node failed",
                    "result": f"Error: {e}",
                    "next_decision": "Skip to reconciler with existing data"
                })

            # Node 3: Reconciler
            print(f"  [3/4] Reconciler (medication check)...")
            try:
                rec_update = self.nodes.reconciler(state)
                state.update(rec_update)
            except Exception as e:
                print(f"  [FAIL] Reconciler failed: {e}. Logging and continuing.")
                state["logs"].append({
                    "step": "Reconciler",
                    "iteration": iteration + 1,
                    "reasoning": "Reconciler node failed",
                    "result": f"Error: {e}",
                    "next_decision": "Proceed to reviewer"
                })

            # Node 4: Reviewer
            print(f"  [4/4] Reviewer (safety check)...")
            try:
                rev_update = self.nodes.reviewer(state)
                state.update(rev_update)
                stop_reason = state.get("stop_reason", "")
                print(f"       -> {stop_reason}")

                # Check if reviewer says stop
                flags = state["summary"].clinician_flags
                critical_missing = sum(1 for f in flags if "MISSING:" in f)
                print(f"       -> Flags: {len(flags)} total, {critical_missing} critical missing")

            except Exception as e:
                print(f"  [FAIL] Reviewer failed: {e}")
                state["logs"].append({
                    "step": "Reviewer",
                    "iteration": iteration + 1,
                    "result": f"Error: {e}",
                })
                state["iteration"] = iteration + 1

        print(f"\n{'='*60}")
        print(f"  Agent completed. {len(state['logs'])} steps logged.")
        print(f"  Pages processed: {sorted(state['summary'].pages_processed)}")
        print(f"  Flags: {len(state['summary'].clinician_flags)}")
        print(f"{'='*60}\n")

        return state

    def _initialize(self, pdf_path: str, patient_id: str,
                    memory_context: str) -> AgentState:
        """Set up the initial agent state."""
        info = self.parser.get_document_info(pdf_path)
        total_pages = info.get("total_pages", 0)

        if total_pages == 0:
            raise ValueError(f"Could not open PDF or PDF has 0 pages: {pdf_path}")

        # Pre-extract all text (cached -- no API calls)
        all_text = self.parser.extract_all_text(pdf_path)

        return {
            "pdf_path": pdf_path,
            "patient_id": patient_id,
            "total_pages": total_pages,
            "pages_to_read": [],
            "all_page_texts": all_text,
            "page_types": {},
            "summary": DischargeSummary(),
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "stop_reason": "",
            "logs": [{
                "step": "Initialize",
                "reasoning": f"Loaded PDF: {os.path.basename(pdf_path)} ({total_pages} pages)",
                "action": "Open PDF and extract all text",
                "inputs": {"pdf_path": pdf_path, "patient_id": patient_id},
                "result": {
                    "total_pages": total_pages,
                    "memory_context_injected": bool(memory_context)
                },
                "next_decision": "Pass to planner"
            }],
            "memory_context": memory_context,
        }

    def _is_complete(self, state: AgentState) -> bool:
        """
        Check if all critical fields are populated.
        Returns True only if NONE of the critical fields are MISSING.
        """
        s = state["summary"]
        critical = [
            s.patient_name,
            s.admission_date,
            s.discharge_date,
            s.principal_diagnosis,
        ]
        return all(v not in ("MISSING", None, "") for v in critical)
