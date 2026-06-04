"""
demo.py -- Quick demonstration of the discharge summary agent.

Runs on both patients (max 2 iterations each for speed).
Shows: extraction, reconciliation, flags, conflicts.

Usage: python demo.py
"""

import os
import json
import sys
from dotenv import load_dotenv  # pyrefly: ignore[missing-import]

# Configure stdout/stderr to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

load_dotenv()

from agent.graph import ClinicalAgent  # pyrefly: ignore[missing-import]
from output_formatter import format_discharge_summary, format_trace  # pyrefly: ignore[missing-import]


def run_demo():
    print("=" * 60)
    print("  DISCHARGE SUMMARY AGENT -- DEMO")
    print("=" * 60)

    # API key check
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()

    if not groq_key and not (google_key and len(google_key) > 20):
        print("\nERROR: No valid API keys found.")
        print("Please set GROQ_API_KEY or GOOGLE_API_KEY in .env")
        sys.exit(1)

    print(f"\nAPI: {'GROQ (Llama-4-Scout)' if groq_key else 'Google Gemini'}")

    # Find patient PDFs
    import glob
    patients = []
    for path in glob.glob("data/*.pdf"):
        if "task" in os.path.basename(path).lower() or \
           "dscribe" in os.path.basename(path).lower():
            continue
        patients.append(path)
    patients = sorted(patients)

    if not patients:
        print("ERROR: No patient PDFs found in data/")
        sys.exit(1)

    print(f"\nFound {len(patients)} patient PDF(s): {[os.path.basename(p) for p in patients]}")

    os.makedirs("output", exist_ok=True)

    # Use 2 iterations for demo speed
    agent = ClinicalAgent(max_iterations=2)

    for pdf_path in patients:
        patient_id = os.path.splitext(os.path.basename(pdf_path))[0].replace(" ", "_")
        print(f"\n{'-'*50}")
        print(f"  Processing: {os.path.basename(pdf_path)}")
        print(f"{'-'*50}")

        try:
            state = agent.run(pdf_path, patient_id=patient_id)
            s = state["summary"]

            print(f"\n  RESULTS:")
            print(f"  Patient: {s.patient_name}")
            print(f"  Diagnosis: {s.principal_diagnosis}")
            print(f"  Admission meds: {len(s.medications.admission_meds)}")
            print(f"  Discharge meds: {len(s.medications.discharge_meds)}")
            print(f"  Pending results: {len(s.pending_results)}")
            print(f"  Flags: {len(s.clinician_flags)}")
            print(f"  Conflicts: {len(s.conflicts)}")

            if s.conflicts:
                print(f"\n  ** CONFLICTS DETECTED **")
                for c in s.conflicts[:3]:
                    print(f"     {c[:80]}")

            if s.clinician_flags:
                print(f"\n  ** CLINICIAN FLAGS (first 3) **")
                for f in s.clinician_flags[:3]:
                    print(f"     {f[:80]}")

            # Save outputs
            safe_id = patient_id.replace(" ", "_")
            summary_md = format_discharge_summary(state)
            trace_md = format_trace(state["logs"])

            with open(f"output/{safe_id}_discharge_summary.md", "w", encoding="utf-8") as f:
                f.write(summary_md)
            with open(f"output/{safe_id}_trace.md", "w", encoding="utf-8") as f:
                f.write(trace_md)
            with open(f"output/{safe_id}_summary_raw.json", "w", encoding="utf-8") as f:
                json.dump(s.model_dump(), f, indent=2, default=str)

            print(f"\n  Output saved to output/{safe_id}_*.md")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print("  DEMO COMPLETE")
    print(f"  Check output/ folder for discharge summaries and traces")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_demo()
