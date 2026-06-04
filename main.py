"""
main.py -- Full submission pipeline for the Discharge Summary Agent.

Runs on all PDFs in data/ folder:
1. Part 1: Agent extracts structured discharge summary from each patient PDF
2. Part 2: Learning loop -- simulated doctor edits -> memory injection -> improved run
3. Saves all output artifacts to output/

Run: python main.py
"""
import sys
import os
import json
import glob
from datetime import datetime
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

# Configure stdout/stderr to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Load environment variables first
load_dotenv()

from agent.graph import ClinicalAgent
from learning.reviewer import SimulatedDoctor
from learning.optimizer import LearningOptimizer
from output_formatter import format_discharge_summary, format_trace

try:
    from rich.console import Console  # pyrefly: ignore[missing-import]
    from rich.panel import Panel      # pyrefly: ignore[missing-import]
    from rich.table import Table      # pyrefly: ignore[missing-import]
    from rich.progress import Progress  # pyrefly: ignore[missing-import]
    from rich import print as rprint  # pyrefly: ignore[missing-import]
    console = Console()
    USE_RICH = True
except ImportError:
    USE_RICH = False
    console = None


def rich_print(msg: str, style: str = ""):
    if USE_RICH:
        console.print(msg, style=style)
    else:
        print(msg)


def find_patient_pdfs(data_dir: str = "data") -> list:
    """Find all patient PDFs in the data directory."""
    patterns = [
        os.path.join(data_dir, "patient*.pdf"),
        os.path.join(data_dir, "Patient*.pdf"),
        os.path.join(data_dir, "*.pdf"),
    ]
    found = []
    seen = set()
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            # Skip the task description PDF
            if "task" in os.path.basename(path).lower() or \
               "dscribe" in os.path.basename(path).lower() or \
               "discharge_summary_agent" in os.path.basename(path).lower().replace(" ", "_"):
                continue
            if path not in seen:
                seen.add(path)
                found.append(path)
    return found


def run_patient(pdf_path: str, patient_id: str,
                agent: ClinicalAgent,
                memory_context: str = "") -> dict:
    """
    Run the agent on a single patient. Returns the final state.
    """
    rich_print(f"\n[bold cyan]Processing: {os.path.basename(pdf_path)}[/bold cyan]" if USE_RICH
               else f"\nProcessing: {os.path.basename(pdf_path)}")

    try:
        state = agent.run(pdf_path, patient_id=patient_id, memory_context=memory_context)
        return {"success": True, "state": state, "error": None}
    except Exception as e:
        print(f"❌ Agent failed for {pdf_path}: {e}")
        return {"success": False, "state": None, "error": str(e)}


def save_patient_outputs(patient_id: str, state: dict, output_dir: str):
    """Save all output files for a patient."""
    os.makedirs(output_dir, exist_ok=True)
    safe_id = patient_id.replace(" ", "_").replace("/", "_")

    # 1. Discharge Summary Markdown
    summary_path = os.path.join(output_dir, f"{safe_id}_discharge_summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(format_discharge_summary(state))
    print(f"  [OK] Saved: {summary_path}")

    # 2. Step Trace Markdown
    trace_path = os.path.join(output_dir, f"{safe_id}_trace.md")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write(format_trace(state["logs"]))
    print(f"  [OK] Saved: {trace_path}")

    # 3. Raw JSON (for analysis)
    json_path = os.path.join(output_dir, f"{safe_id}_summary_raw.json")
    summary_dict = state["summary"].model_dump()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2, default=str)
    print(f"  [OK] Saved: {json_path}")

    return summary_path, trace_path


def run_learning_loop(
    pdf_path: str, patient_id: str,
    doctor: SimulatedDoctor,
    optimizer: LearningOptimizer,
    n_iterations: int = 5,
    max_agent_iters: int = 3,
    output_dir: str = "output"
) -> dict:
    """
    Part 2: Run the learning loop.

    Each iteration:
    1. Run agent (with accumulated memory context)
    2. Doctor reviews and edits the draft
    3. Record the edit distance as reward signal
    4. Store correction in memory
    5. Inject memory into next run

    Returns the performance curve.
    """
    print(f"\n{'='*60}")
    print(f"  PART 2: LEARNING LOOP -- {n_iterations} iterations")
    print(f"{'='*60}")

    # Use a faster, smaller agent for the learning loop
    learning_agent = ClinicalAgent(max_iterations=max_agent_iters)
    results = []

    for i in range(n_iterations):
        print(f"\n  --- Learning Iteration {i+1}/{n_iterations} ---")

        # Get current memory context
        memory_context = optimizer.get_memory_context()
        if memory_context:
            print(f"  -> Injecting {len(optimizer.memory)} correction(s) into prompt")

        # Run agent
        result = run_patient(pdf_path, patient_id, learning_agent, memory_context)
        if not result["success"]:
            print(f"  [FAIL] Agent run failed in learning iteration {i+1}: {result['error']}")
            continue

        state = result["state"]
        draft = state["summary"]

        # Doctor reviews
        print(f"  -> Doctor reviewing draft...")
        corrected = doctor.review_draft(draft)
        edit_summary = doctor.get_edit_summary(draft, corrected)

        # Record feedback
        optimizer.add_feedback(draft, corrected, edit_summary)
        score = optimizer.metrics[-1]
        print(f"  -> Similarity score: {score:.4f} (1.0 = no edits needed)")

        if edit_summary:
            print(f"  -> Doctor made {len(edit_summary)} corrections: {list(edit_summary.keys())}")

        results.append({
            "iteration": i + 1,
            "similarity": score,
            "corrections": len(edit_summary)
        })

    # Save learning results
    curve = optimizer.get_performance_curve()
    stats = optimizer.get_stats_summary()

    learning_path = os.path.join(output_dir, "learning_loop_results.md")
    with open(learning_path, "w", encoding="utf-8") as f:
        f.write(f"# Learning Loop Results\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(stats)
        f.write(f"\n\n## Raw Metrics\n\n```json\n{json.dumps(curve, indent=2)}\n```\n")
    print(f"\n  [OK] Saved learning results: {learning_path}")

    return curve


def print_summary_table(results: list):
    """Print a summary table of all patients processed."""
    if USE_RICH:
        table = Table(title="Processing Results", show_header=True)
        table.add_column("Patient", style="cyan")
        table.add_column("Status", style="green")
        table.add_column("Pages", justify="right")
        table.add_column("Flags", justify="right", style="yellow")
        table.add_column("Conflicts", justify="right", style="red")

        for r in results:
            s = r.get("state", {})
            summary = s.get("summary") if s else None
            flags = len(summary.clinician_flags) if summary else "--"
            conflicts = len(summary.conflicts) if summary else "--"
            pages = len(summary.pages_processed) if summary else "--"
            status = "✅ Done" if r["success"] else "❌ Failed"
            table.add_row(r["patient_id"], status, str(pages), str(flags), str(conflicts))
        console.print(table)
    else:
        print("\n=== RESULTS ===")
        for r in results:
            print(f"  {r['patient_id']}: {'[OK]' if r['success'] else '[FAIL]'}")


def main():
    print("\n" + "="*70)
    print("  DISCHARGE SUMMARY AGENT -- Submission Pipeline")
    print("  Part 1: Structured extraction + Part 2: Learning loop")
    print("="*70)

    # Check API keys
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    xai_key = os.getenv("XAI_API_KEY", "").strip()

    if not any([groq_key, google_key, xai_key]):
        print("❌ No API keys found. Set GROQ_API_KEY, GOOGLE_API_KEY, or XAI_API_KEY in .env")
        sys.exit(1)

    if groq_key:
        print(f"  [OK] Using GROQ API (primary)")
    if google_key and len(google_key) > 20:
        print(f"  [OK] Using Google Gemini (available)")

    # Find patient PDFs
    patient_pdfs = find_patient_pdfs("data")
    if not patient_pdfs:
        print("❌ No patient PDFs found in data/. Please add PDFs named 'patient*.pdf'")
        sys.exit(1)

    print(f"\n  Found {len(patient_pdfs)} patient PDF(s):")
    for pdf in patient_pdfs:
        print(f"    - {pdf}")

    os.makedirs("output", exist_ok=True)

    # ---- PART 1: Run agent on all patients ----
    print(f"\n{'='*60}")
    print("  PART 1: Running discharge summary agent")
    print(f"{'='*60}")

    agent = ClinicalAgent(max_iterations=4)
    all_results = []

    for pdf_path in patient_pdfs:
        # Derive patient ID from filename
        patient_id = os.path.splitext(os.path.basename(pdf_path))[0].replace(" ", "_")
        result = run_patient(pdf_path, patient_id, agent)
        result["patient_id"] = patient_id
        result["pdf_path"] = pdf_path
        all_results.append(result)

        if result["success"]:
            summary_path, trace_path = save_patient_outputs(
                patient_id, result["state"], "output"
            )
            # Print quick summary
            state = result["state"]
            s = state["summary"]
            print(f"\n  Quick summary for {patient_id}:")
            print(f"    Patient: {s.patient_name}")
            print(f"    Diagnosis: {s.principal_diagnosis}")
            print(f"    Admission meds: {len(s.medications.admission_meds)}")
            print(f"    Discharge meds: {len(s.medications.discharge_meds)}")
            print(f"    Flags: {len(s.clinician_flags)}")
            print(f"    Conflicts detected: {len(s.conflicts)}")
        else:
            print(f"  ❌ Failed for {patient_id}: {result['error']}")

    # ---- PART 2: Learning loop (on first patient) ----
    successful = [r for r in all_results if r["success"]]
    if successful:
        first = successful[0]
        doctor = SimulatedDoctor(policy_name="strict_cardiology")
        optimizer = LearningOptimizer()

        curve = run_learning_loop(
            pdf_path=first["pdf_path"],
            patient_id=first["patient_id"],
            doctor=doctor,
            optimizer=optimizer,
            n_iterations=5,
            max_agent_iters=2,  # Faster for learning loop
            output_dir="output"
        )

        print(f"\n  Learning loop complete.")
        print(f"  Improvement: {curve.get('improvement_pct', 0):+.1f}%")
        print(f"  {curve.get('interpretation', '')}")

        # Run final improved agent
        print(f"\n  --- Running Final Agent with Memory Context ---")
        memory = optimizer.get_memory_context()
        final_result = run_patient(first["pdf_path"], first["patient_id"] + "_improved",
                                   agent, memory_context=memory)
        if final_result["success"]:
            save_patient_outputs(
                first["patient_id"] + "_improved", final_result["state"], "output"
            )

    # ---- Summary ----
    print_summary_table(all_results)
    print(f"\n✅ All outputs saved to output/")
    print(f"   Run: ls output/ or dir output to see all files")


if __name__ == "__main__":
    main()
