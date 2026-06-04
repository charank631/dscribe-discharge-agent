"""
Learning Optimizer -- Part 2 of the assignment.

Mechanism: Correction Memory (few-shot injection)

How it works:
1. Collect (draft, edited) pairs from the SimulatedDoctor
2. Store specific corrections the doctor made (what was WRONG and what was RIGHT)
3. Inject these corrections into the agent's extraction prompt as "examples"
4. This is a lightweight alternative to fine-tuning: prompt-based few-shot learning

Why this approach:
- Cold-start friendly: works with as few as 1 example
- No training infrastructure needed
- Directly interpretable: you can see what corrections are being injected
- Safe: corrections are factual examples, not hallucinated text

Limitations (discussed in README):
- Style mimicry risk: agent may learn to "sound like the doctor" without improving accuracy
- Limited to patterns in the training set
- No statistical guarantee of generalization
"""

import json
from typing import List, Dict, Optional, Tuple
from agent.state import DischargeSummary
from learning.reviewer import calculate_edit_distance, calculate_section_accuracy


class LearningOptimizer:
    """
    Accumulates correction examples and generates prompt context for the agent.
    """

    def __init__(self, max_memory: int = 10):
        self.memory: List[Dict] = []          # Stored corrections
        self.metrics: List[float] = []         # Edit distance per iteration
        self.section_metrics: List[Dict] = []  # Per-section accuracy
        self.max_memory = max_memory

    def add_feedback(self, draft: DischargeSummary,
                     edited: DischargeSummary,
                     edit_summary: Optional[Dict] = None):
        """
        Record a doctor correction.

        Args:
            draft: The agent's original draft
            edited: The doctor-corrected version
            edit_summary: Optional dict of {field: {before, after}} changes
        """
        # Compute metrics (Pydantic v2 compatible)
        similarity = calculate_edit_distance(draft, edited)
        section_acc = calculate_section_accuracy(draft, edited)

        self.metrics.append(similarity)
        self.section_metrics.append(section_acc)

        # Build correction memory entry
        corrections = edit_summary or {}

        # If no edit_summary provided, auto-detect changes
        if not corrections:
            for field in ["principal_diagnosis", "follow_up_instructions",
                          "discharge_condition", "allergies", "pending_results"]:
                dv = str(getattr(draft, field, "") or "")
                ev = str(getattr(edited, field, "") or "")
                if dv != ev and ev not in ("MISSING", "", "[]"):
                    corrections[field] = {"before": dv[:300], "after": ev[:300]}

        if corrections:
            entry = {
                "iteration": len(self.metrics),
                "similarity_score": similarity,
                "corrections": corrections
            }
            self.memory.append(entry)
            # Keep only the most recent/useful examples
            if len(self.memory) > self.max_memory:
                # Keep highest-reward entries (most different = most to learn from)
                self.memory.sort(key=lambda x: x["similarity_score"])
                self.memory = self.memory[:self.max_memory]

    def get_memory_context(self) -> str:
        """
        Generate a prompt context string from accumulated corrections.
        This is injected into the agent's extraction prompt.

        The agent will see: "In past extractions, the following corrections were needed:"
        and adjust its output accordingly.
        """
        if not self.memory:
            return ""

        lines = [
            "## ⚡ Correction Memory (from past clinician edits -- apply these improvements):",
            ""
        ]

        # Use 3 most informative corrections
        useful = sorted(self.memory, key=lambda x: x["similarity_score"])[:3]

        for entry in useful:
            lines.append(f"### Clinician correction (similarity was {entry['similarity_score']:.2f}):")
            for field, change in entry["corrections"].items():
                lines.append(f"- **{field}**: `{change['before'][:100]}` -> `{change['after'][:100]}`")
            lines.append("")

        lines.append("Apply these patterns: be more specific in diagnoses, always extract follow-up plans, note pending labs explicitly.")

        return "\n".join(lines)

    def get_performance_curve(self) -> Dict:
        """
        Return before/after metrics for reporting.
        """
        if len(self.metrics) < 2:
            return {
                "iterations": len(self.metrics),
                "metrics": self.metrics,
                "improvement": 0.0,
                "message": "Need at least 2 iterations to show improvement"
            }

        baseline = self.metrics[0]
        final = self.metrics[-1]
        improvement = final - baseline  # Higher similarity = less editing needed

        return {
            "iterations": len(self.metrics),
            "baseline_similarity": round(baseline, 4),
            "final_similarity": round(final, 4),
            "improvement": round(improvement, 4),
            "improvement_pct": round(improvement * 100, 2),
            "metrics": [round(m, 4) for m in self.metrics],
            "section_metrics": self.section_metrics,
            "interpretation": (
                f"Edit distance similarity improved from {baseline:.2%} to {final:.2%} "
                f"({improvement * 100:+.1f}% change). "
                f"{'✅ Improvement detected' if improvement > 0 else '⚠️ No improvement -- check correction memory'}"
            )
        }

    def get_stats_summary(self) -> str:
        """Human-readable performance summary."""
        curve = self.get_performance_curve()
        lines = [
            "## Part 2: Learning Loop Results",
            "",
            f"- **Iterations:** {curve['iterations']}",
            f"- **Baseline similarity:** {curve.get('baseline_similarity', 'N/A'):.2%}",
            f"- **Final similarity:** {curve.get('final_similarity', 'N/A'):.2%}",
            f"- **Improvement:** {curve.get('improvement_pct', 0):+.1f}%",
            "",
            f"**Interpretation:** {curve.get('interpretation', '')}",
            "",
            "### Per-iteration similarity scores:",
        ]
        for i, score in enumerate(curve.get("metrics", []), 1):
            bar = "█" * int(score * 20)
            lines.append(f"  Iteration {i}: {score:.4f} [{bar}]")

        lines.append("")
        lines.append("### Limitations:")
        lines.append("- Style mimicry risk: agent may learn doctor's phrasing without medical improvement")
        lines.append("- Cold-start: first 1-2 iterations have no memory to draw from")
        lines.append("- Simulated doctor policy is fixed -- real doctors vary")
        lines.append("- Optimizing similarity may reward vagueness over clinical accuracy")

        return "\n".join(lines)
