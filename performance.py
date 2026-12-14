"""
performance.py
---------------
Runs the SAME instruction workload through both predictors (2-bit and AI)
and computes/compares performance metrics:

    Accuracy            = Correct Predictions / Total Predictions * 100
    Misprediction Rate  = Wrong Predictions   / Total Predictions * 100
    Total Cycles        = actual simulated pipeline cycles (from pipeline.py),
                           which already includes branch misprediction penalties
    CPI                 = Total Cycles / Total Instructions

Nothing here is hard-coded -- every number comes out of the simulation.
"""

import copy

from pipeline import run_pipeline
from branch_predictor import TwoBitPredictor
from ai_predictor import AIBranchPredictor


def evaluate_predictor(instructions, predictor, penalty):
    """Run one predictor over a (deep) copy of the instruction stream."""
    instrs_copy = copy.deepcopy(instructions)
    result = run_pipeline(instrs_copy, predictor, penalty=penalty, record_table=False)

    total_branches = result["total_branches"]
    correct = result["correct_predictions"]
    wrong = result["mispredictions"]
    total_cycles = result["total_cycles"]
    total_instructions = result["total_instructions"]

    accuracy = (correct / total_branches * 100) if total_branches else 0.0
    mispred_rate = (wrong / total_branches * 100) if total_branches else 0.0
    cpi = (total_cycles / total_instructions) if total_instructions else 0.0

    return {
        "total_instructions": total_instructions,
        "total_branches": total_branches,
        "correct_predictions": correct,
        "wrong_predictions": wrong,
        "accuracy": accuracy,
        "misprediction_rate": mispred_rate,
        "total_cycles": total_cycles,
        "cpi": cpi,
        "branch_log": result["branch_log"],
    }


def compare_predictors(instructions, penalty=3, history_size=4, num_branch_sites=6):
    """
    Evaluate both the 2-bit predictor and the AI (logistic regression)
    predictor on the SAME instruction sequence, and return a comparison.
    """
    two_bit = TwoBitPredictor()
    ai = AIBranchPredictor(history_size=history_size, num_branch_sites=num_branch_sites)

    two_bit_result = evaluate_predictor(instructions, two_bit, penalty)
    ai_result = evaluate_predictor(instructions, ai, penalty)

    def pct_improvement(old, new):
        if old == 0:
            return 0.0
        return (old - new) / old * 100

    improvement = {
        "accuracy_improvement_points": ai_result["accuracy"] - two_bit_result["accuracy"],
        "cycle_reduction_percent": pct_improvement(two_bit_result["total_cycles"], ai_result["total_cycles"]),
        "cpi_improvement_percent": pct_improvement(two_bit_result["cpi"], ai_result["cpi"]),
    }

    return {
        "two_bit": two_bit_result,
        "ai": ai_result,
        "improvement": improvement,
    }


def format_report(comparison):
    """Build the plain-text final report shown in the spec."""
    tb = comparison["two_bit"]
    ai = comparison["ai"]
    imp = comparison["improvement"]

    lines = []
    lines.append("=" * 48)
    lines.append("AI BASED DYNAMIC BRANCH PREDICTION")
    lines.append("=" * 48)
    lines.append(f"Instructions Executed: {tb['total_instructions']}")
    lines.append(f"Total Branches:        {tb['total_branches']}")
    lines.append("")
    lines.append("---------------- AI PREDICTOR ----------------")
    lines.append(f"Correct Predictions:   {ai['correct_predictions']}")
    lines.append(f"Wrong Predictions:     {ai['wrong_predictions']}")
    lines.append(f"Accuracy:              {ai['accuracy']:.2f}%")
    lines.append(f"Misprediction Rate:    {ai['misprediction_rate']:.2f}%")
    lines.append(f"Total Cycles:          {ai['total_cycles']}")
    lines.append(f"CPI:                   {ai['cpi']:.3f}")
    lines.append("")
    lines.append("------------- 2-BIT PREDICTOR ---------------")
    lines.append(f"Correct Predictions:   {tb['correct_predictions']}")
    lines.append(f"Wrong Predictions:     {tb['wrong_predictions']}")
    lines.append(f"Accuracy:              {tb['accuracy']:.2f}%")
    lines.append(f"Misprediction Rate:    {tb['misprediction_rate']:.2f}%")
    lines.append(f"Total Cycles:          {tb['total_cycles']}")
    lines.append(f"CPI:                   {tb['cpi']:.3f}")
    lines.append("")
    lines.append("--------------- IMPROVEMENT ------------------")
    lines.append(f"Accuracy Improvement:  {imp['accuracy_improvement_points']:+.2f} points")
    lines.append(f"Cycle Reduction:       {imp['cycle_reduction_percent']:+.2f}%")
    lines.append(f"CPI Improvement:       {imp['cpi_improvement_percent']:+.2f}%")
    lines.append("=" * 48)
    return "\n".join(lines)


def make_comparison_figure(comparison):
    """
    Build a matplotlib Figure with 4 bar-chart subplots comparing the two
    predictors: Accuracy, Misprediction Rate, Total Cycles, CPI.
    Returned as a Figure object so the GUI can embed it with
    FigureCanvasTkAgg (kept separate from pyplot state for Tkinter safety).
    """
    from matplotlib.figure import Figure

    tb = comparison["two_bit"]
    ai = comparison["ai"]

    labels = ["2-Bit", "AI"]
    fig = Figure(figsize=(9, 7.2), dpi=100)

    metrics = [
        ("Accuracy (%)", [tb["accuracy"], ai["accuracy"]]),
        ("Misprediction Rate (%)", [tb["misprediction_rate"], ai["misprediction_rate"]]),
        ("Total Cycles", [tb["total_cycles"], ai["total_cycles"]]),
        ("CPI", [tb["cpi"], ai["cpi"]]),
    ]

    colors = ["#8899aa", "#3477eb"]
    for idx, (title, values) in enumerate(metrics, start=1):
        ax = fig.add_subplot(2, 2, idx)
        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.set_title(title, fontsize=10, pad=10)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        ax.tick_params(labelsize=9)
        # give extra headroom above the tallest bar so its value label
        # never collides with the title of the chart below it
        highest = max(values) if max(values) > 0 else 1
        ax.set_ylim(0, highest * 1.25)

    # generous spacing between the 2x2 subplots so nothing overlaps
    fig.subplots_adjust(hspace=0.55, wspace=0.35, top=0.94, bottom=0.06,
                         left=0.09, right=0.97)
    return fig


if __name__ == "__main__":
    from dataset import generate_instructions

    instrs = generate_instructions(300, branch_frequency=0.3, seed=123)
    comparison = compare_predictors(instrs, penalty=3, history_size=4)
    print(format_report(comparison))