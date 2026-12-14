"""
main.py
-------
Tkinter GUI entry point for the AI-Based Dynamic Branch Prediction project.

Layout:
  Section 1 (top)     - Simulation Controls
  Section 2 (left)    - Pipeline Visualization (animated cycle-by-cycle table)
  Section 3 (right)   - Branch Prediction Display (latest branch detail)
  Section 4 (bottom)  - Performance Results (2-bit vs AI table + graphs)

Run with:  python main.py
"""

import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from dataset import generate_instructions
from branch_predictor import TwoBitPredictor
from ai_predictor import AIBranchPredictor
from pipeline import run_pipeline, FLUSH, BUBBLE
from performance import compare_predictors, make_comparison_figure

NUM_BRANCH_SITES = 6          # number of distinct simulated branch locations
VISUAL_INSTRUCTION_CAP = 40   # keep the animated pipeline view readable
ANIMATION_DELAY_MS = 140      # speed of the pipeline-cycle animation


class BranchPredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Based Dynamic Branch Prediction for Pipelined Processor")
        self.root.geometry("1300x980")
        self.root.minsize(1150, 820)

        self.instructions = []
        self.cycle_table = []
        self.branch_log = []
        self._animation_job = None
        self._chart_canvas = None

        self._build_controls()
        self._build_pipeline_and_branch_panels()
        self._build_performance_panel()

    # ------------------------------------------------------------------
    # Section 1: Simulation Controls
    # ------------------------------------------------------------------
    def _build_controls(self):
        frame = ttk.LabelFrame(self.root, text="AI BASED DYNAMIC BRANCH PREDICTION - Simulation Controls")
        frame.pack(fill="x", padx=10, pady=8)

        ttk.Label(frame, text="Number of Instructions:").grid(row=0, column=0, padx=5, pady=6, sticky="e")
        self.instr_var = tk.StringVar(value="1000")
        ttk.Entry(frame, textvariable=self.instr_var, width=10).grid(row=0, column=1, padx=5)

        ttk.Label(frame, text="Branch Frequency (%):").grid(row=0, column=2, padx=5, sticky="e")
        self.freq_var = tk.StringVar(value="30")
        ttk.Entry(frame, textvariable=self.freq_var, width=10).grid(row=0, column=3, padx=5)

        ttk.Label(frame, text="History Size:").grid(row=0, column=4, padx=5, sticky="e")
        self.history_var = tk.StringVar(value="4")
        ttk.Entry(frame, textvariable=self.history_var, width=6).grid(row=0, column=5, padx=5)

        ttk.Label(frame, text="Branch Penalty (cycles):").grid(row=0, column=6, padx=5, sticky="e")
        self.penalty_var = tk.StringVar(value="3")
        ttk.Entry(frame, textvariable=self.penalty_var, width=6).grid(row=0, column=7, padx=5)

        ttk.Label(frame, text="Live Pipeline View Uses:").grid(row=1, column=0, padx=5, pady=6, sticky="e")
        self.live_predictor_var = tk.StringVar(value="AI Predictor")
        ttk.Combobox(frame, textvariable=self.live_predictor_var, width=16, state="readonly",
                     values=["AI Predictor", "2-Bit Predictor"]).grid(row=1, column=1, padx=5, sticky="w")

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(frame, textvariable=self.status_var, foreground="#2255aa").grid(
            row=1, column=2, columnspan=4, sticky="w", padx=5)

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=1, column=6, columnspan=2, padx=5, pady=4)
        ttk.Button(btn_frame, text="START SIMULATION", command=self.start_simulation).pack(side="left", padx=4)
        ttk.Button(btn_frame, text="RESET", command=self.reset_simulation).pack(side="left", padx=4)

    # ------------------------------------------------------------------
    # Section 2 & 3: Pipeline Visualization + Branch Prediction Display
    # ------------------------------------------------------------------
    def _build_pipeline_and_branch_panels(self):
        container = ttk.Frame(self.root)
        container.pack(fill="both", expand=False, padx=10, pady=4)

        # --- Pipeline visualization (left) ---
        pipe_frame = ttk.LabelFrame(container, text="Pipeline Visualization (IF / ID / EX / MEM / WB)")
        pipe_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))

        columns = ("cycle", "IF", "ID", "EX", "MEM", "WB")
        self.pipeline_tree = ttk.Treeview(pipe_frame, columns=columns, show="headings", height=10)
        for col in columns:
            width = 60 if col == "cycle" else 90
            self.pipeline_tree.heading(col, text=col.upper() if col != "cycle" else "Cycle")
            self.pipeline_tree.column(col, width=width, anchor="center")
        self.pipeline_tree.pack(fill="both", expand=True, side="left")

        pipe_scroll = ttk.Scrollbar(pipe_frame, orient="vertical", command=self.pipeline_tree.yview)
        self.pipeline_tree.configure(yscrollcommand=pipe_scroll.set)
        pipe_scroll.pack(side="right", fill="y")

        self.pipeline_tree.tag_configure("flush", background="#ffd6d6")
        self.pipeline_tree.tag_configure("bubble", background="#f0f0f0")

        # --- Branch prediction display (right) ---
        branch_frame = ttk.LabelFrame(container, text="Branch Prediction Display")
        branch_frame.pack(side="left", fill="both", padx=(5, 0))
        branch_frame.configure(width=320)

        self.branch_text = tk.Text(branch_frame, width=42, height=16, state="disabled",
                                    font=("Consolas", 10))
        self.branch_text.pack(fill="both", expand=True, padx=4, pady=4)

    def _set_branch_display(self, text, is_mispredict=False):
        self.branch_text.configure(state="normal")
        self.branch_text.delete("1.0", "end")
        self.branch_text.insert("1.0", text)
        self.branch_text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Section 4: Performance Results
    # ------------------------------------------------------------------
    def _build_performance_panel(self):
        frame = ttk.LabelFrame(self.root, text="Performance Results (full workload, both predictors)")
        frame.pack(fill="both", expand=True, padx=10, pady=8)

        left = ttk.Frame(frame)
        left.pack(side="left", fill="y", padx=6, pady=6)

        self.report_text = tk.Text(left, width=44, height=24, font=("Consolas", 10))
        self.report_text.pack(fill="y", expand=True)
        self.report_text.insert("1.0", "Run a simulation to see performance results here.")
        self.report_text.configure(state="disabled")

        self.chart_container = ttk.Frame(frame)
        self.chart_container.pack(side="left", fill="both", expand=True, padx=6, pady=6)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _read_inputs(self):
        try:
            num_instructions = int(self.instr_var.get())
            if num_instructions <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("Number of Instructions must be a positive integer.")

        try:
            freq_pct = float(self.freq_var.get())
            if not (0 <= freq_pct <= 100):
                raise ValueError
        except ValueError:
            raise ValueError("Branch Frequency must be a number between 0 and 100.")

        try:
            history_size = int(self.history_var.get())
            if history_size <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("History Size must be a positive integer.")

        try:
            penalty = int(self.penalty_var.get())
            if penalty < 0:
                raise ValueError
        except ValueError:
            raise ValueError("Branch Penalty must be a non-negative integer.")

        return num_instructions, freq_pct / 100.0, history_size, penalty

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def start_simulation(self):
        if self._animation_job is not None:
            self.root.after_cancel(self._animation_job)
            self._animation_job = None

        try:
            num_instructions, freq, history_size, penalty = self._read_inputs()
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))
            return

        self.status_var.set("Generating instructions...")
        self.root.update_idletasks()

        self.instructions = generate_instructions(
            num_instructions, branch_frequency=freq,
            num_branch_sites=NUM_BRANCH_SITES, seed=None)

        # ---- Section 2/3: live animated pipeline view on a small subset ----
        self.status_var.set("Running live pipeline visualization...")
        self.root.update_idletasks()

        visual_slice = self.instructions[:min(VISUAL_INSTRUCTION_CAP, len(self.instructions))]
        if self.live_predictor_var.get() == "AI Predictor":
            live_predictor = AIBranchPredictor(history_size=history_size, num_branch_sites=NUM_BRANCH_SITES)
        else:
            live_predictor = TwoBitPredictor()

        import copy
        live_result = run_pipeline(copy.deepcopy(visual_slice), live_predictor,
                                    penalty=penalty, record_table=True)
        self.cycle_table = live_result["cycle_table"]
        self.branch_log = live_result["branch_log"]

        self.pipeline_tree.delete(*self.pipeline_tree.get_children())
        self._animate_cycle_table(0)

        # ---- Section 4: full performance comparison over ALL instructions ----
        self.status_var.set("Computing performance comparison (2-bit vs AI)...")
        self.root.update_idletasks()

        try:
            comparison = compare_predictors(self.instructions, penalty=penalty,
                                             history_size=history_size,
                                             num_branch_sites=NUM_BRANCH_SITES)
        except Exception as exc:  # pragma: no cover - defensive UI guard
            messagebox.showerror("Simulation Error", f"Something went wrong: {exc}")
            self.status_var.set("Error during simulation.")
            return

        self._show_report(comparison)
        self._show_chart(comparison)

        self.status_var.set(f"Done. {num_instructions} instructions, "
                             f"{comparison['two_bit']['total_branches']} branches simulated.")

    def _animate_cycle_table(self, index):
        """Reveal the pipeline cycle table one row at a time for a nice
        'running simulation' effect, and update the branch panel whenever
        a branch resolves on that cycle."""
        if index >= len(self.cycle_table):
            return

        row = self.cycle_table[index]
        tags = ()
        if FLUSH in (row["IF"], row["ID"], row["EX"], row["MEM"], row["WB"]):
            tags = ("flush",)
        elif BUBBLE in (row["IF"], row["ID"], row["EX"], row["MEM"], row["WB"]):
            tags = ("bubble",)

        self.pipeline_tree.insert("", "end", values=(
            row["cycle"], row["IF"], row["ID"], row["EX"], row["MEM"], row["WB"]), tags=tags)
        self.pipeline_tree.yview_moveto(1.0)

        # did a branch resolve on this exact cycle? update the branch panel
        for b in self.branch_log:
            if b["cycle"] == row["cycle"]:
                self._display_branch_record(b)
                break

        self._animation_job = self.root.after(
            ANIMATION_DELAY_MS, lambda: self._animate_cycle_table(index + 1))

    def _display_branch_record(self, record):
        status = "CORRECT" if record["correct"] else "MISPREDICTION"
        pred_label = "TAKEN" if record["prediction"] == 1 else "NOT TAKEN"
        actual_label = "TAKEN" if record["actual"] == 1 else "NOT TAKEN"

        lines = [
            f"Branch Instruction: {record['text']}",
            "",
            f"Branch History: {record['branch_history_str']}",
            "",
            f"Prediction: {pred_label}",
            f"Actual:     {actual_label}",
            f"Status:     {status}",
        ]
        if not record["correct"]:
            lines += ["", "Pipeline Flush: YES", f"Penalty applied: see Branch Penalty setting"]
        else:
            lines += ["", "Pipeline Flush: NO"]

        self._set_branch_display("\n".join(lines))

    def _show_report(self, comparison):
        from performance import format_report
        report = format_report(comparison)
        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", report)
        self.report_text.configure(state="disabled")

    def _show_chart(self, comparison):
        if self._chart_canvas is not None:
            self._chart_canvas.get_tk_widget().destroy()
            self._chart_canvas = None

        fig = make_comparison_figure(comparison)
        canvas = FigureCanvasTkAgg(fig, master=self.chart_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._chart_canvas = canvas

    def reset_simulation(self):
        if self._animation_job is not None:
            self.root.after_cancel(self._animation_job)
            self._animation_job = None

        self.instructions = []
        self.cycle_table = []
        self.branch_log = []

        self.pipeline_tree.delete(*self.pipeline_tree.get_children())
        self._set_branch_display("No branch executed yet.")

        self.report_text.configure(state="normal")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", "Run a simulation to see performance results here.")
        self.report_text.configure(state="disabled")

        if self._chart_canvas is not None:
            self._chart_canvas.get_tk_widget().destroy()
            self._chart_canvas = None

        self.instr_var.set("1000")
        self.freq_var.set("30")
        self.history_var.set("4")
        self.penalty_var.set("3")
        self.status_var.set("Reset. Ready.")


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except Exception:
        pass
    app = BranchPredictionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()