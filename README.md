# AI Based Dynamic Branch Prediction for Pipelined Processor

A **software simulation** (no physical hardware) of a 5-stage pipelined
processor with two branch predictors — a traditional **2-bit saturating
counter** and an **AI predictor (Logistic Regression, scikit-learn)** — so
their performance can be measured and compared side by side.

---

## 1. Project Structure

```
AI_Branch_Prediction/
│
├── main.py               # Tkinter GUI entry point
├── pipeline.py            # 5-stage pipeline (IF/ID/EX/MEM/WB) + flush logic
├── branch_predictor.py    # Traditional 2-bit dynamic branch predictor
├── ai_predictor.py        # AI (Logistic Regression) branch predictor
├── performance.py         # Accuracy / misprediction / cycles / CPI + graphs
├── dataset.py              # Generates instructions + branch outcomes
├── requirements.txt
└── README.md
```

## 2. Installation

Requires **Python 3.9+**.

```bash
cd AI_Branch_Prediction
pip install -r requirements.txt
```

`tkinter` ships with most Python installations. On some Linux distros it
needs to be installed separately:

```bash
sudo apt install python3-tk
```

## 3. Running the project

```bash
python main.py
```

This opens the GUI. Fill in the simulation controls and click
**START SIMULATION**.

You can also run/test each module on its own from the command line
(each file has a small `if __name__ == "__main__":` demo at the bottom):

```bash
python dataset.py            # print a sample generated instruction stream
python branch_predictor.py   # sanity-check the 2-bit predictor
python ai_predictor.py       # sanity-check the AI predictor's learning
python pipeline.py           # print a small pipeline cycle table
python performance.py        # print a full 2-bit vs AI comparison report
```

## 4. How the simulation works

### Instruction stream (`dataset.py`)
Instructions (`ADD`, `SUB`, `LOAD`, `STORE`, `BEQ`, `BNE`) are generated
programmatically — no external dataset is needed. Each branch belongs to
one of a handful of simulated "branch sites" (like distinct loops /
`if`-statements in a real program), and each site has its own tendency to
repeat its previous outcome (a simple Markov process). This mirrors real
program behaviour: branches are *not* random coin flips, they have
learnable patterns, which is exactly what both predictors try to exploit.

### 5-stage pipeline (`pipeline.py`)
A classic `IF → ID → EX → MEM → WB` pipeline is simulated cycle by cycle.
- The predictor makes its prediction the moment a branch is **fetched**
  (`IF`), and the pipeline speculatively continues.
- Two cycles later, when that branch reaches `EX`, the real outcome is
  revealed and compared to the prediction.
- **On a misprediction:** the wrong-path instructions sitting in `IF`/`ID`
  are flushed (shown as bubbles), re-queued for later, and a configurable
  **branch penalty** (in cycles) is charged before fetching resumes.
- No instructions are ever lost — mispredictions cost *time* (cycles),
  which is what shows up in the CPI.

### Traditional predictor (`branch_predictor.py`)
A standard 2-bit saturating counter **per branch site**
(Strongly/Weakly × Not-Taken/Taken), the textbook baseline.

### AI predictor (`ai_predictor.py`)
Uses **scikit-learn's `LogisticRegression`**. Its input features are the
branch site (one-hot) plus that site's recent history bits (e.g. `1101`).
It predicts using only information available *before* the current
branch's outcome is known (no data leakage), then — once the real outcome
is revealed — adds `(features, outcome)` to its training set and
periodically **retrains**, so it keeps adapting as the simulation runs
(this is the "dynamic learning" part). Early on it falls back to a simple
majority-vote over recent history until it has enough labelled examples.

> **Note on accuracy:** because the AI model needs data to learn from, it
> typically starts out no better (sometimes worse) than the 2-bit
> predictor on very small runs (e.g. under ~200 instructions). With the
> default 1000 instructions it may **outperform** the 2-bit predictor,
> since it can combine longer history with per-branch identity. The result
> depends on the randomly generated workload, so this is not guaranteed
> for every run. All numbers are calculated live from the simulation;
> nothing is hard-coded.

### Performance comparison (`performance.py`)
Both predictors are run on **an identical copy of the same instruction
stream** (same random branch outcomes) so the comparison is fair. It
computes Accuracy, Misprediction Rate, Total Cycles (from the actual
simulated pipeline, including flush penalties), and CPI = Total Cycles /
Total Instructions, and renders a 4-panel bar-chart comparison with
`matplotlib`.

## 5. GUI overview (`main.py`)

1. **Simulation Controls** — number of instructions, branch frequency,
   branch history size, branch penalty, which predictor drives the live
   pipeline view, Start/Reset.
2. **Pipeline Visualization** — an animated cycle-by-cycle table of the
   first ~40 instructions (kept small so it's actually readable), with
   flushed cycles/bubbles highlighted.
3. **Branch Prediction Display** — details of the most recently resolved
   branch: instruction, history, prediction, actual result, correct /
   misprediction status, and whether a flush occurred.
4. **Performance Results** — the full text report plus bar charts
   comparing the 2-bit and AI predictors, computed over the **entire**
   instruction stream (not just the animated slice).

## 6. Configurable parameters

| Control              | Meaning                                              |
|-----------------------|-------------------------------------------------------|
| Number of Instructions | Total instructions in the simulated program          |
| Branch Frequency (%)  | Probability any given instruction is a branch          |
| History Size           | Length of the local branch-history register (bits)   |
| Branch Penalty         | Cycles charged per misprediction                      |

Invalid inputs (non-numeric, out of range) show an error dialog instead of
crashing the app.
