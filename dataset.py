"""
dataset.py
----------
Generates a simulated instruction stream for the pipeline + branch predictor
to run on. No external dataset is used -- everything is created
programmatically, as required by the project spec.

Design note on branch outcomes:
    If branch outcomes were pure coin-flips, NO predictor (2-bit or AI)
    could ever do better than ~50%, because there would be no pattern to
    learn. Real programs are not random -- loops and conditionals tend to
    repeat the same direction many times in a row ("branch locality").
    We model that here with a simple Markov process per branch *site*:
    each static branch has a "persistence" probability of repeating its
    previous outcome. This gives both predictors something real to learn,
    exactly like a real 2-bit counter or a real branch-history table would
    exploit in hardware.
"""

import random


NON_BRANCH_OPS = ["ADD", "SUB", "LOAD", "STORE"]
BRANCH_OPS = ["BEQ", "BNE"]


def generate_instructions(num_instructions, branch_frequency=0.3,
                           num_branch_sites=6, seed=None):
    """
    Generate a list of instruction dictionaries.

    Parameters
    ----------
    num_instructions : int      total instructions to generate
    branch_frequency : float    probability (0-1) that a given instruction
                                 is a branch (BEQ/BNE)
    num_branch_sites : int      number of distinct static branch locations
                                 being simulated (like distinct PC values /
                                 loop sites in a real program)
    seed : int or None          RNG seed, for reproducible runs

    Returns
    -------
    list of dict, each instruction has:
        label            : "I1", "I2", ...
        text             : human readable instruction text
        is_branch        : bool
        branch_site      : int or None  (which static branch this is)
        actual_outcome   : 1 (Taken) / 0 (Not Taken) / None for non-branches
    """
    if num_instructions <= 0:
        raise ValueError("num_instructions must be a positive integer")
    if not (0.0 <= branch_frequency <= 1.0):
        raise ValueError("branch_frequency must be between 0 and 1")
    if num_branch_sites <= 0:
        raise ValueError("num_branch_sites must be a positive integer")

    rng = random.Random(seed)

    # Each branch "site" gets its own persistence tendency and starting bias,
    # simulating different loops/conditionals with different behaviour.
    site_last_outcome = {s: rng.choice([0, 1]) for s in range(num_branch_sites)}
    site_persistence = {s: rng.uniform(0.65, 0.92) for s in range(num_branch_sites)}

    instructions = []
    for idx in range(num_instructions):
        label = f"I{idx + 1}"

        if rng.random() < branch_frequency:
            site = rng.randrange(num_branch_sites)
            branch_type = rng.choice(BRANCH_OPS)
            persistence = site_persistence[site]
            last = site_last_outcome[site]

            # Outcome repeats the last outcome for this site with
            # probability `persistence`, otherwise flips.
            outcome = last if rng.random() < persistence else 1 - last
            site_last_outcome[site] = outcome

            r1, r2 = rng.randrange(1, 8), rng.randrange(1, 8)
            text = f"{branch_type} R{r1},R{r2},TARGET{site}"

            instructions.append({
                "label": label,
                "text": text,
                "is_branch": True,
                "branch_site": site,
                "actual_outcome": outcome,
            })
        else:
            op = rng.choice(NON_BRANCH_OPS)
            if op in ("ADD", "SUB"):
                r1, r2, r3 = (rng.randrange(1, 8) for _ in range(3))
                text = f"{op} R{r1},R{r2},R{r3}"
            else:  # LOAD / STORE
                r1, r2 = rng.randrange(1, 8), rng.randrange(1, 8)
                offset = rng.randrange(0, 64)
                text = f"{op} R{r1},[R{r2}+{offset}]"

            instructions.append({
                "label": label,
                "text": text,
                "is_branch": False,
                "branch_site": None,
                "actual_outcome": None,
            })

    return instructions


if __name__ == "__main__":
    # quick manual sanity check when run directly
    instrs = generate_instructions(20, branch_frequency=0.35, seed=42)
    for i in instrs:
        tag = f"[site {i['branch_site']} -> {'T' if i['actual_outcome'] else 'NT'}]" if i["is_branch"] else ""
        print(f"{i['label']:4s} {i['text']:28s} {tag}")
