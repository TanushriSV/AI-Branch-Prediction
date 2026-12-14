"""
branch_predictor.py
--------------------
Classic 2-bit dynamic (saturating counter) branch predictor.

Each static branch "site" (like a distinct PC / loop location) gets its
own 2-bit saturating counter with 4 states:

    0 = Strongly Not Taken
    1 = Weakly    Not Taken
    2 = Weakly    Taken
    3 = Strongly  Taken

Prediction rule: predict TAKEN if counter >= 2, else NOT TAKEN.
Update rule: on an actual TAKEN outcome, increment counter (max 3);
             on an actual NOT TAKEN outcome, decrement counter (min 0).

This "2-bit saturating counter" is the standard baseline used in every
computer architecture textbook (Hennessy & Patterson) and is what our
AI predictor will be compared against.
"""

NOT_TAKEN, TAKEN = 0, 1

STRONGLY_NOT_TAKEN = 0
WEAKLY_NOT_TAKEN = 1
WEAKLY_TAKEN = 2
STRONGLY_TAKEN = 3


class TwoBitPredictor:
    def __init__(self, initial_state=WEAKLY_NOT_TAKEN):
        # one independent 2-bit counter per branch site, created lazily
        self._initial_state = initial_state
        self.counters = {}

    def _get_counter(self, site):
        if site not in self.counters:
            self.counters[site] = self._initial_state
        return self.counters[site]

    def predict(self, instr):
        """Return 1 (Taken) or 0 (Not Taken) for this branch instruction."""
        site = instr["branch_site"]
        state = self._get_counter(site)
        return TAKEN if state >= WEAKLY_TAKEN else NOT_TAKEN

    def update(self, instr, actual_outcome):
        """Adjust the saturating counter towards the actual outcome."""
        site = instr["branch_site"]
        state = self._get_counter(site)
        if actual_outcome == TAKEN:
            state = min(STRONGLY_TAKEN, state + 1)
        else:
            state = max(STRONGLY_NOT_TAKEN, state - 1)
        self.counters[site] = state

    def reset(self):
        self.counters = {}

    def state_label(self, site):
        names = {0: "Strongly NT", 1: "Weakly NT", 2: "Weakly T", 3: "Strongly T"}
        return names[self._get_counter(site)]


if __name__ == "__main__":
    # quick sanity test: a branch that is always taken should converge to
    # "Strongly Taken" and start predicting correctly after 2 mistakes.
    p = TwoBitPredictor()
    fake_instr = {"branch_site": 0}
    for i in range(6):
        pred = p.predict(fake_instr)
        actual = 1
        print(f"step {i}: state={p.state_label(0)} predict={pred} actual={actual}")
        p.update(fake_instr, actual)
