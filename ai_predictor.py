"""
ai_predictor.py
----------------
AI-based dynamic branch predictor using Logistic Regression (scikit-learn).

How it works
------------
1. Branch HISTORY: for every branch *site* we keep a short local history
   register -- the last `history_size` outcomes for that specific branch
   (e.g. "1101"). This is analogous to a real Pattern History Table.

2. FEATURES: the input vector given to the logistic regression model is:
       [ one-hot(site) ,  history bits for that site ]
   The one-hot part tells the model *which* branch this is, and the
   history bits tell it the recent pattern at that branch -- similar to
   how real 2-level adaptive predictors combine PC + history.

3. DYNAMIC LEARNING / NO DATA LEAKAGE: the model only ever predicts using
   information that is available *before* the current branch's outcome is
   known. The actual outcome is revealed only *after* prediction, at which
   point it is added to the training set and the model is periodically
   retrained (every `retrain_every` new samples) so it keeps adapting as
   the program runs -- this is what makes it "dynamic".

4. COLD START: until enough labelled samples exist to fit a model (and
   until both classes 0/1 have been seen), the predictor falls back to a
   simple majority-vote over the current history bits.
"""

from collections import deque, defaultdict
from sklearn.linear_model import LogisticRegression

NOT_TAKEN, TAKEN = 0, 1


class AIBranchPredictor:
    def __init__(self, history_size=4, num_branch_sites=6,
                 retrain_every=2, min_samples_to_train=6):
        self.history_size = history_size
        self.num_branch_sites = num_branch_sites
        self.retrain_every = retrain_every
        self.min_samples_to_train = min_samples_to_train

        # per-site local history register, e.g. deque([1,1,0,1])
        self.site_history = defaultdict(lambda: deque([0] * history_size, maxlen=history_size))

        self.training_X = []
        self.training_y = []
        self.model = LogisticRegression(max_iter=1000)
        self.trained = False
        self._samples_since_retrain = 0

    # ------------------------------------------------------------------
    def _history_string(self, site):
        return "".join(str(b) for b in self.site_history[site])

    def _feature_vector(self, site):
        one_hot = [0] * self.num_branch_sites
        if 0 <= site < self.num_branch_sites:
            one_hot[site] = 1
        history_bits = list(self.site_history[site])
        return one_hot + history_bits

    # ------------------------------------------------------------------
    def predict(self, instr):
        """
        Predict TAKEN(1) / NOT TAKEN(0) for this branch, using only
        information known so far (no peeking at instr['actual_outcome']).
        Also stashes the feature vector + history string onto the
        instruction dict so the GUI can display "Branch History: 1101".
        """
        site = instr["branch_site"]
        features = self._feature_vector(site)
        instr["_ai_features"] = features
        instr["branch_history_str"] = self._history_string(site)

        if self.trained:
            pred = int(self.model.predict([features])[0])
        else:
            # Cold-start fallback: majority vote of this site's history
            history_bits = self.site_history[site]
            ones = sum(history_bits)
            pred = TAKEN if ones >= (len(history_bits) / 2) else NOT_TAKEN

        instr["prediction_source"] = "logistic_regression" if self.trained else "fallback_majority"
        return pred

    def update(self, instr, actual_outcome):
        """Reveal the real outcome: learn from it and update history."""
        site = instr["branch_site"]
        features = instr.get("_ai_features", self._feature_vector(site))

        self.training_X.append(features)
        self.training_y.append(actual_outcome)
        self._samples_since_retrain += 1

        # shift the new true outcome into this site's local history
        self.site_history[site].append(actual_outcome)

        # Retrain periodically once we have enough data of both classes.
        enough_data = len(self.training_y) >= self.min_samples_to_train
        time_to_retrain = self._samples_since_retrain >= self.retrain_every
        both_classes_seen = len(set(self.training_y)) > 1

        if enough_data and time_to_retrain and both_classes_seen:
            self.model.fit(self.training_X, self.training_y)
            self.trained = True
            self._samples_since_retrain = 0

    def reset(self):
        self.__init__(self.history_size, self.num_branch_sites,
                       self.retrain_every, self.min_samples_to_train)


if __name__ == "__main__":
    # quick sanity test on a strongly-patterned branch site
    import random
    rng = random.Random(1)
    ai = AIBranchPredictor(history_size=4, num_branch_sites=1, retrain_every=5, min_samples_to_train=10)
    last = 0
    correct = 0
    total = 60
    for i in range(total):
        outcome = last if rng.random() < 0.85 else 1 - last
        instr = {"branch_site": 0}
        pred = ai.predict(instr)
        if i >= 15:  # give it time to warm up
            correct += int(pred == outcome)
        ai.update(instr, outcome)
        last = outcome
    print(f"Accuracy after warmup: {correct}/{total-15} = {correct/(total-15):.2%}")
