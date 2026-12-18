"""
drift_guard.py - the DriftGuard model.

Author: Bailey Khor
Design and methods: Bailey Khor (trees as learned patterns, Wilson interval, Shewhart and
EWMA charts, pass mark max(0.5, 2p/(1+p)), tested on every dataset).
Code: Assist and design with Claude help.

How it works, in one batch:
  1. predict the batch;  
  2. when labels arrive, score every tree (or its agreement with the majority vote);  
  3. count the share of trees that pass the pass mark;  
  4. compare that share with the Shewhart limit and the average tree score with the EWMA limit;  
  5. keep the model, or retrain it on all labelled data so far.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# Label value meaning "this row has no label yet".
NO_LABEL = -1


@dataclass
class UpdateReport:
    """What happened on one batch: its score, the share of working trees, which check was
    used, the limits it was compared with, and whether (and why) the model retrained."""
    batch: int
    n_rows: int
    n_fraud: int
    f1: float | None
    survival: float | None
    retrained: bool
    reason: str
    retrain_seconds: float = 0.0
    check: str = "labels"
    n_labelled: int = 0
    needs_labels: bool = False
    limit: float | None = None
    trend: float | None = None
    trend_limit: float | None = None


@dataclass
class DriftGuard:
    """Random Forest that checks its own trees after every batch and retrains only when
    too few of them still work. The settings below are the defaults used in the report."""
    # Starting retrain limit: retrain when fewer than this share of trees work.
    survival_threshold: float = 0.5
    # Pass mark for one tree (raised to the guessing level when chance_floor is on).
    tree_f1_min: float = 0.5
    # Fixed limits / agreement: skip the check with fewer positive cases than this.
    min_fraud_for_check: int = 3
    # Number of trees (= learned patterns) and features looked at per split.
    n_estimators: int = 50
    max_features: int | str = 50
    random_state: int = 0
    # None = retrain on all labelled data; a number keeps only the most recent rows.
    max_history: int | None = None
    # "binary": F1 of class 1; "macro": macro F1 over all classes.
    average: str = "binary"
    # "auto", "labels" (tree F1 only) or "agreement" (no labels).
    check: str = "auto"
    agreement_threshold: float | None = None
    # "fixed": pass mark; "relative": keep keep_share of the tree's own out-of-bag F1.
    pattern_rule: str = "fixed"
    keep_share: float = 0.5
    tune_threshold: bool = False
    # "statistical": Wilson + Shewhart + EWMA; "fixed": the plain numbers above.
    limits: str = "statistical"
    max_interval_width: float = 0.3
    control_sigmas: float = 3.0
    min_sigma: float = 0.05
    warmup: int = 3
    # EWMA chart: weight of the newest batch, chart width, smallest std allowed.
    ewma_weight: float = 0.3
    ewma_width: float = 3.0
    min_trend_sigma: float = 0.02
    # Raise the pass mark to 2p / (1 + p), the F1 of always guessing the class.
    chance_floor: bool = True

    # State learned while running (not settings).
    decision_threshold: float = 0.5
    f1_floor: float = 0.0
    tree_baseline: np.ndarray | None = field(default=None, repr=False)
    agree_baseline: np.ndarray | None = field(default=None, repr=False)
    pending_retrain: bool = False
    new_labelled_rows: int = 0
    history: dict = field(default_factory=dict, repr=False)
    trends: dict = field(default_factory=dict, repr=False)
    levels: dict = field(default_factory=dict, repr=False)
    last_level: float | None = None
    model: RandomForestClassifier | None = field(default=None, repr=False)
    X_hist: np.ndarray | None = field(default=None, repr=False)
    y_hist: np.ndarray | None = field(default=None, repr=False)
    log: list = field(default_factory=list, repr=False)
    n_retrains: int = 0
    n_batches: int = 0

    def _new_forest(self):
        """Build an untrained Random Forest with the chosen settings."""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            n_jobs=-1,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        """Train the first model on labelled data X, y.

        Also sets the pass-mark floor: the F1 of always guessing the class to detect,
        2p / (1 + p), where p is the share of that class in this training data.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        self.X_hist = X
        self.y_hist = y
        self.f1_floor = 0.0
        if self.chance_floor and self.average == "binary" and len(y) > 0:
            share = float(np.mean(y == 1))
            self.f1_floor = 2 * share / (1 + share)
        self.model = self._new_forest().fit(X, y)
        self._learn_baselines(X, y)

        self.pending_retrain = False
        self.new_labelled_rows = 0
        self.history = {"labels": [], "agreement": []}
        self.trends = {}
        self.levels = {"labels": [], "agreement": []}
        return self

    def _learn_baselines(self, X, y):
        """For rare classes (pattern_rule="relative"): measure each tree's own F1 on the rows it did
        not train on (out-of-bag). A tree later "works" if it keeps keep_share of that F1.
        With tune_threshold, also pick the decision threshold that gives the best out-of-bag F1.
        """
        self.tree_baseline = None
        self.agree_baseline = None
        if self.pattern_rule != "relative" and not self.tune_threshold:
            return

        classes = self.model.classes_
        binary = self.average == "binary" and 1 in classes
        n = len(X)
        prob_sum = np.zeros(n)
        prob_count = np.zeros(n)
        tree_rows = []
        tree_votes = []

        for tree, drawn in zip(self.model.estimators_, self.model.estimators_samples_):
            unused = np.ones(n, dtype=bool)
            unused[drawn] = False
            rows = np.flatnonzero(unused)
            proba = tree.predict_proba(X[rows])
            tree_rows.append(rows)
            tree_votes.append(classes[proba.argmax(axis=1)])
            if binary:
                prob_sum[rows] += proba[:, list(classes).index(1)]
                prob_count[rows] += 1

        if binary and self.tune_threshold:
            seen = prob_count > 0
            oob_prob = prob_sum[seen] / prob_count[seen]
            best_f1, best_cut = -1.0, 0.5
            for cut in np.arange(0.05, 0.96, 0.05):
                f1 = self.score(y[seen], (oob_prob >= cut).astype(int))
                if f1 > best_f1:
                    best_f1, best_cut = f1, float(round(cut, 2))
            self.decision_threshold = best_cut

        if self.pattern_rule != "relative":
            return

        baseline = []
        agreement = []
        for rows, votes in zip(tree_rows, tree_votes):
            baseline.append(self.score(y[rows], votes))
            if binary:
                majority = (prob_sum[rows] / np.maximum(prob_count[rows], 1) >= self.decision_threshold).astype(int)
                agreement.append(f1_score(majority, (votes == 1).astype(int), zero_division=0))
        self.tree_baseline = np.array(baseline)
        if binary:
            self.agree_baseline = np.array(agreement)

    def _retrain(self):
        """Train a new forest on all labelled data seen so far (or the last max_history rows),
        then restart the control charts, because the new trees need their own idea of normal.
        """
        start = time.time()

        if self.max_history is not None:
            self.X_hist = self.X_hist[-self.max_history:]
            self.y_hist = self.y_hist[-self.max_history:]

        self.model = self._new_forest().fit(self.X_hist, self.y_hist)
        self._learn_baselines(self.X_hist, self.y_hist)
        self.n_retrains += 1

        self.pending_retrain = False
        self.new_labelled_rows = 0
        self.history = {"labels": [], "agreement": []}
        self.trends = {}
        self.levels = {"labels": [], "agreement": []}
        return time.time() - start

    def score(self, y_true, y_pred):
        """F1 of the class to detect (binary), or macro F1 over all classes."""
        if self.average == "binary":
            return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    def predict_proba(self, X):
        """Probability of class 1 for each row."""
        self._check_ready()
        X = np.asarray(X, dtype=np.float32)
        class_1_column = list(self.model.classes_).index(1)
        return self.model.predict_proba(X)[:, class_1_column]

    def predict(self, X, threshold=None):
        """Predicted class for each row, using the (possibly tuned) decision threshold."""
        self._check_ready()
        if threshold is None:
            threshold = self.decision_threshold
        X = np.asarray(X, dtype=np.float32)

        if self.average != "binary":
            return self.model.predict(X)

        if 1 not in self.model.classes_:
            return np.zeros(len(X), dtype=int)

        return (self.predict_proba(X) >= threshold).astype(int)

    def tree_votes(self, X):
        """The vote of every tree on every row: an array of shape (n_trees, n_rows)."""
        X = np.asarray(X, dtype=np.float32)
        classes = self.model.classes_
        votes = []
        for tree in self.model.estimators_:
            votes.append(classes[tree.predict(X).astype(int)])
        return np.stack(votes)

    def tree_scores(self, X, y):
        """F1 of every tree on a labelled batch: one score per learned pattern."""
        self._check_ready()
        y = np.asarray(y)
        return np.array([self.score(y, tree_pred) for tree_pred in self.tree_votes(X)])

    def f1_min(self):
        """The pass mark for one tree: max(tree_f1_min, 2p / (1 + p)).
        (getattr: safe default if the setting is missing.)
        """
        return max(self.tree_f1_min, getattr(self, "f1_floor", 0.0))

    def _works(self, scores, baseline):
        """True for each tree that still passes: the fixed pass mark, or keep_share of its own baseline."""
        if self.pattern_rule == "relative" and baseline is not None:
            return scores >= self.keep_share * baseline
        return scores >= self.f1_min()

    def tree_health(self, X, y):
        """Each tree's score and the pass mark it is compared with (used by the heatmap)."""
        scores = self.tree_scores(X, y)
        if self.pattern_rule == "relative" and self.tree_baseline is not None:
            return scores / np.maximum(self.tree_baseline, 1e-9), self.keep_share
        return scores, self.f1_min()

    def agreement_health(self, X):
        """Each tree's agreement score and the pass mark (heatmap without labels)."""
        scores = self.agreement_scores(X)
        if scores is None:
            return None, None
        if self.pattern_rule == "relative" and self.agree_baseline is not None:
            return scores / np.maximum(self.agree_baseline, 1e-9), self.keep_share
        return scores, self.f1_min()

    def pattern_survival(self, X, y):
        """Share of trees that pass the pass mark on a labelled batch."""
        self._check_ready()
        scores = self.tree_scores(X, y)
        return float(np.mean(self._works(scores, self.tree_baseline)))

    def agreement_scores(self, X):
        """Label-free check: each tree's F1 against the forest's majority vote.
        Returns None when the majority flags fewer than min_fraud_for_check rows (too little to compare).
        """
        self._check_ready()
        votes = self.tree_votes(X)

        if self.average == "binary":
            if self.pattern_rule == "relative" and 1 in self.model.classes_:
                majority = (self.predict_proba(X) >= self.decision_threshold).astype(int)
            else:
                majority = ((votes == 1).mean(axis=0) >= 0.5).astype(int)
            if majority.sum() < self.min_fraud_for_check:
                return None
            return np.array([f1_score(majority, (tree_vote == 1).astype(int), zero_division=0)
                             for tree_vote in votes])

        classes = self.model.classes_
        vote_counts = np.stack([(votes == c).sum(axis=0) for c in classes])
        majority = classes[vote_counts.argmax(axis=0)]
        return np.array([self.score(majority, tree_vote) for tree_vote in votes])

    def tree_agreement(self, X):
        """Share of trees whose agreement score passes the pass mark."""
        scores = self.agreement_scores(X)
        if scores is None:
            return None
        return float(np.mean(self._works(scores, self.agree_baseline)))

    def wilson_interval(self, caught, total):
        """Wilson 95% confidence interval for a proportion caught / total (here: the share
        of real positives the model caught). Better than the normal approximation for small counts.
        """
        z = 1.96
        p = caught / total
        denominator = 1 + z * z / total
        centre = (p + z * z / (2 * total)) / denominator
        half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
        return centre - half, centre + half

    def _enough_evidence(self, y_labelled, predictions, n_positive):
        """Is there enough labelled evidence to judge the trees with labels?
        Statistical limits: the Wilson interval of the catch rate must be at most max_interval_width wide.
        Fixed limits: at least min_fraud_for_check positive cases.
        """
        if self.limits != "statistical" or self.average != "binary":
            return n_positive >= self.min_fraud_for_check
        if n_positive == 0:
            return False
        caught = int(((predictions == 1) & (y_labelled == 1)).sum())
        low, high = self.wilson_interval(caught, n_positive)
        return high - low <= self.max_interval_width

    def _limit_for(self, check_used, base_threshold):
        """Retrain limit for the share of working trees (Shewhart chart).
        After `warmup` healthy batches: mean - control_sigmas * std (std at least min_sigma),
        kept between 0.05 and 0.95. Before that, the starting limit base_threshold.
        """
        if self.limits != "statistical":
            return base_threshold
        if not self.history:
            self.history = {"labels": [], "agreement": []}
        past = self.history.get(check_used, [])
        if len(past) < self.warmup:
            return base_threshold
        mean = float(np.mean(past))
        spread = max(float(np.std(past)), self.min_sigma)
        limit = mean - self.control_sigmas * spread
        return min(max(limit, 0.05), 0.95)

    def _average_level(self, scores, baseline):
        """Average tree score on this batch: the value the EWMA chart follows."""
        if self.pattern_rule == "relative" and baseline is not None:
            return float(np.mean(scores / np.maximum(baseline, 1e-9)))
        return float(np.mean(scores))

    def _update_trend(self, check_used, level):
        """EWMA chart for gradual drift.
        trend = w * level + (1 - w) * previous trend;  limit = mean - L * std * sqrt(w / (2 - w)),
        with w = ewma_weight (0.3) and L = ewma_width (3), over healthy batches since the last retrain.
        """
        if self.limits != "statistical" or level is None:
            return None, None
        if not self.levels:
            self.levels = {"labels": [], "agreement": []}
        if self.trends is None:
            self.trends = {}
        past = self.levels.get(check_used, [])
        if len(past) < self.warmup:
            return None, None

        mean = float(np.mean(past))
        spread = max(float(np.std(past)), self.min_trend_sigma)

        previous = self.trends.get(check_used)
        if previous is None:
            previous = mean
        trend = self.ewma_weight * level + (1 - self.ewma_weight) * previous
        self.trends[check_used] = trend

        width = self.ewma_width * spread * math.sqrt(self.ewma_weight / (2 - self.ewma_weight))
        trend_limit = mean - width
        return trend, trend_limit

    def _n_positive(self, y):
        """Number of positive cases (binary) or size of the smallest class (multi-class)."""
        if len(y) == 0:
            return 0
        if self.average == "binary":
            return int((y == 1).sum())
        if len(np.unique(y)) < 2:
            return 0
        return int(np.bincount(y).min())

    def update(self, X, y=None):
        """Take in a new batch (labels optional; NO_LABEL = unknown), check the trees, and
        retrain if needed. Steps: 1) add labelled rows to the training history; 2) measure how many
        trees still work (labels or agreement); 3) compare with the Shewhart limit and the EWMA chart;
        4) retrain if an alarm is raised and labels are available, otherwise mark the retrain as due.
        Returns an UpdateReport describing the decision.
        """
        self._check_ready()
        X = np.asarray(X, dtype=np.float32)
        if y is None:
            y = np.full(len(X), NO_LABEL, dtype=np.int64)
        y = np.asarray(y, dtype=np.int64)
        self.n_batches += 1

        # Step 1: keep the labelled rows; they become training data for the next retrain.
        has_label = y != NO_LABEL
        X_labelled = X[has_label]
        y_labelled = y[has_label]
        n_positive = self._n_positive(y_labelled)

        f1 = None
        predictions = np.zeros(0, dtype=int)
        if len(y_labelled) > 0:
            predictions = self.predict(X_labelled)
            f1 = self.score(y_labelled, predictions)
            self.X_hist = np.vstack([self.X_hist, X_labelled])
            self.y_hist = np.concatenate([self.y_hist, y_labelled])
            self.new_labelled_rows += len(y_labelled)

        # Step 2: share of trees that still work, and the Shewhart limit it is compared with.
        health, check_used, threshold = self._measure_health(X, X_labelled, y_labelled, n_positive, predictions)

        alarm_now = False
        if check_used == "none":
            if self.check == "labels":
                reason = f"too few positive cases ({n_positive}) to check"
            else:
                reason = "not enough evidence to check"
        else:
            if check_used == "labels":
                what = "learned patterns still work"
            else:
                what = "trees still agree with each other"

            level = self.last_level
            trend, trend_limit = self._update_trend(check_used, level)

            # Step 3: sudden drift (Shewhart) or gradual drift (EWMA) raises an alarm.
            if health < threshold:
                self.pending_retrain = True
                alarm_now = True
                reason = f"only {health:.0%} of {what} (< {threshold:.0%})"
            elif trend is not None and trend < trend_limit:
                self.pending_retrain = True
                alarm_now = True
                reason = (f"{health:.0%} of {what}, but the average tree score is sliding "
                          f"({trend:.2f} < {trend_limit:.2f}): gradual drift")
            else:
                # Healthy batch: it becomes part of what the charts treat as normal.
                reason = f"{health:.0%} of {what}"
                if check_used in self.history:
                    self.history[check_used].append(health)
                if level is not None and check_used in self.levels:
                    self.levels[check_used].append(level)

        if check_used == "none":
            trend, trend_limit = None, None

        # Step 4: retraining needs labels; without them the retrain waits until they arrive.
        retrained = False
        needs_labels = False
        seconds = 0.0
        if self.pending_retrain:
            if self.new_labelled_rows > 0:
                seconds = self._retrain()
                retrained = True
                if not alarm_now:
                    reason = "labels arrived for an earlier alarm; " + reason
            else:
                needs_labels = True
                reason += "; retrain due, waiting for labels"

        report = UpdateReport(
            batch=self.n_batches,
            n_rows=len(X),
            n_fraud=n_positive,
            f1=None if f1 is None else round(f1, 4),
            survival=None if health is None else round(health, 4),
            retrained=retrained,
            reason=reason,
            retrain_seconds=round(seconds, 2),
            check=check_used,
            n_labelled=int(has_label.sum()),
            needs_labels=needs_labels,
            limit=None if check_used == "none" else round(threshold, 4),
            trend=None if trend is None else round(trend, 4),
            trend_limit=None if trend_limit is None else round(trend_limit, 4),
        )
        self.log.append(asdict(report))
        return report

    def _measure_health(self, X, X_labelled, y_labelled, n_positive, predictions):
        """Choose the check for this batch and return (share working, check used, limit).
        Labels when there is enough evidence (and check is not "agreement"); otherwise tree agreement
        (unless check is "labels"); otherwise "none".
        """
        enough_labels = self._enough_evidence(y_labelled, predictions, n_positive)

        self.last_level = None

        if self.check != "agreement" and enough_labels:
            limit = self._limit_for("labels", self.survival_threshold)
            scores = self.tree_scores(X_labelled, y_labelled)
            survival = float(np.mean(self._works(scores, self.tree_baseline)))
            self.last_level = self._average_level(scores, self.tree_baseline)
            return survival, "labels", limit

        if self.check != "labels":
            threshold = self.agreement_threshold
            if threshold is None:
                threshold = self.survival_threshold
            scores = self.agreement_scores(X)
            if scores is not None:
                survival = float(np.mean(self._works(scores, self.agree_baseline)))
                self.last_level = self._average_level(scores, self.agree_baseline)
                return survival, "agreement", self._limit_for("agreement", threshold)

        return None, "none", self.survival_threshold

    def _check_ready(self):
        """Raise a clear error if the model has not been trained yet."""
        if self.model is None:
            raise RuntimeError("The model is not trained yet. Call fit() first.")
