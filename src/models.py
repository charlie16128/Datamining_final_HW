"""Train three methods using training data and select settings on validation."""
from dataclasses import dataclass
from itertools import product

from mlxtend.frequent_patterns import fpgrowth
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .common import FEATURES, LABELS


def macro_f1(actual, predicted):
    return float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0))


@dataclass
class Similarity:
    radius: float
    scaler: StandardScaler
    patterns: dict

    def predict(self, frame):
        x = self.scaler.transform(frame[FEATURES])
        distances, matches = {}, {}
        for label, (tree, identifiers) in self.patterns.items():
            if tree is None:
                distances[label] = np.full(len(x), np.inf)
                matches[label] = np.full(len(x), "", dtype=object)
                continue
            dist, idx = tree.query(x, distance_upper_bound=np.nextafter(self.radius, np.inf))
            valid = np.isfinite(dist)
            distances[label] = dist
            matches[label] = np.where(valid, identifiers[np.minimum(idx, len(identifiers) - 1)], "")
        up, down = distances[1], distances[-1]
        tie = np.isclose(up, down, rtol=0, atol=1e-12)
        predicted = np.select([~tie & (up < down), ~tie & (down < up)], [1, -1], default=0)
        return pd.DataFrame({
            "prediction": predicted,
            "up_distance": np.where(np.isfinite(up), up, np.nan),
            "down_distance": np.where(np.isfinite(down), down, np.nan),
            "up_pattern": matches[1], "down_pattern": matches[-1],
            "no_match": np.isinf(up) & np.isinf(down),
            "opposite_tie": np.isfinite(up) & np.isfinite(down) & tie,
        })


def select_similarity(train, validation, settings):
    y = train.label.to_numpy()
    returns = train.return_3d.to_numpy()
    scaler = StandardScaler().fit(train[FEATURES])
    x = scaler.transform(train[FEATURES])
    candidates = np.flatnonzero(y != 0)
    radii = settings["similarity_radii"]
    retained = {r: [] for r in radii}
    for start in range(0, len(candidates), 192):
        candidate = candidates[start:start + 192]
        distances = cdist(x[candidate], x)
        distances[np.arange(len(candidate)), candidate] = np.inf
        for radius in radii:
            within = distances <= radius
            counts = within.sum(axis=1)
            totals = within @ returns
            needed = 0.02 * counts
            keep = (counts >= 3) & np.where(y[candidate] == 1, totals >= needed, totals <= -needed)
            retained[radius].extend(candidate[keep])

    rows, models = [], []
    identifiers = (train.ticker + "/" + train.signal_date.dt.strftime("%Y-%m-%d")).to_numpy()
    for radius in radii:
        index = np.asarray(retained[radius], dtype=int)
        patterns = {}
        for label in (1, -1):
            chosen = index[y[index] == label]
            patterns[label] = (cKDTree(x[chosen]) if len(chosen) else None, identifiers[chosen])
        model = Similarity(radius, scaler, patterns)
        validation_predictions = model.predict(validation)
        rows.append({
            "radius": radius,
            "candidate_up": int((y == 1).sum()), "candidate_down": int((y == -1).sum()),
            "retained_up": len(patterns[1][1]), "retained_down": len(patterns[-1][1]),
            "no_match_rate": float(validation_predictions.no_match.mean()),
            "macro_f1": macro_f1(validation.label, validation_predictions.prediction),
        })
        models.append(model)
    best = max(range(len(rows)), key=lambda i: (rows[i]["macro_f1"], -rows[i]["radius"]))
    return models[best], pd.DataFrame(rows), rows[best]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    antecedent: tuple
    label: int
    support: float
    confidence: float
    lift: float

    def mask(self, bins):
        matched = np.ones(len(bins), dtype=bool)
        for i, bin_number in self.antecedent:
            matched &= bins[:, i] == bin_number
        return matched

    def metadata(self):
        conditions = " & ".join(f"{FEATURES[i]}:B{b + 1}" for i, b in self.antecedent)
        return {
            "rule_id": self.rule_id, "conditions": conditions, "label": self.label,
            "support": self.support, "confidence": self.confidence, "lift": self.lift,
        }


def bin_values(frame, cuts):
    return np.column_stack([
        np.searchsorted(cuts[name], frame[name].to_numpy(), side="left")
        for name in FEATURES
    ])


@dataclass
class Association:
    cuts: dict
    rules: list

    def predict(self, frame):
        bins = bin_values(frame, self.cuts)
        label = np.zeros(len(bins), dtype=int)
        selected = np.full(len(bins), "", dtype=object)
        for rule in self.rules:
            hit = (selected == "") & rule.mask(bins)
            label[hit] = rule.label
            selected[hit] = rule.rule_id
        return pd.DataFrame({"prediction": label, "rule_id": selected, "no_match": selected == ""})

    def evaluate_rules(self, test, predictions):
        bins = bin_values(test, self.cuts)
        labels = test.label.to_numpy()
        rows = []
        for label in LABELS:
            representatives = [rule for rule in self.rules if rule.label == label][:2]
            for rule in representatives:
                matched = rule.mask(bins)
                count = int(matched.sum())
                hits = int((matched & (labels == rule.label)).sum())
                rows.append({
                    **rule.metadata(), "test_matches": count, "test_hits": hits,
                    "test_hit_rate": hits / count if count else None,
                    "test_selected": int(predictions.rule_id.eq(rule.rule_id).sum()),
                })
        return pd.DataFrame(rows, columns=[
            "rule_id", "conditions", "label", "support", "confidence", "lift",
            "test_matches", "test_hits", "test_hit_rate", "test_selected",
        ])


def select_association(train, validation, settings):
    cuts = {}
    for name in FEATURES:
        values = train[name].to_numpy()
        cuts[name] = sorted({float(v) for v in np.quantile(values, [1 / 3, 2 / 3]) if v < values.max()})
    bins = bin_values(train, cuts)
    transactions = {
        (i, b): bins[:, i] == b
        for i, name in enumerate(FEATURES)
        for b in range(len(cuts[name]) + 1)
    }
    transactions.update({("label", int(label)): train.label.to_numpy() == label for label in LABELS})
    itemsets = fpgrowth(
        pd.DataFrame(transactions, columns=pd.Index(list(transactions), tupleize_cols=False)),
        min_support=min(settings["rule_support"]), max_len=4, use_colnames=True,
    )
    support = dict(zip(itemsets.itemsets, itemsets.support))
    candidates = []
    for items, both in support.items():
        label_items = [item for item in items if item[0] == "label"]
        if len(label_items) != 1 or len(items) < 2:
            continue
        label_item = label_items[0]
        antecedent = items - {label_item}
        confidence = both / support[antecedent]
        lift = confidence / support[frozenset([label_item])]
        if lift > 1:
            candidates.append((tuple(sorted(antecedent)), label_item[1], both, confidence, lift))
    ranked = sorted(candidates, key=lambda r: (-r[4], -r[2], -r[3], r[:2]))
    rules = [Rule(f"R{i:04d}", *rule) for i, rule in enumerate(ranked, start=1)]
    rows, models = [], []
    for support_min, confidence_min in product(settings["rule_support"], settings["rule_confidence"]):
        selected = [r for r in rules if r.support >= support_min and r.confidence >= confidence_min]
        model = Association(cuts, selected)
        prediction = model.predict(validation)
        rows.append({
            "min_support": support_min, "min_confidence": confidence_min, "rule_count": len(selected),
            "no_match_rate": float(prediction.no_match.mean()),
            "macro_f1": macro_f1(validation.label, prediction.prediction),
        })
        models.append(model)
    best = max(range(len(rows)), key=lambda i: (
        rows[i]["macro_f1"], rows[i]["min_support"], rows[i]["min_confidence"],
    ))
    return models[best], pd.DataFrame(rows), rows[best]


@dataclass
class Anomaly:
    scaler: StandardScaler
    detector: LocalOutlierFactor
    direction: LogisticRegression
    threshold: float

    def predict(self, frame):
        x = self.scaler.transform(frame[FEATURES])
        score = -self.detector.score_samples(x)
        flagged = score >= self.threshold
        up_probability = np.full(len(x), np.nan)
        if flagged.any():
            up_index = list(self.direction.classes_).index(1)
            up_probability[flagged] = self.direction.predict_proba(x[flagged])[:, up_index]
        return pd.DataFrame({
            "prediction": np.where(flagged, np.where(up_probability > 0.5, 1, -1), 0),
            "anomaly_score": score, "threshold": self.threshold, "flagged": flagged,
            "up_probability": up_probability,
        })


def select_anomaly(train, validation, settings):
    scaler = StandardScaler().fit(train[FEATURES])
    x = scaler.transform(train[FEATURES])
    y = train.label.to_numpy()
    normal = x[y == 0]
    direction = LogisticRegression(C=1.0, class_weight="balanced", random_state=settings["seed"])
    direction.fit(x[y != 0], y[y != 0])
    x_val, y_val = scaler.transform(validation[FEATURES]), validation.label.to_numpy()
    up_index = list(direction.classes_).index(1)
    signs = np.where(direction.predict_proba(x_val)[:, up_index] > 0.5, 1, -1)
    rows, models = [], []
    for n in settings["lof_neighbors"]:
        if n >= len(normal):
            continue
        detector = LocalOutlierFactor(n_neighbors=n, novelty=True).fit(normal)
        scores = -detector.score_samples(x_val)
        for quantile in settings["lof_quantiles"]:
            threshold = float(np.quantile(scores[y_val == 0], quantile))
            flagged = scores >= threshold
            rows.append({
                "neighbors": n, "normal_score_quantile": quantile, "threshold": threshold,
                "flagged_rate": float(flagged.mean()),
                "macro_f1": macro_f1(y_val, np.where(flagged, signs, 0)),
            })
            models.append(Anomaly(scaler, detector, direction, threshold))
    if not rows:
        raise ValueError("Not enough normal training samples for configured LOF neighbors")
    best = max(range(len(rows)), key=lambda i: (
        rows[i]["macro_f1"], rows[i]["normal_score_quantile"], -rows[i]["neighbors"],
    ))
    return models[best], pd.DataFrame(rows), rows[best]
