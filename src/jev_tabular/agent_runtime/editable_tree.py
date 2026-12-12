"""Additive trees with explicit missing routes and editable, JSON-safe nodes."""

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from scipy.special import expit, softmax


@dataclass
class EditableTreeEnsemble:
    problem_type: str
    classes: list
    feature_names: list
    link: str
    base_score: object = 0.0
    trees: list = field(default_factory=list)
    tree_weights: list = field(default_factory=list)
    temperature: float = 1.0
    float32: bool = False

    @property
    def classes_(self):
        return self.classes

    def to_json(self):
        return json.dumps(asdict(self), allow_nan=False, default=lambda val: val.item())

    def add_custom_tree(self, nodes, weight=1.0):
        self.trees.append(nodes)
        self.tree_weights.append(weight)

    def edit(self, op, tree=0, node=0, **args):
        if op == "add_custom_tree":
            self.add_custom_tree(**args)
        elif op == "set_tree_weights":
            if "order" in args:
                order = args["order"]
                if sorted(order) != list(range(len(self.trees))):
                    raise ValueError("Expected permutation")
                self.trees = [self.trees[i] for i in order]
                self.tree_weights = [self.tree_weights[i] for i in order]
            for key in ("tree_weights", "base_score", "temperature"):
                if key in args:
                    setattr(self, key, args[key])
            if len(self.tree_weights) != len(self.trees) or self.temperature <= 0:
                raise ValueError("Invalid weights or temperature")
        else:
            n = self.trees[tree][node]
            if op == "prune_node":
                n.clear()
                n.update(node_id=node, is_leaf=True, value=args["value"])
            elif op == "set_split" and not n["is_leaf"]:
                for key in ("feature", "threshold", "categories", "default_left", "split_type"):
                    if key in args:
                        n[key] = args[key]
            elif op == "set_leaf_values" and n["is_leaf"]:
                value = np.asarray(args["value"])
                n["value"] = {
                    "set": lambda: value,
                    "add": lambda: value + n["value"],
                    "scale": lambda: value * n["value"],
                }[args.get("mode", "set")]().tolist()
            else:
                raise ValueError("Invalid edit for node")

    def raw(self, X, paths=None):
        if hasattr(X, "columns"):
            X = X[self.feature_names].to_numpy()
        X = np.asarray(X, dtype=np.float32 if self.float32 else None)
        width = len(self.classes) if self.link in ("softmax", "weighted_proba") else 1
        result = np.zeros((len(X), width)) + self.base_score

        def walk(i, rows):
            if not len(rows):
                return
            n = nodes[i]
            if paths is not None:
                paths[-1].append(i)
            if n["is_leaf"]:
                result[rows] += np.asarray(n["value"]) * weight
                return
            col = n["feature"]
            if isinstance(col, str):
                col = self.feature_names.index(col)
            v = X[rows, col]
            missing = pd.isna(v)
            if n["split_type"] == "categorical_in":
                left = np.isin(v, n["categories"])
            else:
                # Compare float32 inputs against the original double threshold.
                left = v.astype(np.float64, copy=False) <= n["threshold"]
            left[missing] = n["default_left"]
            walk(n["left"], rows[left])
            walk(n["right"], rows[~left])

        rows = np.arange(len(X))
        for nodes, weight in zip(self.trees, self.tree_weights, strict=True):
            if paths is not None:
                paths.append([])
            walk(0, rows)
        return result

    def predict_proba(self, X):
        z = self.raw(X)
        if self.link == "sigmoid":
            p = expit(z[:, 0] / self.temperature)
            return np.column_stack([1 - p, p])
        if self.link == "weighted_proba":
            return softmax(np.log(np.clip(z, 1e-300, None)) / self.temperature, axis=1)
        return softmax(z / self.temperature, axis=1)

    def predict(self, X):
        if self.classes:
            return np.asarray(self.classes)[self.predict_proba(X).argmax(1)]
        return self.raw(X)[:, 0]

    def inspect(self, tree=None):
        if tree is not None:
            return self.trees[tree]
        counts = Counter()
        leaves = []

        def depth(i):
            n = nodes[i]
            if n["is_leaf"]:
                leaves.append((float(np.max(np.abs(n["value"]))), index, i))
                return 0
            counts[n["feature"]] += 1
            return 1 + max(depth(n["left"]), depth(n["right"]))

        depths = []
        for index, nodes in enumerate(self.trees):
            depths.append(depth(0))
        return {
            "count": len(depths),
            "max_depth": max(depths, default=0),
            "top_features": counts.most_common(15),
            "weight_range": [min(self.tree_weights), max(self.tree_weights)]
            if self.tree_weights
            else [],
            "largest_leaves": sorted(leaves, reverse=True)[:20],
        }


def leaf(i, value):
    return {"node_id": i, "is_leaf": True, "value": value}


def split(i, feature, t, left, right, missing=False):
    return {
        "node_id": i,
        "is_leaf": False,
        "feature": int(feature),
        "threshold": float(t),
        "split_type": "numeric_le",
        "left": int(left),
        "right": int(right),
        "default_left": bool(missing),
    }


def convert(model, features, classes):
    """Convert fitted trees on the numeric matrix produced by the toolbox encoder."""
    k = len(classes)
    ir = EditableTreeEnsemble(
        "regression" if not k else "binary" if k == 2 else "multiclass",
        classes,
        features,
        "identity" if not k else "sigmoid" if k == 2 else "softmax",
    )

    def value(x, idx):
        return (np.eye(k)[idx % k] * x).tolist() if k > 2 else float(x)

    kind = type(model).__name__
    if kind.startswith("LGBM"):

        def visit(n):
            i = len(nodes)
            nodes.append(None)
            if "leaf_value" in n:
                nodes[i] = leaf(i, value(n["leaf_value"], idx))
            else:
                if n["decision_type"] != "<=" or n["missing_type"] == "Zero":
                    raise ValueError("Use toolbox ordinal encoding and standard missing values")
                nodes[i] = split(
                    i,
                    n["split_feature"],
                    n["threshold"],
                    visit(n["left_child"]),
                    visit(n["right_child"]),
                    # Without a learned missing route LightGBM compares zero to the split.
                    0 <= n["threshold"] if n["missing_type"] == "None" else n["default_left"],
                )
            return i

        for idx, t in enumerate(model.booster_.dump_model()["tree_info"]):
            nodes = []
            visit(t["tree_structure"])
            ir.add_custom_tree(nodes)
    elif kind.startswith("XGB"):
        ir.float32 = True
        data = json.loads(model.get_booster().save_raw(raw_format="json"))["learner"]
        base = data["learner_model_param"]["base_score"]
        if isinstance(base, str):
            base = json.loads(base)
        scores = np.atleast_1d(np.asarray(base, dtype=float))
        if (
            scores.ndim != 1
            or scores.size not in (1, k if k > 2 else 1)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Unexpected XGBoost base score dimensions or values")
        ir.base_score = scores.tolist() if scores.size > 1 else float(scores[0])
        if k == 2:
            if not 0 < ir.base_score < 1:
                raise ValueError("Expected logistic XGBoost base probability")
            ir.base_score = float(np.log(ir.base_score / (1 - ir.base_score)))
        booster = data["gradient_booster"]["model"]
        for idx, t in zip(booster["tree_info"], booster["trees"], strict=True):
            if not 0 <= idx < (k if k > 2 else 1):
                raise ValueError("Invalid XGBoost output group")
            nodes = []
            for i, left in enumerate(t["left_children"]):
                x = t["split_conditions"][i]
                if left < 0:
                    nodes.append(leaf(i, value(x, idx)))
                else:
                    threshold = np.nextafter(np.float32(x), np.float32(-np.inf))
                    nodes.append(
                        split(
                            i,
                            t["split_indices"][i],
                            threshold,
                            left,
                            t["right_children"][i],
                            t["default_left"][i],
                        )
                    )
            ir.add_custom_tree(nodes)
    elif kind.startswith("CatBoost"):
        ir.float32 = True
        with NamedTemporaryFile() as f:
            model.save_model(f.name, format="json")
            data = json.load(f)
        scale, ir.base_score = data["scale_and_bias"]
        info = data["features_info"]["float_features"]

        def expand(level, bits):
            i = len(nodes)
            nodes.append(None)
            if level == len(splits):
                width = k if k > 2 else 1
                values = t["leaf_values"][bits * width : (bits + 1) * width]
                nodes[i] = leaf(i, values if width > 1 else values[0])
            else:
                s = splits[level]
                feature = info[s["float_feature_index"]]
                nodes[i] = split(
                    i,
                    feature["flat_feature_index"],
                    s["border"],
                    expand(level + 1, bits),
                    expand(level + 1, bits | 1 << level),
                    feature["nan_value_treatment"] != "AsTrue",
                )
            return i

        for t in data["oblivious_trees"]:
            nodes = []
            splits = t["splits"] or []
            expand(0, 0)
            ir.add_custom_tree(nodes, scale)
    elif kind.startswith("HistGradient"):
        ir.base_score = model._baseline_prediction.ravel().tolist()
        for group in model._predictors:
            for idx, predictor in enumerate(group):
                nodes = []
                for i, n in enumerate(predictor.nodes):
                    if n["is_leaf"]:
                        nodes.append(leaf(i, value(n["value"], idx)))
                    else:
                        if n["is_categorical"]:
                            raise ValueError("Use toolbox ordinal encoding")
                        nodes.append(
                            split(
                                i,
                                n["feature_idx"],
                                # HGB uses +inf to separate all observed values from NaNs.
                                min(n["num_threshold"], np.finfo(float).max),
                                n["left"],
                                n["right"],
                                n["missing_go_to_left"],
                            )
                        )
                ir.add_custom_tree(nodes)
    else:
        ir.float32 = True
        boosting = kind.startswith("GradientBoosting")
        if boosting:
            ir.base_score = model._raw_predict_init(np.zeros((1, len(features))))[0].tolist()
            trees = model.estimators_.ravel()
        else:
            trees = getattr(model, "estimators_", [model])
            if k:
                ir.link = "weighted_proba"
        for idx, est in enumerate(trees):
            t = est.tree_
            nodes = []
            for i, left in enumerate(t.children_left):
                if left < 0:
                    v = t.value[i].ravel()
                    nodes.append(
                        leaf(i, (v / v.sum()).tolist() if k and not boosting else value(v[0], idx))
                    )
                else:
                    nodes.append(
                        split(
                            i,
                            t.feature[i],
                            t.threshold[i],
                            left,
                            t.children_right[i],
                            t.missing_go_to_left[i],
                        )
                    )
            ir.add_custom_tree(nodes, model.learning_rate if boosting else 1 / len(trees))
    return ir
