#!/usr/bin/env python3
"""Train the gradient-boosted breakout model and write weights.json.

Usage:
  train.py --inputs <dir of pXX.in> --refs <dir of pXX.out>
           [--exclude p03] [--out weights.json]

The model is plain gradient boosting on the logistic loss:
  * regression trees of depth 3, fitted to (label - probability) with
    Hessian weights p*(1-p), one Newton step per leaf;
  * 300 rounds, learning rate 0.05, at least 20 samples per leaf;
  * splits chosen over 64 quantile bins per feature (deterministic,
    no randomness anywhere).

Only eligible games (visits < 25,000) younger than 91 days are trained on;
games older than 90 days never broke out in the practice data and are
forced to probability zero by main.py, so they carry no signal here.
Labels come from each practice snapshot's reference `breakouts` list.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main import game_features  # noqa: E402  (shared feature code)

N_FEATURES = 21
N_ROUNDS = 300
LEARNING_RATE = 0.05
MAX_DEPTH = 3
MIN_LEAF = 20
L2_LEAF = 1.0
N_BINS = 64


def load_training(inputs_dir, refs_dir, exclude):
    rows = []
    labels = []
    for name in sorted(os.listdir(inputs_dir)):
        if not name.endswith(".in") or not name.startswith("p"):
            continue
        stem = name[:-3]
        if stem in exclude:
            continue
        with open(os.path.join(inputs_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        with open(os.path.join(refs_dir, stem + ".out"), encoding="utf-8") as fh:
            ref = json.load(fh)
        hot = set(ref.get("breakouts", []))
        for g in snap.get("games", []):
            if (g.get("visits", 0) or 0) >= 25000:
                continue
            if (g.get("days_since_release", 1) or 1) > 90:
                continue
            rows.append(game_features(g))
            labels.append(1.0 if g["id"] in hot else 0.0)
    return np.array(rows, dtype=np.float64), np.array(labels, dtype=np.float64)


def bin_edges(X):
    """Per-feature quantile edges for histogram splits."""
    edges = []
    for j in range(X.shape[1]):
        col = X[:, j]
        qs = np.unique(np.quantile(col, np.linspace(0.0, 1.0, N_BINS + 1)[1:-1]))
        edges.append(qs)
    return edges


def bin_matrix(X, edges):
    B = np.empty(X.shape, dtype=np.int32)
    for j, e in enumerate(edges):
        B[:, j] = np.digitize(X[:, j], e) if len(e) else 0
    return B


def best_split(B, grad, hess, idx, edges):
    """Best (feature, bin, gain, left_mask_stats) split for one node."""
    total_g = float(grad[idx].sum())
    total_h = float(hess[idx].sum())
    n = len(idx)
    best = None
    for j in range(B.shape[1]):
        e = edges[j]
        if len(e) == 0:
            continue
        bins = B[idx, j]
        nb = len(e) + 1
        gsum = np.bincount(bins, weights=grad[idx], minlength=nb)
        hsum = np.bincount(bins, weights=hess[idx], minlength=nb)
        cnt = np.bincount(bins, minlength=nb)
        cum_g = np.cumsum(gsum)
        cum_h = np.cumsum(hsum)
        cum_c = np.cumsum(cnt)
        # Split after bin b-1: left = bins <= b-1, threshold = edges[b-1].
        for b in range(1, nb):
            left_n = int(cum_c[b - 1])
            right_n = n - left_n
            if left_n < MIN_LEAF or right_n < MIN_LEAF:
                continue
            gl = float(cum_g[b - 1])
            hl = float(cum_h[b - 1])
            gr = total_g - gl
            hr = total_h - hl
            gain = (
                gl * gl / (hl + L2_LEAF)
                + gr * gr / (hr + L2_LEAF)
                - total_g * total_g / (total_h + L2_LEAF)
            )
            if best is None or gain > best[0]:
                best = (gain, j, float(e[b - 1]), b)
    return best, total_g, total_h


def build_tree(B, grad, hess, idx, edges, depth):
    _, total_g, total_h = best_split(B, grad, hess, idx, edges)
    leaf = total_g / (total_h + L2_LEAF)
    if depth >= MAX_DEPTH or len(idx) < 2 * MIN_LEAF:
        return leaf
    split, _, _ = best_split(B, grad, hess, idx, edges)
    if split is None or split[0] <= 1e-9:
        return leaf
    _, feat, thr, b = split
    left_mask = B[idx, feat] < b
    left_idx = idx[left_mask]
    right_idx = idx[~left_mask]
    if len(left_idx) < MIN_LEAF or len(right_idx) < MIN_LEAF:
        return leaf
    return [
        int(feat),
        thr,
        build_tree(B, grad, hess, left_idx, edges, depth + 1),
        build_tree(B, grad, hess, right_idx, edges, depth + 1),
    ]


def apply_tree(tree, X):
    """Leaf value of `tree` for every row of X (raw feature values)."""
    out = np.zeros(X.shape[0], dtype=np.float64)
    stack = [(tree, np.arange(X.shape[0]))]
    while stack:
        node, rows = stack.pop()
        if not isinstance(node, list):
            out[rows] = node
            continue
        feat, thr, left, right = node
        go_left = X[rows, feat] < thr
        stack.append((left, rows[go_left]))
        stack.append((right, rows[~go_left]))
    return out


def train(X, y):
    p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    init = math.log(p0 / (1.0 - p0))
    edges = bin_edges(X)
    B = bin_matrix(X, edges)
    scores = np.full(X.shape[0], init, dtype=np.float64)
    trees = []
    for _ in range(N_ROUNDS):
        prob = 1.0 / (1.0 + np.exp(-scores))
        grad = y - prob
        hess = prob * (1.0 - prob)
        tree = build_tree(B, grad, hess, np.arange(X.shape[0]), edges, 0)
        scores += LEARNING_RATE * apply_tree(tree, X)
        trees.append(tree)
    return {"init": init, "lr": LEARNING_RATE, "trees": trees}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    X, y = load_training(args.inputs, args.refs, set(args.exclude))
    print(f"training rows: {X.shape[0]}, positives: {int(y.sum())}")
    weights = train(X, y)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(weights, fh, separators=(",", ":"))
    print(f"wrote {args.out}: {len(weights['trees'])} trees")
    return 0


if __name__ == "__main__":
    sys.exit(main())
