"""Frozen Chinese K=8 gate."""

import hashlib
import json

import numpy as np
import torch

from ab_policy import _compact, _scores
from extra_metrics import action
from extra_policy import _physical, VOTERS
from risk_hour import score_hour
from risk_prior import risk_prior

FIELDS = (
    "site",
    "day",
    "part",
    "state",
    "power",
    "weather",
    "reference",
    "standard_profiles",
    "standard_routes",
    "standard_cues",
)
SEEDS = (11, 22, 33)


def _load(directory, key, seed):
    path = directory / str(seed)
    spec = json.loads((path / "cache.json").read_text("utf8"))
    ck = path / "policies.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest() != spec["files"]["policies.pt"]:
        raise ValueError("Policy checkpoint checksum mismatch")
    data = torch.load(ck, map_location="cpu", weights_only=True)
    w = data["policies"][key]
    if (
        data["spec"] != spec["spec"]
        or w["seed"] != seed
        or w["k"] != 8
        or w["no_state"]
        or tuple(w["voters"]) != tuple(VOTERS)
    ):
        raise ValueError("Unexpected policy checkpoint")
    plan = json.loads((directory / "plan.json").read_text("utf8"))[key]
    if plan["k"] != 8 or (key == "k8" and plan["quantile"] != 30):
        raise ValueError("Unexpected threshold plan")
    tau = np.asarray(plan["tau"][str(seed)], dtype=np.float64)
    if tau.shape != (5,) or not np.isfinite(tau).all() or (tau > 0).any():
        raise ValueError("Invalid archived cutoffs")
    return {k: v.numpy() if torch.is_tensor(v) else v for k, v in w.items()}, tau


def _source(directory, seed):
    with np.load(directory / "inputs.npz", allow_pickle=False) as src:
        n = int((src["part"] < 4).sum())
        x = {k: src[k][:n, :8] if k.startswith("standard_") else src[k][:n] for k in FIELDS}
    with np.load(directory / str(seed) / "predictions.npz", allow_pickle=False) as p:
        y_b = p["y"][:n].copy()
    if not np.isin(x["part"], [2, 3]).all() or not np.isfinite(y_b).all():
        raise ValueError("Expected source B records")
    return x, y_b


def _forest(features, w):
    # Reproduce sklearn's float32 feature comparisons with float64 cutoffs.
    x = features.reshape(-1, features.shape[-1]).astype(np.float32)
    rows = np.arange(len(x))
    result = np.zeros(len(x), float)
    offsets = w["tree_offset"]
    left, right = w["tree_children_left"], w["tree_children_right"]
    for start in offsets[:-1]:
        node = np.full(len(x), start, dtype=np.intp)
        live = rows
        while len(live):
            live = live[left[node[live]] >= 0]
            ids = node[live]
            go_left = x[live, w["tree_feature"][ids]] <= w["tree_threshold"][ids]
            node[live] = start + np.where(go_left, left[ids], right[ids])
        result += w["tree_value"][node]
    return (result / (len(offsets) - 1)).reshape(features.shape[:2])


def _apply(target, directory, key, seed):
    w, tau = _load(directory, key, seed)
    train, y_b = _source(directory, seed)
    nb = len(y_b)
    data = {name: np.asarray(target[name]) for name in FIELDS}
    n = len(data["site"])
    for name, v in data.items():
        if v.shape != (n,) + train[name].shape[1:] or not np.isfinite(v).all():
            raise ValueError("Invalid target field: " + name)
    if not n or data["day"].min() <= train["day"].max() or not np.isin(data["part"], [4, 5]).all():
        raise ValueError("Expected post-training issues")
    compact = _compact(
        dict(
            state=data["state"],
            reference=data["reference"],
            weather=data["weather"],
            profiles=data["standard_profiles"],
            routes=data["standard_routes"],
            cues=data["standard_cues"],
        )
    )
    # _scores constructs three CPU nets before loading their saved weights.
    with torch.random.fork_rng(devices=[]):
        top = _scores(compact, w["pair"]).mean(0).argmax(1) + 1
    # Same unseen-site branch as the LOSO experiment: pool the *source B*
    # observations for the physical mapping. No target response is an input.
    x = {name: np.concatenate([train[name], data[name]], axis=0) for name in FIELDS}
    mapping = {}
    features, scale, phys = _physical(x, y_b, mapping, False)
    for name, value in mapping.items():
        if name in w:
            np.testing.assert_allclose(value, w[name], atol=1e-10, rtol=1e-9)
        elif not name.startswith("site_pooled_"):
            raise ValueError("Unexpected physical coefficient")
    design, denom = features[nb:], scale[nb:]
    data_hour = {k[5:]: v for k, v in w.items() if k.startswith("hour_")}
    hour = score_hour(data, dict(pool="standard", **data_hour)) / denom[:, None] ** 2
    z = ((design - w["daily_mean"]) / w["daily_sd"]).clip(-4, 4)
    ridge = w["daily_intercept"] + z @ w["daily_beta"]
    tree = _forest(design, w)
    prior = risk_prior(data, "standard", top) / denom
    pick = np.arange(n), top - 1
    scores = np.column_stack((hour[pick], phys[pick], ridge[pick], tree[pick], prior))
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite gate score")
    return top, scores, action(top, scores, tau, 8)


def decide(target, folder, seed):
    """Pass only issue-time fields. Slot 9 is fixed fusion, 1..8 use the top item."""
    if seed not in SEEDS or np.any(np.asarray(target["part"]) != 5):
        raise ValueError("Expected original CN seeds and new test windows")
    if np.any(np.asarray(target["site"]) <= 2):
        raise ValueError("New station IDs must be distinct from source IDs 1 and 2")
    if "standard_ids" in target:
        ids = np.asarray(target["standard_ids"])
        if ids.shape != (len(target["site"]), 8) or np.any(np.diff(np.sort(ids, axis=1)) == 0):
            raise ValueError("Expected eight different candidates per day")
    return _apply(target, folder, "k8", int(seed))
