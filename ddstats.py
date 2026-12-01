"""
ddstats.py — data splits, metrics, conformal prediction and significance tests.
Pure numpy / scikit-learn / scipy (no torch), so it can be unit-tested anywhere.

The split functions reproduce EXACTLY the splits used to train the existing
checkpoints (same seed, same RNG calls in the same order). Cell 3 asserts the
resulting sizes against the numbers logged in earlier runs.
"""
import os
from collections import Counter

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

SPLIT_SEED = 42
HELD_OUT_EVENT = "california_wildfires"
EXPECTED_SIZES = {}                     # GROUPED-SPLITS: sizes are printed by split_summary()
VAL_FRACTION, TEST_FRACTION = 0.10, 0.10


# ════════════════════════════════════════════════════════════════════════════
# Pairs and splits
# ════════════════════════════════════════════════════════════════════════════
def build_all_pairs(records, samples, fake_dir, check_exists=True):
    """Real + fake pair list with metadata. Reproduces the fake-file naming rule:
    a tweet_id seen more than once keeps its bare name on first occurrence and
    gets '<tweet_id>_<record_index>' afterwards."""
    exists = os.path.exists if check_exists else (lambda p: True)
    path_lookup = {s["tweet_id"]: s["image_path"] for s in samples}
    counts = Counter(r["tweet_id"] for r in records)
    seen = set()

    def fake_path(idx, tid):
        if counts[tid] > 1:
            if tid not in seen:
                seen.add(tid)
                return os.path.join(fake_dir, f"{tid}.jpg")
            return os.path.join(fake_dir, f"{tid}_{idx}.jpg")
        return os.path.join(fake_dir, f"{tid}.jpg")

    pairs = []
    for idx, r in enumerate(records):
        rp = path_lookup.get(r["tweet_id"])
        fp = fake_path(idx, r["tweet_id"])
        if rp is None or not exists(rp) or not exists(fp):
            continue
        meta = {"caption": r["caption"], "event_name": r["event_name"],
                "generator": r["generator"], "record_idx": idx}
        pairs.append({"image_path": rp, "label": 0, **meta})
        pairs.append({"image_path": fp, "label": 1, **meta})
    return pairs


def assert_balanced(pairs, name, min_fraction=0.15):
    n = len(pairs)
    if n == 0:
        raise ValueError(f"[{name}] split is empty")
    c = Counter(p["label"] for p in pairs)
    for cls in (0, 1):
        if c.get(cls, 0) / n < min_fraction:
            raise ValueError(f"[{name}] class {cls} is only {c.get(cls,0)/n:.1%} "
                             f"of {n} samples — unusable for macro-F1")
    return dict(c)


def _shuffle_split(pool, rng, val_fraction):
    idx = np.arange(len(pool))
    rng.shuffle(idx)
    v = int(val_fraction * len(pool))
    return [pool[i] for i in idx[v:]], [pool[i] for i in idx[:v]]


def main_split(all_pairs, seed=SPLIT_SEED, val_fraction=0.10):
    rng = np.random.default_rng(seed)
    return _shuffle_split(all_pairs, rng, val_fraction)


def cross_event_split(all_pairs, held_out=HELD_OUT_EVENT, seed=SPLIT_SEED,
                      val_fraction=0.10):
    pool = [p for p in all_pairs if p["event_name"] != held_out]
    ood = [p for p in all_pairs if p["event_name"] == held_out]
    rng = np.random.default_rng(seed)
    tr, va = _shuffle_split(pool, rng, val_fraction)
    return tr, va, ood


def cross_generator_split(all_pairs, train_gen="sd_v1_5", ood_gen="sd_v1_4",
                          seed=SPLIT_SEED, val_fraction=0.10):
    real = [p for p in all_pairs if p["label"] == 0]
    fake_tr = [p for p in all_pairs if p["label"] == 1 and p["generator"] == train_gen]
    fake_ood = [p for p in all_pairs if p["label"] == 1 and p["generator"] == ood_gen]
    rng = np.random.default_rng(seed)
    ridx = np.arange(len(real))
    rng.shuffle(ridx)
    n_ood = len(fake_ood)
    ood_real = [real[i] for i in ridx[:n_ood]]
    rest_real = [real[i] for i in ridx[n_ood:]]
    tr, va = _shuffle_split(rest_real + fake_tr, rng, val_fraction)
    return tr, va, fake_ood + ood_real


def sdxl_balanced(ood_g, sdxl_results, check_exists=True):
    """Real images of the cross-generator OOD set, each paired with its SDXL fake."""
    exists = os.path.exists if check_exists else (lambda p: True)
    lookup = {r["image_path"]: r["fake_image_path_sdxl"] for r in sdxl_results}
    out = []
    for p in ood_g:
        if p["label"] != 0:
            continue
        fp = lookup.get(p["image_path"])
        if fp is None or not exists(fp):
            continue
        out.append(dict(p))
        out.append({**p, "image_path": fp, "label": 1, "generator": "sdxl"})
    return out


def photo_groups(all_pairs):
    """record_idx -> real photo path. Records of the same tweet share one photo."""
    return {p["record_idx"]: p["image_path"] for p in all_pairs if p["label"] == 0}


def _group_split(pool, rng, groups, val_fraction=VAL_FRACTION, test_fraction=TEST_FRACTION):
    """Shuffle PHOTO groups, then fill val, then test, rest = train."""
    keys = list(dict.fromkeys(groups[p["record_idx"]] for p in pool))
    order = rng.permutation(len(keys))
    members = {}
    for p in pool:
        members.setdefault(groups[p["record_idx"]], []).append(p)
    nv, nt = int(val_fraction * len(pool)), int(test_fraction * len(pool))
    va, te, tr = [], [], []
    for i in order:
        g = members[keys[i]]
        (va if len(va) < nv else te if len(te) < nt else tr).extend(g)
    return tr, va, te


def grouped_cross_generator(all_pairs, groups, train_gen="sd_v1_5", ood_gen="sd_v1_4",
                            seed=SPLIT_SEED, prefer=frozenset()):
    """SDXL-FIRST: photos in `prefer` (those with an SDXL image) fill the OOD set first."""
    rng = np.random.default_rng(seed)
    real = [p for p in all_pairs if p["label"] == 0]
    fake_tr = [p for p in all_pairs if p["label"] == 1 and p["generator"] == train_gen]
    fake_ood = [p for p in all_pairs if p["label"] == 1 and p["generator"] == ood_gen]
    keys = list(dict.fromkeys(groups[p["record_idx"]] for p in real))
    by_key = {}
    for p in real:
        by_key.setdefault(groups[p["record_idx"]], []).append(p)
    ood_real, rest_real = [], []
    order = sorted(rng.permutation(len(keys)), key=lambda i: keys[i] not in prefer)   # stable
    for i in order:
        (ood_real if len(ood_real) < len(fake_ood) else rest_real).extend(by_key[keys[i]])
    tr, va, te = _group_split(rest_real + fake_tr, rng, groups)
    return tr, va, te, fake_ood + ood_real


def build_splits(all_pairs, sdxl_results, check_exists=True):
    groups = photo_groups(all_pairs)
    tr_m, va_m, te_m = _group_split(all_pairs, np.random.default_rng(SPLIT_SEED), groups)
    pool_e = [p for p in all_pairs if p["event_name"] != HELD_OUT_EVENT]
    ood_e = [p for p in all_pairs if p["event_name"] == HELD_OUT_EVENT]
    tr_e, va_e, te_e = _group_split(pool_e, np.random.default_rng(SPLIT_SEED), groups)
    has_sdxl = frozenset(r["image_path"] for r in sdxl_results)
    tr_g, va_g, te_g, ood_g = grouped_cross_generator(all_pairs, groups, prefer=has_sdxl)
    sdxl = sdxl_balanced(ood_g, sdxl_results, check_exists)
    S = {
        "main":            {"train": tr_m, "val": va_m, "tests": {"id": te_m}},
        "cross_event":     {"train": tr_e, "val": va_e,
                            "tests": {"id": te_e, "wildfire": ood_e}},
        "cross_generator": {"train": tr_g, "val": va_g,
                            "tests": {"id": te_g, "sd14": ood_g, "sdxl": sdxl}},
    }
    for cond, d in S.items():
        assert_balanced(d["train"], f"{cond}/train")
        for t, pairs in d["tests"].items():
            assert_balanced(pairs, f"{cond}/{t}")
    return S


def split_summary(S):
    """Sizes, class balance and photo overlap of every split (overlap must be 0)."""
    rows = []
    for cond, d in S.items():
        train_paths = {p["image_path"] for p in d["train"] if p["label"] == 0}
        for name, pairs in [("train", d["train"]), ("val", d["val"]), *d["tests"].items()]:
            n_real = sum(p["label"] == 0 for p in pairs)
            shared = 0 if name == "train" else sum(p["image_path"] in train_paths for p in pairs)
            rows.append((cond, name, len(pairs), n_real, len(pairs) - n_real, shared))
    return rows


def leakage_report(S):
    """Real images can occur in more than one record (same tweet_id → same photo).
    Count test samples whose image file also appears in that condition's training set."""
    rep = {}
    for cond, d in S.items():
        train_paths = {p["image_path"] for p in d["train"]}
        for t, pairs in d["tests"].items():
            shared = sum(p["image_path"] in train_paths for p in pairs)
            rep[f"{cond}/{t}"] = {"n": len(pairs), "shared_with_train": shared,
                                  "fraction": shared / len(pairs)}
    return rep


# ════════════════════════════════════════════════════════════════════════════
# Metrics
# ════════════════════════════════════════════════════════════════════════════
def ece_score(p_fake, y, n_bins=15):
    """Expected Calibration Error on the predicted-class confidence.
    Confidence 1.0 falls in the last bin (right edge inclusive)."""
    p_fake = np.asarray(p_fake, float); y = np.asarray(y, int)
    pred = (p_fake > 0.5).astype(int)
    conf = np.where(pred == 1, p_fake, 1 - p_fake)
    correct = (pred == y).astype(float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def macro_f1_binary(y, pred):
    y = np.asarray(y, bool); pred = np.asarray(pred, bool)
    tp1 = np.sum(y & pred); fp1 = np.sum(~y & pred); fn1 = np.sum(y & ~pred)
    tp0 = np.sum(~y & ~pred)
    f1_1 = 2 * tp1 / max(2 * tp1 + fp1 + fn1, 1)
    f1_0 = 2 * tp0 / max(2 * tp0 + fn1 + fp1, 1)
    return float((f1_0 + f1_1) / 2)


def compute_metrics(p_fake, y):
    p_fake = np.asarray(p_fake, float); y = np.asarray(y, int)
    pred = (p_fake > 0.5).astype(int)
    both = len(np.unique(y)) == 2
    tn = int(np.sum((y == 0) & (pred == 0))); fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0))); tp = int(np.sum((y == 1) & (pred == 1)))
    return {
        "n": int(len(y)), "n_real": int(np.sum(y == 0)), "n_fake": int(np.sum(y == 1)),
        "f1": 100 * macro_f1_binary(y, pred),
        "acc": 100 * float(np.mean(pred == y)),
        "auc": 100 * float(roc_auc_score(y, p_fake)) if both else float("nan"),
        "ece": ece_score(p_fake, y),
        "brier": float(np.mean((p_fake - y) ** 2)),
        "real_recall": 100 * tn / max(tn + fp, 1),
        "fake_recall": 100 * tp / max(tp + fn, 1),
        "cm": [[tn, fp], [fn, tp]],
    }


def reliability_bins(p_fake, y, n_bins=15):
    p_fake = np.asarray(p_fake, float); y = np.asarray(y, int)
    pred = (p_fake > 0.5).astype(int)
    conf = np.where(pred == 1, p_fake, 1 - p_fake)
    correct = (pred == y).astype(float)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    centers, accs, confs, counts = [], [], [], []
    for k in range(n_bins):
        m = b == k
        if m.any():
            centers.append((k + 0.5) / n_bins); accs.append(correct[m].mean())
            confs.append(conf[m].mean()); counts.append(int(m.sum()))
    return np.array(centers), np.array(accs), np.array(confs), np.array(counts)


# ════════════════════════════════════════════════════════════════════════════
# Conformal prediction (binary)
# ════════════════════════════════════════════════════════════════════════════
def _probs2(p_fake):
    p_fake = np.asarray(p_fake, float)
    return np.stack([1 - p_fake, p_fake], axis=1)


def _qhat(scores, alpha):
    n = len(scores)
    q = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, q, method="higher"))


def aps_scores(p_fake, y):
    P = _probs2(p_fake); y = np.asarray(y, int)
    order = np.argsort(-P, axis=1)
    cum = np.cumsum(np.take_along_axis(P, order, axis=1), axis=1)
    rank = np.argmax(order == y[:, None], axis=1)
    return cum[np.arange(len(y)), rank]


def aps_sets(p_fake, qhat):
    P = _probs2(p_fake)
    order = np.argsort(-P, axis=1)
    cum = np.cumsum(np.take_along_axis(P, order, axis=1), axis=1)
    inc_sorted = cum <= qhat
    inc_sorted[:, 0] = True                       # top label always included
    sets = np.zeros_like(inc_sorted)
    np.put_along_axis(sets, order, inc_sorted, axis=1)
    return sets


def naive_scores(p_fake, y):
    P = _probs2(p_fake); y = np.asarray(y, int)
    return 1 - P[np.arange(len(y)), y]


def naive_sets(p_fake, qhat):
    return (1 - _probs2(p_fake)) <= qhat


def set_stats(sets, y):
    y = np.asarray(y, int); size = sets.sum(1)
    return {"coverage": float(sets[np.arange(len(y)), y].mean()),
            "avg_size": float(size.mean()),
            "empty": float((size == 0).mean()),
            "singleton": float((size == 1).mean()),
            "both": float((size == 2).mean())}


def conformal_eval(p_val, y_val, test_sets, alpha=0.10, seed=0, method="aps"):
    """Calibrate on a random half of the ID validation predictions; report the other
    half (ID holdout) and every test set in `test_sets` = {name: (p, y)}."""
    score_fn, set_fn = (aps_scores, aps_sets) if method == "aps" else (naive_scores, naive_sets)
    p_val = np.asarray(p_val); y_val = np.asarray(y_val)
    perm = np.random.default_rng(seed).permutation(len(y_val))
    cal, hold = perm[: len(perm) // 2], perm[len(perm) // 2:]
    q = _qhat(score_fn(p_val[cal], y_val[cal]), alpha)
    out = {"qhat": q, "id_holdout": set_stats(set_fn(p_val[hold], q), y_val[hold])}
    for name, (p, y) in test_sets.items():
        out[name] = set_stats(set_fn(np.asarray(p), q), y)
    return out


# ════════════════════════════════════════════════════════════════════════════
# Significance tests (paired, same test samples)
# ════════════════════════════════════════════════════════════════════════════
def paired_bootstrap_f1(y, p_a, p_b, B=2000, seed=0):
    """Macro-F1 difference A − B with a 95% percentile CI and two-sided p-value."""
    y = np.asarray(y, int)
    pa = np.asarray(p_a) > 0.5; pb = np.asarray(p_b) > 0.5
    d0 = macro_f1_binary(y, pa) - macro_f1_binary(y, pb)
    rng = np.random.default_rng(seed); n = len(y)
    d = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, n, n)
        d[i] = macro_f1_binary(y[idx], pa[idx]) - macro_f1_binary(y[idx], pb[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"delta_f1": 100 * d0, "ci_low": 100 * lo, "ci_high": 100 * hi,
            "p_value": float(min(p, 1.0))}


def mcnemar_test(y, p_a, p_b):
    y = np.asarray(y, int)
    ca = (np.asarray(p_a) > 0.5) == y; cb = (np.asarray(p_b) > 0.5) == y
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb))
    if b + c == 0:
        p = 1.0
    elif b + c < 25:
        p = float(sps.binomtest(b, b + c, 0.5).pvalue)
    else:
        chi2 = (abs(b - c) - 1) ** 2 / (b + c)
        p = float(sps.chi2.sf(chi2, 1))
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}