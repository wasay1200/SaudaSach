"""FYP-I completion experiments declared in the proposal but absent from the first frozen study.

E1  Causal TCN comparator (ordinary and augmented, three seeds), same split, budget and selection rule.
E2  Generator-held-out evaluation of the augmented CNN (both directions, three seeds).
E3  Evidence-duration study: first 2, 4 and 6 seconds scored with 2 s windows every 0.5 s;
    the aggregation rule is chosen on development data only.
E4  Proposal metrics missing from the first study for every model: macro-F1, detection rate at a
    development-selected <=5% false-positive operating point, and three-outcome coverage.

The final test partition was opened once for the first study (reports/final_test_access.json).
These experiments reuse that partition, so they are reported as supplementary completions of the
proposal, not as an independent confirmation. Every model, threshold and rule below is frozen from
development data before test scoring; nothing is retuned after test results are produced.
"""

import json, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, roc_curve
from .common import (
    ROOT,
    CONFIG,
    read_csv,
    write_json,
    sha,
    assert_disjoint,
    seed_all,
    stable_seed,
    run_provenance,
)
from .data import load_cache
from .models import CompactCNN
from .train import TrainingData, clip_scores
from .metrics import metrics, threshold_from_dev, bootstrap_ba
from .audio import load_audio, windows, logmel, condition, SR

ART = ROOT / "artifacts" / "extended"
REP = ROOT / "reports" / "extended"
TRAIN_CONDS = ["clean", "noise20", "noise10", "opus24", "gsm13", "noise10_opus24", "noise10_gsm13"]
DEV_CONDS = CONFIG["development_selection_conditions"]
TEST_CONDS = CONFIG["test_conditions"]
DURATIONS = [2, 4, 6]
FPR_TARGET = 0.05


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.pad = 2 * dilation
        self.conv1 = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.bn2(self.conv2(nn.functional.pad(y, (self.pad, 0))))
        return torch.relu(x + y)


class CausalTCN(nn.Module):
    """Small causal TCN over 64 log-mel frames. Each frame logit depends only on the current and
    previous 60 frames (0.6 s); the window score is the mean of frame logits, so scores can be
    emitted incrementally in a stream. No pretrained weights."""

    def __init__(self, mean=None, std=None, channels=32, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(np.zeros((64, 1), np.float32) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(np.ones((64, 1), np.float32) if std is None else std, dtype=torch.float32))
        self.inp = nn.Sequential(nn.Conv1d(64, channels, 1), nn.BatchNorm1d(channels), nn.ReLU())
        self.blocks = nn.Sequential(*[CausalBlock(channels, d) for d in dilations])
        self.head = nn.Sequential(nn.Conv1d(channels, 16, 1), nn.ReLU(), nn.Dropout(0.2), nn.Conv1d(16, 1, 1))
        self.receptive_frames = 1 + sum(4 * d for d in dilations)

    def frame_logits(self, x):
        return self.head(self.blocks(self.inp((x - self.mean) / self.std))).squeeze(1)

    def forward(self, x):
        return self.frame_logits(x).mean(dim=1)


ARCH = {"cnn": CompactCNN, "tcn": CausalTCN}


def _setup():
    rows = read_csv(ROOT / "manifests/splits.csv")
    assert_disjoint(rows)
    offsets = np.load(ROOT / "data/cache/offsets.npy")
    labels = np.array([int(r["label"]) for r in rows])
    return rows, offsets, labels


def _windows(ids, offsets):
    return np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in ids])


def _fit(name, arch, arrays, rows, offsets, labels, trainids, devids, augmented, seed, note):
    out = ART / name
    out.mkdir(parents=True, exist_ok=True)
    manifest_hash = sha(ROOT / "manifests/splits.csv")
    if (out / "metadata.json").exists():
        saved = json.loads((out / "metadata.json").read_text())
        if saved["manifest_sha256"] != manifest_hash or saved["config_sha256"] != sha(ROOT / "configs/study.json"):
            raise ValueError("Stale extended artifact " + name)
        return saved
    trainwindows = _windows(trainids, offsets)
    winlabels = np.repeat(labels, np.diff(offsets))
    stat = np.asarray(arrays["clean"][trainwindows], dtype=np.float32)
    mean = stat.mean(axis=(0, 2))[:, None]
    std = np.maximum(stat.std(axis=(0, 2))[:, None], 1.0)
    del stat
    seed_all(seed)
    model = ARCH[arch](mean, std)
    ds = TrainingData(arrays, trainwindows, winlabels, augmented, seed)
    loader = DataLoader(ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    pos = sum(winlabels[trainwindows])
    neg = len(trainwindows) - pos
    lossfn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=0.001)
    history, best, stale, started = [], -1, 0, time.time()
    for epoch in range(CONFIG["epochs"]):
        model.train()
        ds.epoch = epoch
        total = 0
        for x, y in loader:
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
        vals = [metrics(labels[devids], clip_scores(model, arrays[c], devids, offsets), 0)["balanced_accuracy"] for c in DEV_CONDS]
        score = float(np.mean(vals))
        history.append({"epoch": epoch + 1, "loss": total / len(ds), "dev_mean_balanced_accuracy_at_zero": score})
        print("EXT", name, "epoch", epoch + 1, "loss", round(total / len(ds), 4), "dev", round(score, 4), flush=True)
        if score > best + 1e-6:
            best, stale = score, 0
            torch.save(model.state_dict(), out / "weights.pt")
        else:
            stale += 1
        write_json(out / "history.json", history)
        if stale >= CONFIG["patience"]:
            break
    model.load_state_dict(torch.load(out / "weights.pt", weights_only=True, map_location="cpu"))
    pooled = np.concatenate([clip_scores(model, arrays[c], devids, offsets) for c in DEV_CONDS])
    yy = np.tile(labels[devids], len(DEV_CONDS))
    threshold = threshold_from_dev(yy, pooled)
    width = float(max(0.1, 0.1 * (np.quantile(pooled, 0.75) - np.quantile(pooled, 0.25))))
    meta = {
        "architecture": arch,
        "variant": "augmented" if augmented else "ordinary",
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "threshold": threshold,
        "uncertainty_low": threshold - width,
        "uncertainty_high": threshold + width,
        "low_fpr_threshold": low_fpr_threshold(yy, pooled),
        "threshold_source": "pooled clean/noise10/opus24/gsm13 development clips only",
        "best_dev_selection": best,
        "epochs_run": len(history),
        "elapsed_seconds": time.time() - started,
        "manifest_sha256": manifest_hash,
        "config_sha256": sha(ROOT / "configs/study.json"),
        "training_window_count": len(ds),
        "pretrained_weights": False,
        "note": note,
        "provenance": run_provenance(),
    }
    if arch == "tcn":
        meta["receptive_field_frames"] = model.receptive_frames
    write_json(out / "metadata.json", meta)
    print("SAVED", name, flush=True)
    return meta


def low_fpr_threshold(y, scores, target=FPR_TARGET):
    """Lowest development threshold whose development false-positive rate is <= target."""
    f, t, th = roc_curve(y, scores, drop_intermediate=False)
    ok = np.where((f <= target) & np.isfinite(th))[0]
    return float(th[ok[np.argmax(t[ok])]])


def train_extended():
    rows, offsets, labels = _setup()
    arrays = {c: load_cache(c) for c in TRAIN_CONDS}
    trainids = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    devids = np.array([i for i, r in enumerate(rows) if r["split"] == "dev"])
    for augmented in [False, True]:
        for seed in CONFIG["seeds"]:
            name = f"tcn_{'augmented' if augmented else 'ordinary'}_seed{seed}"
            _fit(name, "tcn", arrays, rows, offsets, labels, trainids, devids, augmented, seed,
                 "E1 causal TCN comparator from the proposal")
    for held, label in [("tacotron", "tacotron"), ("tts", "tts")]:
        tr = np.array([i for i in trainids if rows[i]["generator"] != held])
        dv = np.array([i for i in devids if rows[i]["generator"] != held])
        for seed in CONFIG["seeds"]:
            _fit(f"cnn_augmented_without_{label}_seed{seed}", "cnn", arrays, rows, offsets, labels, tr, dv, True, seed,
                 f"E2 augmented CNN with the {held} family excluded from training and development")
    tcn = sorted(((json.loads((ART / f"tcn_{v}_seed{s}" / "metadata.json").read_text())["best_dev_selection"], f"tcn_{v}_seed{s}")
                  for v in ["ordinary", "augmented"] for s in CONFIG["seeds"]), key=lambda x: (-x[0], x[1]))
    write_json(ART / "selection.json", {
        "best_tcn": tcn[0][1],
        "criterion": "highest mean development balanced accuracy at zero (same rule as the first study)",
        "all_tcn": tcn,
        "weight_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sorted(ART.rglob("weights.pt"))},
        "final_test_seen_for_these_models": False,
    })
    print("Extended training complete", flush=True)


def _load(name):
    base = ART if (ART / name).exists() else ROOT / "artifacts"
    meta = json.loads((base / name / "metadata.json").read_text())
    arch = "tcn" if name.startswith("tcn") else "cnn"
    model = ARCH[arch]()
    model.load_state_dict(torch.load(base / name / "weights.pt", weights_only=True, map_location="cpu"))
    model.eval()
    return model, meta


def three_outcome(y, s, meta):
    low, high, thr = meta["uncertainty_low"], meta["uncertainty_high"], meta["threshold"]
    inconclusive = (s >= low) & (s <= high)
    decided = ~inconclusive
    pred = (s > thr).astype(int)
    out = {"coverage": float(decided.mean()), "inconclusive_rate": float(inconclusive.mean())}
    if decided.sum() and len(np.unique(y[decided])) == 2:
        yd, pd = y[decided], pred[decided]
        out["balanced_accuracy_decided"] = float(0.5 * ((pd[yd == 1] == 1).mean() + (pd[yd == 0] == 0).mean()))
        out["false_positive_rate_decided"] = float((pd[yd == 0] == 1).mean())
    return out


def extra_metrics(y, s, meta):
    pred = (s >= meta["threshold"]).astype(int)
    lp = (s >= meta["low_fpr_threshold"]).astype(int)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "low_fpr_operating_point": {
            "threshold": meta["low_fpr_threshold"],
            "development_fpr_target": FPR_TARGET,
            "test_false_positive_rate": float((lp[y == 0] == 1).mean()),
            "test_detection_rate": float((lp[y == 1] == 1).mean()),
        },
        "three_outcome": three_outcome(y, s, meta),
    }


def evaluate_extended():
    """One frozen test pass for the new models, plus E4 metrics for every model."""
    rows, offsets, labels = _setup()
    freeze = REP / "test_access.json"
    if freeze.exists():
        raise ValueError("Extended test evaluation already exists; reuse saved predictions.")
    sel = json.loads((ART / "selection.json").read_text())
    for f, digest in sel["weight_hashes"].items():
        if sha(ROOT / f) != digest:
            raise ValueError("Extended weights changed after selection")
    REP.mkdir(parents=True, exist_ok=True)
    write_json(freeze, {"started_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                        "selection_sha256": sha(ART / "selection.json"), "completed": False})
    arrays = {c: load_cache(c) for c in TEST_CONDS}
    devids = np.array([i for i, r in enumerate(rows) if r["split"] == "dev"])
    testids = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    groups = np.array([r["group"] for r in rows])
    gens = np.array([r["generator"] for r in rows])
    names = sorted([p.name for p in (ROOT / "artifacts").glob("cnn_*")]) + sorted([p.name for p in ART.glob("tcn_*")]) + sorted([p.name for p in ART.glob("cnn_augmented_without_*")])
    results, preds = {}, []
    for name in names:
        model, meta = _load(name)
        if "low_fpr_threshold" not in meta:  # first-study models: derive the operating point from development data only
            pooled = np.concatenate([clip_scores(model, arrays[c], devids, offsets) for c in DEV_CONDS])
            meta["low_fpr_threshold"] = low_fpr_threshold(np.tile(labels[devids], len(DEV_CONDS)), pooled)
        ids = testids
        if "_without_" in name:
            held = "tacotron" if "tacotron" in name else "tts"
            ids = np.array([i for i in testids if gens[i] in ["genuine", held]])
        results[name] = {"low_fpr_threshold_from_dev": meta["low_fpr_threshold"], "conditions": {}}
        for c in TEST_CONDS:
            s = clip_scores(model, arrays[c], ids, offsets)
            y = labels[ids]
            m = metrics(y, s, meta["threshold"])
            m.update(extra_metrics(y, s, meta))
            if name.startswith("tcn_") or "_without_" in name:
                m["balanced_accuracy_ci95"] = bootstrap_ba(y, s, groups[ids], meta["threshold"])
            results[name]["conditions"][c] = m
            if name.startswith("tcn_") or "_without_" in name:
                preds += [{"model": name, "condition": c, "path": rows[i]["path"], "label": int(labels[i]), "score": float(v)} for i, v in zip(ids, s)]
        print("EVAL", name, flush=True)
    write_json(REP / "test_metrics.json", results)
    import csv, gzip
    with gzip.open(REP / "test_predictions.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(preds[0]))
        w.writeheader(); w.writerows(preds)
    write_json(freeze, {**json.loads(freeze.read_text()), "completed": True,
                        "predictions_sha256": sha(REP / "test_predictions.csv.gz")})


def _duration_features(rows, ids, cond, bank):
    """Rolling 2 s windows every 0.5 s over the first 6 s, with the same deterministic degradation as the caches."""
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        r = rows[i]
        y = load_audio(ROOT / "data/raw" / r["path"], max_seconds=6)
        paths = bank[r["split"]]
        npth = paths[stable_seed(r["path"], cond) % len(paths)]
        z = condition(y, cond, npth, r["path"] + ":" + cond)
        out = {}
        for d in DURATIONS:
            seg = z[: int(d * SR)]
            out[d] = np.stack([logmel(w) for w in windows(seg, 0.5)]).astype(np.float32)
        return out

    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(one, ids))


def _aggregate(v, rule):
    return float(np.median(v)) if rule == "median" else float(np.mean(v))


def duration_study():
    """E3. Rule chosen on development data; test scored once with the frozen rule."""
    rows, offsets, labels = _setup()
    REP.mkdir(parents=True, exist_ok=True)
    noises = read_csv(ROOT / "data/noise/manifest.csv")
    bank = {p: [ROOT / "data/noise/audio" / r["filename"] for r in noises if r["split"] == p] for p in ["train", "dev", "test"]}
    sel = json.loads((ART / "selection.json").read_text())
    deployed = json.loads((ROOT / "artifacts/selection.json").read_text())["selected"]
    models = {n: _load(n) for n in [deployed, sel["best_tcn"]]}
    devids = np.array([i for i, r in enumerate(rows) if r["split"] == "dev"])
    testids = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    cache = ROOT / "data/cache/duration"
    cache.mkdir(parents=True, exist_ok=True)

    def scores(part, ids, cond):
        f = cache / f"{part}_{cond}.npz"
        if not f.exists():
            feats = _duration_features(rows, ids, cond, bank)
            out = {}
            for name, (model, _) in models.items():
                for d in DURATIONS:
                    with torch.no_grad():
                        out[f"{name}|{d}"] = np.array([model(torch.from_numpy(x[d])).numpy() for x in feats], dtype=object)
            np.savez(f, **{k: np.array(list(v), dtype=object) for k, v in out.items()})
        z = np.load(f, allow_pickle=True)
        return {k: list(z[k]) for k in z.files}

    rule = {}
    dev_table = {}
    for name in models:
        best = None
        for r in ["mean", "median"]:
            vals = []
            for cond in DEV_CONDS:
                sc = scores("dev", devids, cond)
                for d in DURATIONS:
                    s = np.array([_aggregate(v, r) for v in sc[f"{name}|{d}"]])
                    vals.append(metrics(labels[devids], s, 0)["balanced_accuracy"])
            dev_table[f"{name}|{r}"] = float(np.mean(vals))
            if best is None or np.mean(vals) > best[0] + 1e-9:
                best = (float(np.mean(vals)), r)
        rule[name] = best[1]
    write_json(REP / "duration_rule.json", {"rule": rule, "development_mean_ba_at_zero": dev_table,
                                            "frozen_before_test": True})
    # Host processing cost per 0.5 s update: one 2 s window frontend + inference (CPU host, not a phone).
    y = load_audio(ROOT / "data/raw" / rows[int(testids[0])]["path"], max_seconds=2)
    cost = {}
    for name, (model, _) in models.items():
        lat = []
        for _ in range(60):
            t = time.perf_counter()
            with torch.no_grad():
                model(torch.from_numpy(logmel(np.pad(y, (0, max(0, 2 * SR - len(y))))[: 2 * SR])[None]))
            lat.append(time.perf_counter() - t)
        lat = np.array(lat[10:])
        cost[name] = {"median_ms_per_update": float(np.median(lat) * 1000), "p95_ms_per_update": float(np.quantile(lat, 0.95) * 1000)}
    results = {}
    for name, (model, meta) in models.items():
        for cond in DEV_CONDS:
            sc = scores("test", testids, cond)
            for d in DURATIONS:
                s = np.array([_aggregate(v, rule[name]) for v in sc[f"{name}|{d}"]])
                y = labels[testids]
                m = metrics(y, s, meta["threshold"])
                m["three_outcome"] = three_outcome(y, s, meta)
                m["windows_per_clip_median"] = float(np.median([len(v) for v in sc[f"{name}|{d}"]]))
                results.setdefault(name, {}).setdefault(cond, {})[f"{d}s"] = m
    write_json(REP / "duration_study.json", {"aggregation_rule": rule, "host_cost": cost, "results": results,
                                             "note": "Clips shorter than the evidence duration use all available audio. Host CPU timing only; Android timing is FYP-II."})
    print("Duration study complete", flush=True)
