"""Write reports/extended/EXTENDED_RESULTS.md and figures from the saved extended results."""
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports" / "extended"
CONDS = ["clean", "noise20", "noise10", "noise5", "opus24", "gsm13", "noise10_opus24", "noise10_gsm13", "opus12"]
tm = json.loads((REP / "test_metrics.json").read_text())
first = json.loads((ROOT / "reports/test_metrics.json").read_text())
sel = json.loads((ROOT / "artifacts/extended/selection.json").read_text())
dur = json.loads((REP / "duration_study.json").read_text())
rule = json.loads((REP / "duration_rule.json").read_text())


def mean_sd(prefix, cond, key="balanced_accuracy", src=tm):
    v = [src[f"{prefix}_seed{s}"]["conditions"][cond][key] if "conditions" in src[f"{prefix}_seed{s}"] else src[f"{prefix}_seed{s}"][cond][key] for s in [42, 123, 2024]]
    return 100 * np.mean(v), 100 * np.std(v)


L = ["# FYP-I completion experiments", "",
     "Protocol: `docs/EXTENDED_PROTOCOL.md`. The test partition was already opened once for the first study, so these are supplementary results on an already-seen partition. All choices were frozen on development data before the single extended test pass.", "",
     "## E1 Causal TCN against the CNN (mean ± sd balanced accuracy %, 3 seeds)", "",
     "| Condition | CNN ordinary | CNN augmented | TCN ordinary | TCN augmented |", "|---|---:|---:|---:|---:|"]
for c in CONDS:
    a = [mean_sd(p, c, src=first) for p in ["cnn_ordinary", "cnn_augmented"]] + [mean_sd(p, c) for p in ["tcn_ordinary", "tcn_augmented"]]
    L.append(f"| {c} | " + " | ".join(f"{m:.1f} ± {s:.1f}" for m, s in a) + " |")
L += ["", f"Development-selected TCN: **{sel['best_tcn']}**.", "", "## E2 Generator held out from training (augmented CNN, 3 seeds; genuine + held-out family test clips)", "",
      "| Held-out family | Condition | BA % | EER % | FPR % |", "|---|---|---:|---:|---:|"]
for fam in ["tacotron", "tts"]:
    for c in ["clean", "noise10", "opus24", "gsm13"]:
        b, e, f = mean_sd(f"cnn_augmented_without_{fam}", c), mean_sd(f"cnn_augmented_without_{fam}", c, "eer"), mean_sd(f"cnn_augmented_without_{fam}", c, "false_positive_rate")
        L.append(f"| {fam} | {c} | {b[0]:.1f} ± {b[1]:.1f} | {e[0]:.1f} ± {e[1]:.1f} | {f[0]:.1f} ± {f[1]:.1f} |")
L += ["", "## E3 Evidence duration (2 s windows every 0.5 s)", "", f"Aggregation rule chosen on development data: {rule['rule']}.", ""]
for m, conds in dur["results"].items():
    L += [f"### {m}", "", "| Condition | Duration | BA % | FPR % | EER % | Inconclusive % |", "|---|---|---:|---:|---:|---:|"]
    for c, ds in conds.items():
        for d, v in ds.items():
            L.append(f"| {c} | {d} | {100*v['balanced_accuracy']:.1f} | {100*v['false_positive_rate']:.1f} | {100*v['eer']:.1f} | {100*v['three_outcome']['inconclusive_rate']:.1f} |")
    L.append("")
L += ["Host CPU cost per 0.5 s update (one 2 s window, frontend + inference): " + "; ".join(f"{k}: median {v['median_ms_per_update']:.1f} ms, p95 {v['p95_ms_per_update']:.1f} ms" for k, v in dur["host_cost"].items()) + ". Not a phone measurement.", "",
      "## E4 Proposal metrics for every neural model (clean test)", "", "| Model | Macro-F1 | Detection % at ≤5% dev-FPR threshold | Test FPR % at that threshold | Coverage % |", "|---|---:|---:|---:|---:|"]
for m in sorted(tm):
    v = tm[m]["conditions"]["clean"]
    L.append(f"| {m} | {v['macro_f1']:.3f} | {100*v['low_fpr_operating_point']['test_detection_rate']:.1f} | {100*v['low_fpr_operating_point']['test_false_positive_rate']:.1f} | {100*v['three_outcome']['coverage']:.1f} |")
(REP / "EXTENDED_RESULTS.md").write_text("\n".join(L) + "\n")

fig, axs = plt.subplots(1, len(dur["results"]), figsize=(10, 3.6), sharey=True)
axs = np.atleast_1d(axs)
for ax, (m, conds) in zip(axs, dur["results"].items()):
    for c, ds in conds.items():
        ax.plot([2, 4, 6], [100 * ds[f"{d}s"]["balanced_accuracy"] for d in [2, 4, 6]], marker="o", label=c)
    ax.set_title(m, fontsize=10); ax.set_xticks([2, 4, 6]); ax.set_xlabel("Seconds of audio available"); ax.grid(alpha=0.3)
axs[0].set_ylabel("Balanced accuracy %"); axs[-1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(REP / "duration.png", dpi=200)
print("Extended report written")
