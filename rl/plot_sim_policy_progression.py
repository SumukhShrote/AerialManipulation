from pathlib import Path
import json
import csv

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path("/home/sumukh/AerialManipulation")

CONFIG = (
    ROOT
    / "configs"
    / "benchmarks"
    / "aggressiveness_original_sim_policy_progression.json"
)

CFG = json.loads(
    CONFIG.read_text()
)

RUN_ROOT = (
    ROOT
    / CFG["output_dir"]
)

OUT = (
    RUN_ROOT
    / "policy_progression_analysis"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def slugify(text):
    out = []

    for c in text.lower():
        if c.isalnum():
            out.append(c)
        else:
            out.append("_")

    return "_".join(
        part
        for part in "".join(out).split("_")
        if part
    )


def policy_name(policy):
    run = policy["run"]

    if "2026-05-20" in run:
        return "June"

    if "2026-07-13" in run:
        return "August"

    if "2026-10-05" in run:
        return "October"

    return policy["label"]


records = []

for i, policy in enumerate(
    CFG["policies"]
):
    folder = (
        RUN_ROOT
        / f"{i:02d}_{slugify(policy['label'])}"
    )

    trace_path = (
        folder
        / "trace.npz"
    )

    metrics_path = (
        folder
        / "metrics.json"
    )

    if not trace_path.is_file():
        raise FileNotFoundError(
            trace_path
        )

    if not metrics_path.is_file():
        raise FileNotFoundError(
            metrics_path
        )

    trace = np.load(
        trace_path
    )

    metrics = json.loads(
        metrics_path.read_text()
    )

    name = policy_name(
        policy
    )

    t = np.asarray(
        trace["t"],
        dtype=float,
    )

    d = np.asarray(
        trace["distance_xy"],
        dtype=float,
    )

    d0 = float(
        metrics["initial_distance_m"]
    )

    d_norm = (
        d
        / d0
    )

    records.append(
        {
            "name": name,
            "t": t,
            "distance_xy": d,
            "normalized_distance": d_norm,
            "metrics": metrics,
        }
    )


order = {
    "June": 0,
    "August": 1,
    "October": 2,
}

records.sort(
    key=lambda r: order.get(
        r["name"],
        100,
    )
)


# =====================================================================
# Plot 1 — identical quantity to hardware plot
# =====================================================================

fig, ax = plt.subplots(
    figsize=(8.0, 5.0)
)

for r in records:
    ax.plot(
        r["t"],
        r["normalized_distance"],
        linewidth=2.4,
        label=r["name"],
    )

for threshold in (
    0.75,
    0.50,
    0.25,
):
    ax.axhline(
        threshold,
        linestyle="--",
        linewidth=0.8,
        alpha=0.35,
    )

ax.set_xlim(
    0.0,
    2.5,
)

ax.set_ylim(
    -0.05,
    1.08,
)

ax.set_xlabel(
    "Time after goal command (s)"
)

ax.set_ylabel(
    "Normalized XY distance remaining"
)

ax.set_title(
    "Original simulator RL policy progression"
)

ax.grid(
    True,
    alpha=0.20,
)

ax.legend(
    frameon=True,
)

fig.tight_layout()

fig.savefig(
    OUT
    / "sim_normalized_xy_distance.png",
    dpi=300,
)

fig.savefig(
    OUT
    / "sim_normalized_xy_distance.pdf",
)

plt.close(fig)


# =====================================================================
# AUC
# =====================================================================

AUC_END = 1.50

rows = []

for r in records:
    t = r["t"]
    d = r["normalized_distance"]

    mask = (
        (t >= 0.0)
        & (t <= AUC_END)
        & np.isfinite(d)
    )

    tt = t[mask]
    dd = d[mask]

    if len(tt) < 2:
        auc = float("nan")

    else:
        if tt[-1] < AUC_END:
            d_end = np.interp(
                AUC_END,
                t,
                d,
            )

            tt = np.append(
                tt,
                AUC_END,
            )

            dd = np.append(
                dd,
                d_end,
            )

        auc = float(
            np.trapz(
                dd,
                tt,
            )
        )

    m = r["metrics"]

    rows.append(
        {
            "policy": r["name"],
            "t75_s": m["t_rel_75_s"],
            "t50_s": m["t_rel_50_s"],
            "t25_s": m["t_rel_25_s"],
            "t10_s": m["t_rel_10_s"],
            "auc_normalized_distance_1p5s": auc,
        }
    )


csv_path = (
    OUT
    / "sim_policy_progression.csv"
)

with csv_path.open(
    "w",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        rows
    )


print()
print("=" * 100)
print("POLICY PROGRESSION — ORIGINAL SIM")
print("=" * 100)

for r in rows:
    print()
    print(r["policy"])
    print(
        "  t75/t50/t25/t10 : "
        f"{float(r['t75_s']):.4f} / "
        f"{float(r['t50_s']):.4f} / "
        f"{float(r['t25_s']):.4f} / "
        f"{float(r['t10_s']):.4f} s"
    )
    print(
        "  AUC 0–1.5 s      : "
        f"{float(r['auc_normalized_distance_1p5s']):.5f}"
    )

print()
print("[OK]", OUT / "sim_normalized_xy_distance.png")
print("[OK]", csv_path)
