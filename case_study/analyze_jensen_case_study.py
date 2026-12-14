"""
Case Study Pipeline: Public Stance Analysis of the Jensen Huang (NVIDIA CEO)
Leadership Crisis (Nov 5 – Dec 5, 2026).

Uses:
- Real timestamped English Hacker News posts & comments (official Algolia HN API)
- Cochran statistical random sampling with Finite Population Correction (95% CI, +-5% MOE)
- Qwen3.5-9B open-target stance detection via StanceDetector
- Publication-ready Matplotlib charts (timeline peaks, overall distribution, phase shifts)
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stance_engine import (
    CLASSES,
    StanceConfig,
    StanceDetector,
    cochran_sample_size,
    estimate_stance_confidence_interval,
)

CASE_DIR = ROOT_DIR / "case_study"
FIG_DIR = CASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA_CSV = CASE_DIR / "jensen_huang_hn_nov_dec_2026.csv"
OUT_CSV = CASE_DIR / "jensen_cochran_stance_results.csv"
SUMMARY_JSON = CASE_DIR / "jensen_analysis_summary.json"

STANCE_COLORS = {
    "FAVOR": "#2E8B57",
    "AGAINST": "#C0392B",
    "NEUTRAL": "#64748B",
}


def assign_phase(date_str: str) -> str:
    if date_str <= "2026-11-10":
        return "1. Affair & Probe\n(Nov 5–10)"
    if date_str <= "2026-11-15":
        return "2. Resignation Peak\n(Nov 11–15)"
    if date_str <= "2026-11-22":
        return "3. Interim & Petition\n(Nov 16–22)"
    if date_str <= "2026-11-26":
        return "4. Reinstatement\n(Nov 23–26)"
    return "5. Senate Hearings\n(Nov 27–Dec 5)"


def build_input_for_model(row) -> str:
    text = str(row["text"]).strip()
    title = str(row.get("story_title", "") or "").strip()
    if title and "jensen" not in text.lower():
        return f"[Thread: {title}]\n{text}"
    return text


def plot_timeline(df: pd.DataFrame, out_path: Path):
    all_dates = pd.date_range("2026-11-05", "2026-12-05", freq="D")
    daily = (
        df.groupby("date")
        .size()
        .reindex(all_dates.strftime("%Y-%m-%d"), fill_value=0)
    )
    dates_dt = pd.to_datetime(daily.index)
    counts = daily.values

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Shaded event windows
    ax.axvspan(pd.Timestamp("2026-11-08"), pd.Timestamp("2026-11-09"), color="#FEF3C7", alpha=0.55, zorder=1)
    ax.axvspan(pd.Timestamp("2026-11-11"), pd.Timestamp("2026-11-13"), color="#FEE2E2", alpha=0.55, zorder=1)
    ax.axvspan(pd.Timestamp("2026-11-23"), pd.Timestamp("2026-11-24"), color="#DCFCE7", alpha=0.55, zorder=1)
    ax.axvspan(pd.Timestamp("2026-12-03"), pd.Timestamp("2026-12-05"), color="#E0F2FE", alpha=0.55, zorder=1)

    ax.fill_between(dates_dt, counts, color="#2563EB", alpha=0.14, zorder=2)
    ax.plot(dates_dt, counts, color="#1D4ED8", linewidth=2.4, marker="o", markersize=4.5, zorder=3)

    # Highlight peak markers
    peaks = [
        ("2026-11-09", 26, "Affair & Board Probe\nBreaks (Nov 8–9: 26/day)", (pd.Timestamp("2026-11-05"), 72), "#B45309"),
        ("2026-11-12", 134, "PEAK 1: Resignation\n(Nov 12: 134 posts)", (pd.Timestamp("2026-11-14"), 138), "#B91C1C"),
        ("2026-11-23", 102, "PEAK 2: Board Reinstates\nJensen Huang (Nov 23: 102)", (pd.Timestamp("2026-11-24"), 124), "#15803D"),
        ("2026-12-04", 39, "PEAK 3: Senate\nHearings (Dec 4: 39)", (pd.Timestamp("2026-11-28"), 78), "#0369A1"),
    ]
    for d_str, expected_v, label, xy_text, col in peaks:
        actual_v = int(daily.loc[d_str])
        dt_pt = pd.Timestamp(d_str)
        ax.scatter([dt_pt], [actual_v], color=col, s=70, zorder=5, edgecolor="white", linewidth=1.2)
        ax.annotate(
            label,
            xy=(dt_pt, actual_v),
            xytext=xy_text,
            fontsize=8.8,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=col, alpha=0.95, linewidth=1.0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.3, connectionstyle="arc3,rad=0.12"),
            zorder=6,
        )

    ax.set_ylim(0, max(counts) * 1.24)
    ax.set_xlim(pd.Timestamp("2026-11-04 12:00"), pd.Timestamp("2026-12-05 18:00"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=30, ha="right", fontsize=9.5, color="#334155")
    plt.yticks(fontsize=9.5, color="#334155")

    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.set_ylabel("Daily English Posts & Comments", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title(
        f"Public Discourse Timeline: Jensen Huang Leadership Crisis (Nov 5 – Dec 5, 2026 | N = {len(df):,} HN Posts)",
        fontsize=12.2,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_stance_distribution(sample_df: pd.DataFrame, pop_n: int, out_path: Path):
    vc = sample_df["Predicted_Stance"].value_counts()
    n_sample = len(sample_df)
    counts = [int(vc.get(c, 0)) for c in CLASSES]
    pcts = []
    moes = []
    for cnt in counts:
        p, m = estimate_stance_confidence_interval(cnt, n_sample, pop_n, confidence_level=95)
        pcts.append(p)
        moes.append(m)
    colors = [STANCE_COLORS[c] for c in CLASSES]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel 1: Percentage Bar Chart with 95% FPC Confidence Intervals
    ax1.set_facecolor("white")
    bars = ax1.bar(
        CLASSES,
        pcts,
        yerr=moes,
        capsize=6,
        color=colors,
        width=0.55,
        error_kw={"ecolor": "#0F172A", "lw": 1.4},
        zorder=3,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_ylim(0, max(p + m for p, m in zip(pcts, moes)) * 1.24)
    ax1.set_ylabel("Estimated Population Share (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax1.set_title("Stance Distribution (with 95% FPC CI)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.tick_params(axis="x", labelsize=10.5, colors="#0F172A")

    for bar, cnt, p, m in zip(bars, counts, pcts, moes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            p + m + 2.0,
            f"{p:.1f}% ± {m:.1f}%\n({cnt} posts)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel 2: Clean Donut Chart
    ax2.set_facecolor("white")
    labels = [f"{c}\n({p:.1f}%)" for c, p in zip(CLASSES, pcts)]
    ax2.pie(
        counts,
        labels=labels,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2.2},
        textprops={"fontsize": 10, "fontweight": "bold", "color": "#0F172A"},
    )
    ax2.text(
        0,
        0,
        f"Cochran Sample\nn = {n_sample:,}\n(of N = {pop_n:,})",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0F172A",
    )
    ax2.set_title("Overall Stance Share (Qwen3.5-9B)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    fig.suptitle(
        "Public Stance Toward Jensen Huang (NVIDIA CEO) — Cochran 95% CI Random Sample",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def plot_stance_by_phase(sample_df: pd.DataFrame, out_path: Path):
    phase_order = [
        "1. Affair & Probe\n(Nov 5–10)",
        "2. Resignation Peak\n(Nov 11–15)",
        "3. Interim & Petition\n(Nov 16–22)",
        "4. Reinstatement\n(Nov 23–26)",
        "5. Senate Hearings\n(Nov 27–Dec 5)",
    ]
    ct = pd.crosstab(sample_df["phase"], sample_df["Predicted_Stance"]).reindex(phase_order, fill_value=0)
    for c in CLASSES:
        if c not in ct.columns:
            ct[c] = 0
    ct = ct[CLASSES]
    totals = ct.sum(axis=1).replace(0, 1)
    pct_df = ct.div(totals, axis=0) * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x = np.arange(len(phase_order))
    bottom = np.zeros(len(phase_order))
    for cls in CLASSES:
        vals = pct_df[cls].values
        ax.bar(x, vals, bottom=bottom, width=0.56, label=cls, color=STANCE_COLORS[cls], edgecolor="white", linewidth=1.0, zorder=3)
        for i, v in enumerate(vals):
            if v >= 9.0:
                ax.text(
                    x[i],
                    bottom[i] + v / 2.0,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9.5,
                    fontweight="bold",
                    zorder=4,
                )
        bottom += vals

    x_labels = [f"{p}\n[n={int(ct.loc[p].sum())}]" for p in phase_order]
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.2, color="#1E293B")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Sampled Posts (%)", fontsize=10, fontweight="bold", color="#1E293B")
    ax.set_title(
        "How Public Stance Shifted Across Each Phase of the Jensen Huang Crisis",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    df = pd.read_csv(DATA_CSV)
    pop_n = len(df)
    print(f"Loaded {pop_n:,} English HN posts/comments ({df['date'].min()} to {df['date'].max()})")

    # Step 1: Timeline figure over full population (N = 919)
    plot_timeline(df, FIG_DIR / "fig1_timeline_peaks.png")
    print("[OK] Saved fig1_timeline_peaks.png")

    # Step 2: Cochran Statistical Random Sample (95% confidence, +-5% MOE)
    coch = cochran_sample_size(pop_n, confidence_level=95, margin_of_error=0.05)
    sample_n = coch["sample_size"]
    print(f"Cochran sample (95% CI, +-5% MOE): n = {sample_n} of N = {pop_n} ({coch['reduction_pct']}% compute reduction)")
    sample_df = df.sample(n=sample_n, random_state=42).sort_values("created_at").reset_index(drop=True)
    sample_df["phase"] = sample_df["date"].apply(assign_phase)

    # Step 3: Run Open-Target Stance Detection (Qwen3.5-9B, compact JSON mode)
    backend = "openrouter" if os.environ.get("OPENROUTER_API_KEY") or Path(ROOT_DIR / ".env").exists() else "ollama"
    model = "qwen/qwen3.5-9b" if backend == "openrouter" else "qwen3.5:9b"
    cfg = StanceConfig(
        backend=backend,
        model=model,
        target="Jensen Huang (NVIDIA CEO)",
        language="English",
        favor_desc=(
            "Supports, defends, or praises Jensen Huang's leadership, technical legacy, or reinstatement "
            "as NVIDIA CEO, or argues the controversy is overblown and he should lead NVIDIA."
        ),
        against_desc=(
            "Criticizes, condemns, or opposes Jensen Huang over the affair/conflict-of-interest scandal, "
            "corporate governance failures, security/export-control concerns, or his reinstatement as CEO."
        ),
        neutral_desc=(
            "Objective news headlines, factual timeline updates, legal/market/technical commentary, or "
            "balanced discussion without taking a clear stance for or against Jensen Huang."
        ),
        include_reason=False,
        max_workers=8 if backend == "openrouter" else 1,
        max_chars=3500,
    )
    detector = StanceDetector(cfg)
    inputs = [build_input_for_model(row) for _, row in sample_df.iterrows()]

    t0 = time.perf_counter()
    print(f"Tagging {len(inputs)} Cochran-sampled posts using {model} ({backend})...")

    def on_prog(done, total):
        if done % 50 == 0 or done == total:
            el = time.perf_counter() - t0
            print(f"  Progress: {done:3d}/{total} ({done*100/total:5.1f}%) | elapsed={el:.1f}s")

    preds = detector.predict_batch(inputs, progress_cb=on_prog, deduplicate=True)
    elapsed = time.perf_counter() - t0
    print(f"Completed tagging in {elapsed:.1f}s ({elapsed/len(inputs):.2f}s/post effective)")

    sample_df["Predicted_Stance"] = [p["stance"] for p in preds]
    sample_df["Confidence"] = [p["confidence"] for p in preds]

    # Save clean CSV
    out_export = sample_df[["id", "date", "type", "text", "Predicted_Stance", "Confidence"]].rename(
        columns={"id": "ID", "date": "Date", "type": "Type", "text": "Post"}
    )
    out_export.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved tagged Cochran results to {OUT_CSV}")

    # Step 4: Generate Stance Distribution & Phase Shift Charts
    plot_stance_distribution(sample_df, pop_n, FIG_DIR / "fig2_stance_distribution.png")
    plot_stance_by_phase(sample_df, FIG_DIR / "fig3_stance_by_phase.png")
    print("[OK] Saved fig2_stance_distribution.png and fig3_stance_by_phase.png")

    # Step 5: Compute exact summary statistics for report
    vc = sample_df["Predicted_Stance"].value_counts()
    overall = {}
    for c in CLASSES:
        cnt = int(vc.get(c, 0))
        pct, moe = estimate_stance_confidence_interval(cnt, sample_n, pop_n, 95)
        overall[c] = {"count": cnt, "pct": pct, "moe_95": moe}

    phase_stats = {}
    for ph, grp in sample_df.groupby("phase"):
        pvc = grp["Predicted_Stance"].value_counts()
        pn = len(grp)
        phase_stats[ph.replace("\n", " ")] = {
            "n": int(pn),
            "FAVOR": int(pvc.get("FAVOR", 0)),
            "AGAINST": int(pvc.get("AGAINST", 0)),
            "NEUTRAL": int(pvc.get("NEUTRAL", 0)),
            "FAVOR_pct": round(pvc.get("FAVOR", 0) * 100.0 / pn, 1),
            "AGAINST_pct": round(pvc.get("AGAINST", 0) * 100.0 / pn, 1),
            "NEUTRAL_pct": round(pvc.get("NEUTRAL", 0) * 100.0 / pn, 1),
        }

    # Grab 3 representative high-confidence short examples per stance
    examples = {}
    for c in CLASSES:
        sub = sample_df[(sample_df["Predicted_Stance"] == c) & (sample_df["text"].str.len().between(45, 240))]
        sub = sub.sort_values("Confidence", ascending=False).head(3)
        examples[c] = [
            {"date": r["date"], "confidence": float(r["Confidence"]), "text": r["text"].replace("\n", " ")}
            for _, r in sub.iterrows()
        ]

    daily_counts = df["date"].value_counts().sort_index().to_dict()
    summary = {
        "population_n": pop_n,
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "cochran": coch,
        "model": "Qwen3.5-9B",
        "elapsed_sec": round(elapsed, 2),
        "errors": int((sample_df["Predicted_Stance"] == "ERROR").sum()),
        "mean_confidence": round(float(sample_df["Confidence"].mean()), 3),
        "overall_stance": overall,
        "phase_stats": phase_stats,
        "top_peak_days": {k: int(v) for k, v in df["date"].value_counts().head(8).items()},
        "examples": examples,
        "daily_counts": {k: int(v) for k, v in daily_counts.items()},
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {SUMMARY_JSON}")
    print("\n=== OVERALL COCHRAN RESULTS ===")
    for c in CLASSES:
        o = overall[c]
        print(f"  {c:8s}: {o['count']:3d} / {sample_n} = {o['pct']:5.1f}% +- {o['moe_95']:4.1f}%")
    print("\n=== PHASE BREAKDOWN ===")
    for ph, st_dict in sorted(phase_stats.items()):
        print(f"  {ph:38s} | n={st_dict['n']:3d} | FAV={st_dict['FAVOR_pct']:5.1f}% | AGN={st_dict['AGAINST_pct']:5.1f}% | NEU={st_dict['NEUTRAL_pct']:5.1f}%")


if __name__ == "__main__":
    main()
