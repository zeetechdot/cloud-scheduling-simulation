import pickle
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from schedulers import ALL_ALGORITHMS, run_scheduler
from workload import generate_workload

warnings.filterwarnings("ignore", category=UserWarning)


def save_dashboard(df_1000: pd.DataFrame, out_path: str = "final_7_algorithms_dashboard.png"):
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0))
    fig.suptitle(
        "Final 7-Algorithm Benchmark Including HYRR Mechanism (2026) at N = 1,000 Dynamic Mixed Tasks",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    short_names = [
        "RR\n(TQ=10)",
        "DAQRR\n(2024)",
        "Abdelkader\net al. (2025)",
        "RRAPS\n(2023)",
        "RRRA\n(2025)",
        "Pachipala et al. (2024)",
        "SJF-ML-ARR\n+ Aging",
    ]
    colors = ["#64748B", "#E11D48", "#9333EA", "#D97706", "#2563EB", "#EA580C", "#0F766E"]

    metrics = [
        ("AWT", "Average Waiting Time (lower is better)"),
        ("ATT", "Average Turnaround Time (lower is better)"),
        ("ART", "Average Response Time (lower is better)"),
        ("NCS", "Number of Context Switches (lower is better)"),
        ("CPU_Util_%", "CPU / VM Utilization [%] (higher is better)"),
        ("Max_LowPri_WT", "Max Low-Priority Wait (lower is better)"),
    ]

    for ax, (col, title) in zip(axes.flat, metrics):
        vals = df_1000[col].values
        bars = ax.bar(short_names, vals, color=colors, width=0.64, edgecolor="white", linewidth=0.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.5)
        if col == "CPU_Util_%":
            ax.set_ylim(max(0, vals.min() - 2.0), min(100.0, vals.max() + 1.2))
        for bar, v in zip(bars, vals):
            label = f"{v:,.0f}" if col == "NCS" else (f"{v:.2f}%" if col == "CPU_Util_%" else f"{v:,.1f}")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chart to {out_path}")


def main():
    with open("ml_arr_model.pkl", "rb") as f:
        ml_model = pickle.load(f)

    scales = [50, 100, 250, 500, 1000]
    all_rows = []

    print("Running full 7-algorithm benchmark across scales:", scales)
    for n_tasks in scales:
        tasks = generate_workload(n_tasks, seed=42, profile="mixed")
        for alg in ALL_ALGORITHMS:
            res = run_scheduler(alg, tasks, delta=0.5, ml_model=ml_model)
            res["N_Tasks"] = n_tasks
            all_rows.append(res)
        print(f"  Completed N = {n_tasks}")

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv("simpy_benchmark_all_scales.csv", index=False)

    df_1000 = df_all[df_all["N_Tasks"] == 1000].drop(columns=["N_Tasks"]).reset_index(drop=True)
    df_1000.to_csv("final_7_algorithms_n1000.csv", index=False)

    print("\n=== FINAL RESULTS (N = 1,000 Dynamic Mixed Tasks) ===")
    print(df_1000.to_string(index=False))

    save_dashboard(df_1000)
    print("\nSaved simpy_benchmark_all_scales.csv and final_7_algorithms_n1000.csv")


if __name__ == "__main__":
    main()
