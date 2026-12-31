import numpy as np
import pandas as pd


def evaluate_tq_cost(bursts: np.ndarray, tq: float, delta: float = 0.5) -> float:
    """Calculate the weighted cost (AWT, ATT, and context-switch penalty) for a candidate TQ."""
    order = np.argsort(bursts)  # SJF ordering
    orig_bt = bursts[order]
    rem = orig_bt.copy()
    alive = np.ones(len(rem), dtype=bool)

    now = 0.0
    total_wt = 0.0
    total_tat = 0.0
    ncs = 0

    while np.any(alive):
        for i in range(len(rem)):
            if not alive[i]:
                continue
            run = min(tq, rem[i])
            now += run
            rem[i] -= run

            if rem[i] <= 1e-6:
                alive[i] = False
                total_tat += now
                total_wt += now - orig_bt[i]
                if np.any(alive):
                    ncs += 1
                    now += delta
            else:
                ncs += 1
                now += delta

    n = len(rem)
    awt = total_wt / n
    att = total_tat / n
    return 0.45 * awt + 0.45 * att + 1.5 * ncs


def generate_training_dataset(n_states: int = 1200, seed: int = 42, out_file: str = "training_data.csv") -> pd.DataFrame:
    """Generate labeled queue snapshots (8 features -> optimal TQ) and save to CSV."""
    rng = np.random.default_rng(seed)
    candidates = np.arange(4, 49, 2, dtype=float)
    rows = []

    for _ in range(n_states):
        q_len = int(rng.integers(3, 28))
        bursts = np.where(
            rng.random(q_len) < 0.65,
            np.clip(rng.normal(10.0, 4.0, q_len), 2.0, 25.0),
            np.clip(rng.normal(42.0, 14.0, q_len), 20.0, 95.0),
        )
        priorities = rng.integers(1, 6, q_len)
        vm_util = float(rng.uniform(0.4, 0.99))

        # Grid search for the candidate TQ with the lowest cost
        best_tq = float(candidates[0])
        best_cost = float("inf")
        for c_tq in candidates:
            cost = evaluate_tq_cost(bursts, c_tq)
            if cost < best_cost:
                best_cost = cost
                best_tq = float(c_tq)

        rows.append({
            "queue_len": float(q_len),
            "mean_bt": round(float(np.mean(bursts)), 4),
            "median_bt": round(float(np.median(bursts)), 4),
            "std_bt": round(float(np.std(bursts)), 4),
            "min_bt": round(float(np.min(bursts)), 4),
            "max_bt": round(float(np.max(bursts)), 4),
            "avg_priority": round(float(np.mean(priorities)), 4),
            "vm_util": round(vm_util, 4),
            "optimal_tq": best_tq,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_file, index=False)
    return df


if __name__ == "__main__":
    print("Generating 1,200 labeled queue states...")
    df = generate_training_dataset(n_states=1200, seed=42)
    print(f"Saved {len(df)} rows to training_data.csv")
    print(f"Optimal TQ range: min={df['optimal_tq'].min():.0f}, mean={df['optimal_tq'].mean():.2f}, max={df['optimal_tq'].max():.0f}")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
