import pickle
from typing import Dict, List, Optional
import numpy as np

from workload import Cloudlet, clone_workload


def extract_queue_features(ready_queue: List[Cloudlet], now: float, busy_time: float) -> np.ndarray:
    """Extract the exact 8 queue-state features used to train ml_arr_model.pkl."""
    n = len(ready_queue)
    rem = np.array([t.remaining_bt for t in ready_queue], dtype=float)
    pri = np.array([t.effective_priority for t in ready_queue], dtype=float)
    util = busy_time / now if now > 0 else 0.0
    return np.array([
        float(n),
        float(np.mean(rem)),
        float(np.median(rem)),
        float(np.std(rem)),
        float(np.min(rem)),
        float(np.max(rem)),
        float(np.mean(pri)),
        float(util),
    ], dtype=float)


def compute_metrics(name: str, completed: List[Cloudlet], total_time: float, busy_time: float, ncs: int) -> Dict:
    wt = np.array([t.completion_time - t.arrival_time - t.burst_time for t in completed])
    tat = np.array([t.completion_time - t.arrival_time for t in completed])
    rt = np.array([t.start_time - t.arrival_time for t in completed])
    low_pri_wt = [t.completion_time - t.arrival_time - t.burst_time for t in completed if t.priority == 1]

    return {
        "Algorithm": name,
        "AWT": round(float(np.mean(wt)), 2),
        "ATT": round(float(np.mean(tat)), 2),
        "ART": round(float(np.mean(rt)), 2),
        "NCS": int(ncs),
        "Throughput": round(len(completed) / total_time, 6),
        "CPU_Util_%": round((busy_time / total_time) * 100.0, 2),
        "Max_LowPri_WT": round(float(max(low_pri_wt)) if low_pri_wt else 0.0, 2),
    }


def run_scheduler(
    name: str,
    tasks: List[Cloudlet],
    delta: float = 0.5,
    ml_model=None,
) -> Dict:
    pending = sorted(clone_workload(tasks), key=lambda t: (t.arrival_time, t.task_id))
    ready: List[Cloudlet] = []
    completed: List[Cloudlet] = []
    now = 0.0
    busy = 0.0
    ncs = 0
    idx = 0
    n = len(pending)

    while idx < n or ready:
        while idx < n and pending[idx].arrival_time <= now:
            ready.append(pending[idx])
            idx += 1
        if not ready:
            now = pending[idx].arrival_time
            continue

        if name == "RR (Fixed TQ=10)":
            tq = 10.0
            task = ready.pop(0)

        elif name == "DAQRR (2024)":
            if len(ready) >= 2:
                tq = max(1.0, 0.5 * (ready[0].remaining_bt + ready[1].remaining_bt))
            else:
                tq = max(1.0, ready[0].remaining_bt)
            task = ready.pop(0)

        elif name == "Mean+Median RR (Abdelkader et al., 2025)":
            rem = [t.remaining_bt for t in ready]
            tq = max(1.0, float(np.mean(rem) + np.median(rem)))
            task = ready.pop(0)

        elif name == "RRAPS (Iqbal et al., 2023)":
            ready.sort(key=lambda t: (-t.effective_priority, t.arrival_time, t.task_id))
            tq = max(1.0, float(np.mean([t.remaining_bt for t in ready])))
            task = ready.pop(0)

        elif name == "RRRA (Sani & Tajudeen, 2025)":
            task = ready.pop(0)
            tq = 10.0 + 2.0 * task.effective_priority

        elif name == "Pachipala et al. (2024)":
            aging_factor = 0.002
            # Dynamic priority: BasePriority + AgingFactor * wait time (tie-break by shortest remaining BT)
            ready.sort(key=lambda t: (-(t.effective_priority + aging_factor * (now - t.arrival_time)), t.remaining_bt))
            task = ready.pop(0)
            # Adaptive scheduling interval: shorter under high load, longer under low load
            tq = 12.0 if len(ready) > 15 else 25.0



        elif name == "SJF-ML-ARR + Dynamic Aging":
            assert ml_model is not None, "ml_model is required for SJF-ML-ARR + Dynamic Aging"
            mean_bt = float(np.mean([t.remaining_bt for t in ready]))
            aging_threshold = max(4000.0, 1.8 * mean_bt * len(ready))
            promoted = [t for t in ready if (now - t.arrival_time) > aging_threshold and t.priority == 1]

            if promoted:
                promoted.sort(key=lambda t: (t.arrival_time, t.task_id))
                task = promoted[0]
                ready.remove(task)
            else:
                ready.sort(key=lambda t: (t.remaining_bt, t.arrival_time, t.task_id))
                task = ready.pop(0)

            feat = extract_queue_features([task] + ready, now, busy).reshape(1, -1)
            tq = float(np.clip(ml_model.predict(feat)[0], 6.0, 60.0))
            if task.remaining_bt <= 1.8 * tq:
                tq = task.remaining_bt




        else:
            raise ValueError(f"Unknown scheduler: {name}")

        if task.start_time is None:
            task.start_time = now

        run_time = min(tq, task.remaining_bt)
        now += run_time
        busy += run_time
        task.remaining_bt = round(task.remaining_bt - run_time, 6)

        while idx < n and pending[idx].arrival_time <= now:
            ready.append(pending[idx])
            idx += 1

        if task.remaining_bt > 1e-6:
            if name == "RRAPS (Iqbal et al., 2023)":
                task.effective_priority = max(1, task.effective_priority - 1)
            ready.append(task)
            ncs += 1
            now += delta
        else:
            task.completion_time = now
            completed.append(task)
            if ready or idx < n:
                ncs += 1
                now += delta

    return compute_metrics(name, completed, now, busy, ncs)


ALL_ALGORITHMS = [
    "RR (Fixed TQ=10)",
    "DAQRR (2024)",
    "Mean+Median RR (Abdelkader et al., 2025)",
    "RRAPS (Iqbal et al., 2023)",
    "RRRA (Sani & Tajudeen, 2025)",
    "Pachipala et al. (2024)",
    "SJF-ML-ARR + Dynamic Aging",
]



if __name__ == "__main__":
    from workload import generate_workload
    with open("ml_arr_model.pkl", "rb") as f:
        model = pickle.load(f)

    tasks = generate_workload(100, seed=42, profile="mixed")
    print("Quick sanity test on N = 100 tasks:")
    for alg in ALL_ALGORITHMS:
        res = run_scheduler(alg, tasks, delta=0.5, ml_model=model)
        print(f"  {alg:<42} | AWT={res['AWT']:7.2f} | NCS={res['NCS']:4d} | MaxLowPri={res['Max_LowPri_WT']:7.2f}")
