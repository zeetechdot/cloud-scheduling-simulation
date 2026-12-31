from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Cloudlet:
    task_id: int
    arrival_time: float
    burst_time: float
    priority: int  # 1 (lowest) to 5 (highest)
    remaining_bt: float = field(init=False)
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    effective_priority: int = field(init=False)

    def __post_init__(self):
        self.remaining_bt = float(self.burst_time)
        self.effective_priority = int(self.priority)


def clone_workload(tasks: List[Cloudlet]) -> List[Cloudlet]:
    """Return a fresh copy so every scheduler runs on the exact same tasks."""
    return [Cloudlet(t.task_id, t.arrival_time, t.burst_time, t.priority) for t in tasks]


def generate_workload(n_tasks: int, seed: int = 42, profile: str = "mixed") -> List[Cloudlet]:
    """Generate dynamic cloudlet arrivals (Poisson process) with mixed burst times & priorities."""
    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(scale=7.5, size=n_tasks)
    arrival_times = np.cumsum(inter_arrivals)
    arrival_times -= arrival_times[0]  # first task arrives at t=0

    tasks: List[Cloudlet] = []
    for i in range(n_tasks):
        if profile == "mixed":
            # 65% short interactive tasks, 35% long batch tasks
            if rng.random() < 0.65:
                bt = float(np.clip(rng.normal(loc=10.0, scale=4.0), 2.0, 25.0))
            else:
                bt = float(np.clip(rng.normal(loc=42.0, scale=14.0), 20.0, 95.0))
        else:
            bt = float(np.clip(rng.exponential(scale=18.0), 2.0, 90.0))

        priority = int(rng.integers(1, 6))  # 1 to 5
        tasks.append(Cloudlet(i + 1, float(arrival_times[i]), round(bt, 2), priority))
    return tasks


if __name__ == "__main__":
    sample = generate_workload(1000, seed=42, profile="mixed")
    bursts = [t.burst_time for t in sample]
    print(f"Generated {len(sample)} tasks successfully!")
    print(f"Arrival span : {sample[0].arrival_time:.2f} -> {sample[-1].arrival_time:.2f}")
    print(f"Burst stats  : min={min(bursts):.2f}, mean={np.mean(bursts):.2f}, max={max(bursts):.2f}")
    print("\nFirst 5 tasks:")
    for t in sample[:5]:
        print(f"  ID={t.task_id:3d} | AT={t.arrival_time:6.2f} | BT={t.burst_time:5.2f} | Priority={t.priority}")
