"""In-process metrics for the API: a counter, a gauge and a latency distribution."""
from collections import deque

import numpy as np


class Monitor:
    def __init__(self):
        self.total = 0                         # counter: predictions served
        self.errors = 0                        # counter: requests that failed
        self.recent_flags = deque(maxlen=100)  # last 100 cancel-risk decisions (1 = flagged)
        self.latencies_ms = []                 # latency distribution

    def record(self, latency_ms, flagged=None):
        self.total += 1
        self.latencies_ms.append(latency_ms)
        if flagged is not None:
            self.recent_flags.append(int(flagged))

    def record_error(self):
        self.errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return sum(self.recent_flags) / len(self.recent_flags) if self.recent_flags else 0.0

    def latency_percentiles(self):
        if not self.latencies_ms:
            return {"p50": None, "p95": None, "p99": None}
        values = np.array(self.latencies_ms)
        return {name: round(float(np.percentile(values, q)), 3) for name, q in (("p50", 50), ("p95", 95), ("p99", 99))}

    def snapshot(self):
        return {"total_predictions": self.total, "errors": self.errors,
                "flagged_share_last_100": round(self.flagged_share(), 3),
                "latency_ms": self.latency_percentiles()}


MONITOR = Monitor()
