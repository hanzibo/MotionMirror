"""Read-only rolling statistics for valid packets read by the application."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass


# Bin upper bounds as percentages of the configured period. The final bin
# catches all longer gaps so outliers do not rescale the useful plot range.
GAP_BIN_LIMITS = (50, 75, 90, 100, 110, 125, 150, 200, 300)


@dataclass(frozen=True)
class ReceiveOutage:
    last_packet_s: float
    started_s: float
    recovered_s: float | None
    missed: int


@dataclass(frozen=True)
class OutageStats:
    period_ms: int
    age_ms: float | None
    count: int
    missed: int
    longest_ms: float
    recent: tuple[ReceiveOutage, ...]
    gap_bins: tuple[int, ...] = ()


@dataclass(frozen=True)
class ReceiveStats:
    rate_hz: float | None
    age_ms: float
    packets_in_window: int


class ReceiveRateTracker:
    """Count every parsed packet, including multiple packets in one GUI poll.

    A fixed window avoids treating a delayed batch as a high instantaneous rate.
    Startup has no numerical rate until a complete observation window is ready.
    Timestamps measure application reads, not radio or kernel arrival times.
    """

    def __init__(self, window_s: float = 2.0):
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self.window_s = window_s
        self._samples = {}
        self._first_seen = {}
        self._last_seen = {}
        self._periods_ms = {}
        self._cadence_last = {}
        self._outages = {}
        self._outage_counts = {}
        self._missed_counts = {}
        self._longest_gaps = {}
        self._gap_bins = {}

    def _prune(self, samples, now):
        while samples and samples[0] <= now - self.window_s:
            samples.popleft()

    def record(self, device_id: str, now: float, *, arrival_s: float | None = None):
        samples = self._samples.setdefault(device_id, deque())
        self._first_seen.setdefault(device_id, now)
        period = self._periods_ms.get(device_id)
        if period:
            arrival = now if arrival_s is None else arrival_s
            previous = self._cadence_last.get(device_id)
            if previous is not None:
                arrival = max(previous, arrival)
                gap = arrival - previous
                bins = self._gap_bins[device_id]
                gap_percent = round(gap * 1e9) / (period * 10_000)
                bins[bisect_left(GAP_BIN_LIMITS, gap_percent)] += 1
                missed = self._missed(gap, period)
                if missed:
                    history = self._outages.setdefault(device_id, deque(maxlen=20))
                    history.appendleft(ReceiveOutage(previous, previous + period / 1000, arrival, missed))
                    self._outage_counts[device_id] = self._outage_counts.get(device_id, 0) + 1
                    self._missed_counts[device_id] = self._missed_counts.get(device_id, 0) + missed
                    self._longest_gaps[device_id] = max(gap, self._longest_gaps.get(device_id, 0.0))
            self._cadence_last[device_id] = arrival
        self._last_seen[device_id] = now
        self._prune(samples, now)
        samples.append(now)

    @staticmethod
    def _missed(gap_s: float, period_ms: int) -> int:
        # A packet arriving exactly on its deadline is on time.
        return max(0, (round(gap_s * 1e9) - 1) // (period_ms * 1_000_000))

    def set_outage_period(self, device_id: str, period_ms: int) -> None:
        if period_ms == self._periods_ms.get(device_id, 0):
            return
        if period_ms > 0:
            self._periods_ms[device_id] = period_ms
        else:
            self._periods_ms.pop(device_id, None)
        self.reset_outages(device_id)

    def outages(self, device_id: str, now: float) -> OutageStats | None:
        period = self._periods_ms.get(device_id)
        if period is None:
            return None
        last = self._cadence_last.get(device_id)
        if last is None:
            return OutageStats(period, None, 0, 0, 0.0, ())
        age = max(0.0, now - last)
        missed = self._missed(age, period)
        history = tuple(self._outages.get(device_id, ()))
        if missed:
            history = (ReceiveOutage(last, last + period / 1000, None, missed), *history[:19])
        return OutageStats(period, age * 1000, self._outage_counts.get(device_id, 0) + int(bool(missed)),
                           self._missed_counts.get(device_id, 0) + missed,
                           max(age if missed else 0.0, self._longest_gaps.get(device_id, 0.0)) * 1000,
                           history, tuple(self._gap_bins.get(device_id, ())))

    def reset_outages(self, device_id: str) -> None:
        for values in (self._cadence_last, self._outages, self._outage_counts,
                       self._missed_counts, self._longest_gaps):
            values.pop(device_id, None)
        if device_id in self._periods_ms:
            self._gap_bins[device_id] = [0] * (len(GAP_BIN_LIMITS) + 1)
        else:
            self._gap_bins.pop(device_id, None)

    def snapshot(self, now: float) -> dict[str, ReceiveStats]:
        result = {}
        for device_id, samples in self._samples.items():
            self._prune(samples, now)
            rate = (len(samples) / self.window_s
                    if now - self._first_seen[device_id] >= self.window_s else None)
            result[device_id] = ReceiveStats(
                rate, max(0.0, now - self._last_seen[device_id]) * 1000, len(samples))
        return result
