"""When to retune which channel: two channels take the sweep's steps in turn.

Step k plays on channel k % 2.  Its tune goes out lead_s after step k-1 starts,
so the channel has the rest of a dwell to settle (median 13 ms, max 19 ms
measured on B4).  Steps 0 and 1 tune a second before the sounding.  After the
last step both channels go back to their parking frequencies, which differ so
that each channel keeps its own SSRC.
"""
from __future__ import annotations

from dataclasses import dataclass

from hamsci_dsp.digisonde import Program

PARK_OFFSETS_HZ = (50_000, 75_000)


@dataclass(frozen=True)
class Tune:
    at_ns: int
    channel: int
    freq_hz: float
    step: int                   # -1: parking


def park_hz(p: Program, channel: int) -> float:
    return p.freq_start_hz - PARK_OFFSETS_HZ[channel]


def tune_plan(p: Program, t0_ns: int, lead_s: float = 0.1) -> list[Tune]:
    if not 0 <= lead_s < p.dwell_s:
        raise ValueError(f"lead {lead_s} s must be shorter than a dwell ({p.dwell_s} s)")
    lead = round(lead_s * 1e9)
    plan = []
    for k in range(p.frequency_count):
        at = t0_ns - 10**9 if k < 2 else p.step_start_ns(t0_ns, k - 1) + lead
        plan.append(Tune(at, k % 2, p.frequency_hz(k), k))
    end = p.step_start_ns(t0_ns, p.frequency_count)
    plan += [Tune(end, ch, park_hz(p, ch), -1) for ch in (0, 1)]
    return sorted(plan, key=lambda t: (t.at_ns, t.channel))
