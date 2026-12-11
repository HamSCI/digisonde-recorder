"""Cut a captured sounding into its frequency steps and decode it.

Each step k of sounding t0 starts at UTC program.step_start_ns(t0, k) and plays
on channel k % 2.  The cut places that instant on radiod's input-sample index,
which both channels share, and from there on the channel's RTP timeline
through its CounterMap (INPUT_SAMPLES/RTP_TIMESNAP, both on radiod's block
grid); then it takes one dwell of samples.  One tie names UTC for the index:
the least-late GPS_TIME - INPUT_SAMPLES/f_in over both channels' polls.  Per-
channel GPS/RTP pairs would not do: N8UR 12-11 stamped channel 1 a constant
0.48 ms later than channel 0 (B4 0.22 ms), splitting every trace in two.  A step is refused, never decoded from the wrong samples, when its
retune went out less than settle_s before it began, when no status poll
confirms the channel reached the step's frequency before its next retune, when
the channel's next retune went out before the step's window ended, when a lost
packet, an RTP jump or a new stream epoch falls inside it, or when no poll can
place it.

Plan A labels with radiod's own pair; the T6 tie arrives with the client.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Iterator, Optional

import h5py
import numpy as np
from hamsci_dsp.counter_map import CounterMap, CounterPoll
from hamsci_dsp.digisonde import Ionogram, Program, assemble
from hamsci_dsp.digisonde.decoder import SAMPLE_RATE
from ka9q.rtp_recorder import GPS_LEAP_SECONDS, GPS_UTC_OFFSET

GPS_TO_UTC_NS = 1_000_000_000 * (GPS_UTC_OFFSET - GPS_LEAP_SECONDS)
MIN_ZERO_RUN = 64        # F32 IQ from a receiver never holds a run of exact zeros this long


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= 1 << 31 else x


def _zero_run(x: np.ndarray, min_run: int = MIN_ZERO_RUN) -> bool:
    z = (x.real == 0) & (x.imag == 0)
    if not z.any():
        return False
    edges = np.diff(np.concatenate(([0], z.view(np.int8), [0])))
    return bool(np.any(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1) >= min_run))


class _ChannelTimeline:
    def __init__(self, h: h5py.File, c: int):
        pk = h[f"ch{c}/packets"][:]
        self.samples = h[f"ch{c}/samples"]
        rtp = pk["rtp"].astype(np.int64)
        self.n = pk["n"].astype(np.int64)
        self.gaps = pk["gaps"].astype(np.int64)
        self.off = np.concatenate(([0], np.cumsum(self.n)[:-1]))
        self.u = np.empty(len(pk), np.int64)
        self.brk = np.zeros(len(pk), bool)
        if len(pk):
            self.u[0] = rtp[0]
        for i in range(1, len(pk)):
            self.u[i] = self.u[i - 1] + _s32(int(rtp[i] - rtp[i - 1]))
            self.brk[i] = (self.u[i] != self.u[i - 1] + self.n[i - 1]) or bool(pk["epoch"][i])
        self.rtp0 = int(rtp[0]) if len(pk) else 0
        polls = h["polls"][:]
        self.polls = polls[polls["channel"] == c]
        self.counter = CounterMap.from_polls([
            CounterPoll(int(q["rtp_timesnap"]), int(q["input_samples"]),
                        int(q["filter_blocksize"]), int(q["input_samprate"]),
                        int(q["output_samprate"]), int(q["gps_time_ns"]))
            for q in self.polls])

    def tie_candidates(self) -> list[int]:
        """UTC ns at input index 0 implied by each poll that agrees with the
        channel's CounterMap; the least-late of these, over both channels, ties
        the index to UTC (radiod stamps GPS_TIME late, never early)."""
        m = self.counter
        if m is None:
            return []
        out = []
        for q in self.polls:
            d = _s32(int(q["rtp_timesnap"]) - m.rtp_ref)
            if int(q["input_samples"]) - (d // m.olen) * m.ilen != m.input_ref:
                continue
            out.append(int(q["gps_time_ns"]) + GPS_TO_UTC_NS
                       - int(q["input_samples"]) * 10**9 // m.input_samprate)
        return out

    def unwrap(self, rtp: int) -> int:
        return int(self.u[0]) + _s32(rtp - self.rtp0)

    def cut(self, start_ns: int, count: int, rate: int,
            tie_ns: Optional[int]) -> tuple[Optional[np.ndarray], str]:
        m = self.counter
        if m is None or tie_ns is None or len(self.u) == 0:
            return None, "no map"
        index = (start_ns - tie_ns) * m.input_samprate / 1e9
        target = self.unwrap(m.rtp_ref) + round((index - m.input_ref) * m.olen / m.ilen)
        last = target + count - 1
        i = int(np.searchsorted(self.u, target, side="right")) - 1
        j = int(np.searchsorted(self.u, last, side="right")) - 1
        if i < 0 or j < 0 or target >= self.u[i] + self.n[i] or last >= self.u[j] + self.n[j]:
            return None, "no samples"
        if self.brk[i + 1:j + 1].any() or self.gaps[i:j + 1].any():
            return None, "gap"
        a = int(self.off[i] + (target - self.u[i]))
        iq = self.samples[a:a + count]
        if len(iq) < count or _zero_run(iq):
            return None, "gap"
        return iq, ""


def _load(h: h5py.File) -> Program:
    return Program(**json.loads(h.attrs["program"]))


def cut_steps(path: Path, sounding: int = 0, settle_s: float = 0.03,
              onset_s: Optional[float] = None
              ) -> Iterator[tuple[int, Optional[np.ndarray], str]]:
    """(k, iq at 100 kS/s for one dwell, "") per step, or (k, None, reason).
    onset_s overrides the program's onset (to test other onsets on one capture)."""
    with h5py.File(path, "r") as h:
        p = _load(h)
        if onset_s is not None:
            p = replace(p, onset_s=onset_s)
        rate = int(h.attrs["rate"])
        if rate != SAMPLE_RATE:
            raise ValueError(f"capture rate {rate}; the decoder needs {SAMPLE_RATE}")
        t0 = int(h.attrs["t0_ns"][sounding])
        lines = [_ChannelTimeline(h, 0), _ChannelTimeline(h, 1)]
        ties = [t for line in lines for t in line.tie_candidates()]
        tie_ns = min(ties) if ties else None
        alltunes = h["tunes"][:]
        tunes = alltunes[alltunes["sounding"] == sounding]
        polls = h["polls"][:]
        count = p.n_ipp * round(p.ipp_us * 1e-6 * rate)
        settle = round(settle_s * 1e9)
        for k in range(p.frequency_count):
            start = p.step_start_ns(t0, k)
            row = tunes[tunes["step"] == k]
            if len(row) == 0:
                yield k, None, "not tuned"
                continue
            sent = int(row["sent_host_ns"][0])
            if sent > start - settle:
                yield k, None, "late retune"
                continue
            c = k % 2
            later = alltunes[(alltunes["channel"] == c) & (alltunes["sent_host_ns"] > sent)]
            next_sent = int(later["sent_host_ns"].min()) if len(later) else None
            # radiod applies commands in order: a status showing f_k before the
            # channel's next command proves the tune landed.  It may answer after
            # the step began (B4: median 257 ms); the retune itself takes <= 19 ms.
            ok = polls[(polls["channel"] == c) & (polls["step"] == k)
                       & (polls["sounding"] == sounding)]
            if next_sent is not None:
                ok = ok[ok["host_ns"] < next_sent]
            if not np.any(np.abs(ok["frequency"] - p.frequency_hz(k)) < 1.0):
                yield k, None, "unconfirmed retune"
                continue
            end = start + round(count * 1e9 / rate)
            if next_sent is not None and next_sent < end:
                yield k, None, "retuned during step"
                continue
            iq, reason = lines[k % 2].cut(start, count, rate, tie_ns)
            yield k, iq, reason


def decode(path: Path, sounding: int = 0, onset_s: Optional[float] = None) -> Ionogram:
    with h5py.File(path, "r") as h:
        p = _load(h)
        t0 = int(h.attrs["t0_ns"][sounding])
    if onset_s is not None:
        p = replace(p, onset_s=onset_s)
    return assemble(p, t0, cut_steps(path, sounding, onset_s=onset_s))


def summary(ion: Ionogram, top: int = 8) -> str:
    nf = len(ion.freqs_hz)
    lines = [f"{ion.program.name}: {nf} steps, {nf - len(ion.missing)} decoded, "
             f"{len(ion.missing)} missing"]
    for k in sorted(ion.missing)[:20]:
        lines.append(f"  step {k}: {ion.missing[k]}")
    if len(ion.missing) > 20:
        lines.append(f"  ... and {len(ion.missing) - 20} more")
    for pol, name in ((0, "O"), (1, "X")):
        s = np.nan_to_num(ion.snr[pol], nan=0.0)
        best = np.argsort(s.ravel())[::-1][:top]
        for b in best:
            k, g = divmod(int(b), s.shape[1])
            if s[k, g] > 0:
                lines.append(f"  {name} {ion.freqs_hz[k] / 1e6:7.3f} MHz  {ion.gates_s[g] * 1e3:6.2f} ms"
                             f"  {10 * np.log10(s[k, g]):5.1f} dB")
    return "\n".join(lines)
