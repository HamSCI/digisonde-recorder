"""Record a Digisonde sounding through two retuned radiod channels.

One HDF5 file holds everything the offline decoder needs and nothing it has
to trust blindly: each channel's samples exactly as ka9q-python delivered them
(lost packets arrive zero-filled), one row per delivered batch with its RTP
start, every status poll, every retune with the host time it went out, and the
T6 anchor file as it stood at each poll.

Channels open once, at two different parking frequencies (ka9q-python derives a
channel's SSRC from its parameters), and from then on only set_frequency and
lifetime refreshes touch them; nothing ever computes an SSRC.
"""
from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional

import h5py
import numpy as np
from hamsci_dsp.counter_map import CounterPoll
from hamsci_dsp.digisonde import Program

from digisonde_recorder import __version__
from digisonde_recorder.schedule import park_hz, tune_plan

log = logging.getLogger(__name__)

CLIENT_ID = "digisonde-recorder"
F32 = 4
EDGE_HZ = 15_000                  # 30 kHz passband: chirpsounder2's Digisonde FIR
LIFETIME_FRAMES = 3000            # ~60 s at radiod's 50 Hz frames; refreshed each poll
ANCHOR_PATH = Path("/run/hf-timestd/t6-anchor.json")
POLL_FIELDS = ("rtp_timesnap", "input_samples", "filter_blocksize", "input_samprate",
               "output_samprate", "gps_time_ns")


def estimate_bytes(p: Program, soundings: int, margin_s: float, rate: int = 100_000,
                   open_s: float = 5.0) -> int:
    """Bytes the capture writes: both channels from opening (open_s + margin_s
    before the first sounding) to margin_s after the last sweep, the waits
    between soundings included."""
    sweep = p.frequency_count * p.dwell_s
    span = open_s + 2 * margin_s + (soundings - 1) * p.interval_s + sweep
    return round(2 * 8 * rate * span) + 10**6


def next_start(p: Program, now_ns: int, margin_s: float, open_s: float = 5.0) -> int:
    """The first sounding start t0 with t0 - margin_s at least open_s from now."""
    return p.next_sounding_ns(now_ns + round((open_s + margin_s) * 1e9))


def poll_from_reply(reply, output_samprate: int) -> Optional[CounterPoll]:
    """One status reply as a CounterPoll, or None when a field is missing.
    Copied from chirp_recorder/core/source.py (_poll_from_reply)."""
    fe = getattr(reply, "frontend", None)
    gps = getattr(reply, "gps_time", None)
    rtp = getattr(reply, "rtp_timesnap", None)
    n_in = getattr(fe, "input_samples", None)
    f_in = getattr(fe, "input_samprate", None)
    ilen = getattr(reply, "filter_blocksize", None)
    if not gps or rtp is None or n_in is None or not f_in or not ilen:
        return None
    if getattr(reply, "output_samprate", None) != output_samprate:
        return None
    return CounterPoll(rtp_timesnap=int(rtp), input_samples=int(n_in),
                       filter_blocksize=int(ilen), input_samprate=int(f_in),
                       output_samprate=int(output_samprate), gps_time_ns=int(gps))


class _Table:
    """A growable HDF5 compound table."""

    def __init__(self, h: h5py.File, name: str, dtype: np.dtype):
        self.ds = h.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=True)

    def append(self, rows: list[tuple]) -> None:
        if rows:
            n = self.ds.shape[0]
            self.ds.resize((n + len(rows),))
            self.ds[n:] = np.array(rows, dtype=self.ds.dtype)


class _Channel:
    def __init__(self, h: h5py.File, index: int):
        self.index = index
        self.lock = threading.Lock()
        self.pending: list[tuple[int, int, int, int, np.ndarray]] = []
        self.received = 0
        self.samples = h.create_dataset(f"ch{index}/samples", shape=(0,), maxshape=(None,),
                                        dtype=np.complex64, chunks=(1 << 16,))
        self.packets = _Table(h, f"ch{index}/packets", np.dtype(
            [("rtp", "u4"), ("n", "u4"), ("host_ns", "i8"), ("gaps", "u2"),
             ("epoch", "u1")]))
        self.ssrc: Optional[int] = None

    def on_samples(self, samples, quality) -> None:
        rtp = getattr(quality, "delivered_rtp_start", None)
        arr = np.asarray(samples, dtype=np.complex64).copy()
        gaps = len(getattr(quality, "batch_gaps", None) or [])
        epoch = 1 if getattr(quality, "epoch_start", False) is True else 0
        with self.lock:
            self.received += len(arr)
            self.pending.append((-1 if rtp is None else int(rtp) & 0xFFFFFFFF,
                                 time.time_ns(), gaps, epoch, arr))

    def flush(self) -> None:
        with self.lock:
            batch, self.pending = self.pending, []
        if not batch:
            return
        rows, n = [], self.samples.shape[0]
        total = sum(len(b[4]) for b in batch)
        self.samples.resize((n + total,))
        for rtp, host, gaps, epoch, arr in batch:
            self.samples[n:n + len(arr)] = arr
            n += len(arr)
            # rtp -1 (a batch the stream could not place) is kept as 0xFFFFFFFF
            rows.append((rtp & 0xFFFFFFFF, len(arr), host, gaps, epoch))
        self.packets.append(rows)


PERIODIC = -2               # polls.step for a periodic poll; >= 0 confirms that step's retune


def run(status: str, p: Program, out_path: Path, *, soundings: int = 1, margin_s: float = 2.0,
        rate: int = 100_000, control=None, stream_factory: Optional[Callable] = None,
        clock_ns: Callable[[], int] = time.time_ns,
        free_bytes: Optional[Callable[[Path], int]] = None, open_s: float = 5.0,
        anchor_path: Path = ANCHOR_PATH, poll_period_s: float = 1.0,
        flush_period_s: float = 1.0, stall_s: float = 3.0,
        fixed_hz: Optional[tuple[float, float]] = None) -> Path:
    """Capture `soundings` consecutive soundings of p into out_path; return it.

    fixed_hz: keep the two channels on these frequencies throughout (no
    retuning), to find a program's onset from when its pulses pass by."""
    p.validate()
    if not 1 <= soundings <= 3:
        raise ValueError("capture 1 to 3 soundings")
    if fixed_hz is not None and (len(fixed_hz) != 2 or fixed_hz[0] == fixed_hz[1]):
        raise ValueError("fixed_hz takes two different frequencies")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    need = estimate_bytes(p, soundings, margin_s, rate, open_s)
    free = (free_bytes or (lambda d: shutil.disk_usage(d).free))(out_path.parent)
    if free < 2 * need:
        raise RuntimeError(f"{free} bytes free under {out_path.parent}; the capture needs "
                           f"{need}, and refuses to start below twice that")
    t0s = [next_start(p, clock_ns(), margin_s, open_s)]
    t0s += [t0s[0] + round(i * p.interval_s * 1e9) for i in range(1, soundings)]
    end_ns = p.step_start_ns(t0s[-1], p.frequency_count) + round(margin_s * 1e9)
    open_ns = t0s[0] - round((margin_s + open_s) * 1e9)
    while (wait := open_ns - clock_ns()) > 0:
        time.sleep(min(wait / 1e9, 1.0))

    if control is None:
        from ka9q.control import RadiodControl
        control = RadiodControl(status, client_id=CLIENT_ID)
        logging.getLogger("ka9q.control").setLevel(logging.WARNING)
    if stream_factory is None:
        from ka9q.stream import RadiodStream
        stream_factory = lambda info, cb: RadiodStream(channel=info, on_samples=cb)  # noqa: E731
    homes = fixed_hz or (park_hz(p, 0), park_hz(p, 1))

    with h5py.File(out_path, "w") as h:
        h.attrs.update(program=json.dumps(asdict(p)), t0_ns=np.array(t0s, dtype=np.int64),
                       rate=rate, margin_s=margin_s, edge_hz=EDGE_HZ, tool=f"digisonde-recorder "
                       f"{__version__}", status=status)
        if fixed_hz is not None:
            h.attrs["fixed_hz"] = np.array(fixed_hz, dtype=np.float64)
        chans = [_Channel(h, 0), _Channel(h, 1)]
        polls = _Table(h, "polls", np.dtype([("channel", "u1"), ("host_ns", "i8")] +
                                            [(f, "i8") for f in POLL_FIELDS] +
                                            [("frequency", "f8"), ("step", "i4"),
                                             ("sounding", "u1")]))
        tune_rows = _Table(h, "tunes", np.dtype([("channel", "u1"), ("freq_hz", "f8"),
                                                 ("step", "i4"), ("sounding", "u1"),
                                                 ("due_ns", "i8"), ("sent_host_ns", "i8")]))
        anchors = _Table(h, "anchors", np.dtype([("host_ns", "i8"),
                                                 ("text", h5py.string_dtype())]))
        streams: list = []
        stop = threading.Event()
        confirms: "queue.Queue[tuple[int, int, int]]" = queue.Queue()
        poll_rows: list[tuple] = []
        anchor_rows: list[tuple] = []
        rows_lock = threading.Lock()
        th: Optional[threading.Thread] = None

        def poll_one(ch: _Channel, step: int, sounding: int) -> None:
            try:
                reply = control.poll_status(ch.ssrc, 2.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("status poll of channel %d failed: %s", ch.index, exc)
                return
            cp = poll_from_reply(reply, rate)
            if cp is None:
                return
            freq = getattr(reply, "frequency", None)
            with rows_lock:
                poll_rows.append((ch.index, clock_ns()) +
                                 tuple(getattr(cp, f) for f in POLL_FIELDS) +
                                 (float("nan") if freq is None else float(freq), step,
                                  sounding))

        def poller() -> None:
            # the only thread that polls: a retune's confirmation goes first
            next_periodic = clock_ns()
            while not stop.is_set():
                timeout = max(0.0, (next_periodic - clock_ns()) / 1e9)
                try:
                    c, step, sounding = confirms.get(timeout=min(timeout, 0.05))
                    poll_one(chans[c], step, sounding)
                    continue
                except queue.Empty:
                    pass
                if clock_ns() < next_periodic:
                    continue
                next_periodic = clock_ns() + round(poll_period_s * 1e9)
                for ch in chans:
                    poll_one(ch, PERIODIC, 255)
                    try:
                        control.set_channel_lifetime(ch.ssrc, LIFETIME_FRAMES, encoding=F32)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("lifetime refresh of channel %d failed: %s", ch.index, exc)
                try:
                    text = anchor_path.read_text()
                except OSError:
                    text = ""
                with rows_lock:
                    anchor_rows.append((clock_ns(), text))

        def flush() -> None:
            for ch in chans:
                ch.flush()
            with rows_lock:
                pr, ar = poll_rows[:], anchor_rows[:]
                poll_rows.clear()
                anchor_rows.clear()
            polls.append(pr)
            anchors.append(ar)

        last_flush = clock_ns()

        def wait_until(t_ns: int) -> None:
            nonlocal last_flush
            while (wait := t_ns - clock_ns()) > 0:
                if clock_ns() - last_flush > flush_period_s * 1e9 and wait > 50e6:
                    flush()
                    last_flush = clock_ns()
                    continue
                time.sleep(min(wait / 1e9, 0.05))

        try:
            for ch in chans:
                info = control.ensure_channel(frequency_hz=homes[ch.index], preset="iq",
                                              sample_rate=rate, encoding=F32, agc_enable=0,
                                              gain=0.0, low_edge=-EDGE_HZ, high_edge=EDGE_HZ,
                                              lifetime=LIFETIME_FRAMES)
                ch.ssrc = info.ssrc
                s = stream_factory(info, ch.on_samples)
                s.start()
                streams.append(s)
            if chans[0].ssrc == chans[1].ssrc:
                raise RuntimeError("both channels came back with one SSRC")
            th = threading.Thread(target=poller, name="digisonde-poll", daemon=True)
            th.start()
            wait_until(clock_ns() + round(stall_s * 1e9))
            dead = [ch.index for ch in chans if ch.received == 0]
            if dead:
                raise RuntimeError(f"no samples on channel(s) {dead} after {stall_s} s: "
                                   "the stream does not reach this process")
            for i, t0 in enumerate(t0s):
                if fixed_hz is not None:
                    break
                for t in tune_plan(p, t0):
                    wait_until(t.at_ns)
                    control.set_frequency(chans[t.channel].ssrc, t.freq_hz)
                    sent = clock_ns()
                    confirms.put((t.channel, t.step, i))
                    tune_rows.append([(t.channel, t.freq_hz, t.step, i, t.at_ns, sent)])
            wait_until(end_ns)
        finally:
            stop.set()
            if th is not None:
                th.join(timeout=5)
            for s in streams:
                s.stop()
            for ch in chans:
                if ch.ssrc is not None:
                    try:
                        control.remove_channel(ch.ssrc)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("removing channel %d failed: %s", ch.index, exc)
            flush()
    return out_path
