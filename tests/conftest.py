import json
import sys
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pytest
from hamsci_dsp.digisonde import Program, template

sys.path.insert(0, str(Path(__file__).parent))

GPS_TO_UTC_NS = 10**9 * (315964800 - 18)
RATE = 100_000
SMALL = Program(name="small", interval_s=60, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
                freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=16, ipp_us=10000)  # 4 x 0.16 s
MUX = Program(name="mux", interval_s=60, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
              freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=16, ipp_us=20000,
              physical_ipp_us=10000, multiplex_block_pulses=4, fine_step_hz=5000)  # 4 x 0.32 s
T0 = 1_796_860_800 * 10**9


def synth_step(p, gate):
    """One dwell at 100 kS/s carrying the program's first fine frequency, with
    an echo at `gate`: logical pulse l sits in physical slot
    multiplex_pulse_index(l, block, fine)."""
    from hamsci_dsp.digisonde import multiplex_pulse_index
    phys = (p.physical_ipp_us or p.ipp_us) // 10
    nd = p.n_ipp * p.ipp_us // 10
    if not p.multiplex_block_pulses:
        return np.roll(template(nd, RATE, p.ipp_us, 3), gate)
    wave = template(p.n_ipp * phys, RATE, phys, 3)
    x = np.zeros(nd, np.complex64)
    for l in range(p.n_ipp):
        slot = multiplex_pulse_index(l, p.multiplex_block_pulses, p.fine_count)
        x[slot * phys + gate:(slot + 1) * phys] = wave[l * phys:(l + 1) * phys - gate]
    return x


def late_ns(rng, ms):
    """A status pair's lateness: a third arrive on time, the rest up to ms late."""
    return 0 if rng.random() < 1 / 3 else int(rng.uniform(0, ms) * 1e6)


BLOCK_IN, BLOCK_OUT = 2_592_000, 2000   # radiod's 20 ms block at 129.6 MS/s in, 100 kS/s out


def make_capture(path, p=SMALL, echoes=None, rtp0=0, gaps=(), late=(), unconfirmed=(), seed=0,
                 confirm_ns=5_000_000, poll_late_ms=0.0, ch1_late_ms=0.0, bad_counter=None):
    """A capture file as capture.run writes it.  Each channel streams from
    T0 - 1 s for the sweep plus 2 s; sample i carries RTP rtp0 + i.  echoes:
    {step: gate}; gaps: [(channel, start_index, length)] zero-filled and
    reported; late: steps whose retune went out at the step's start;
    unconfirmed: steps no poll confirms; poll_late_ms: each poll's GPS time
    stamped up to this much late (radiod's pair is not atomic); ch1_late_ms:
    every channel-1 GPS stamp a further constant amount late (N8UR 12-11:
    0.48 ms); bad_counter: a channel whose polls' INPUT_SAMPLES never agree.
    Poll RTPs sit on radiod's block grid, as RTP_TIMESNAP does."""
    late_rng = np.random.default_rng(seed + 99)
    echoes = echoes or {}
    rng = np.random.default_rng(seed)
    start = T0 - 10**9
    n = round((p.frequency_count * p.dwell_s + 2) * RATE)
    nd = round(p.n_ipp * p.ipp_us * 1e-6 * RATE)
    with h5py.File(path, "w") as h:
        h.attrs.update(program=json.dumps(asdict(p)), t0_ns=np.array([T0], dtype=np.int64),
                       rate=RATE, margin_s=1.0, edge_hz=15000, tool="test", status="x")
        polls = []
        for c in (0, 1):
            x = (0.05 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
            for k, g in echoes.items():
                if k % 2 == c:
                    i0 = round((p.step_start_ns(T0, k) - start) * RATE / 1e9)
                    x[i0:i0 + nd] += synth_step(p, g)
            gap_at = {}
            for ch, a, ln in gaps:
                if ch == c:
                    x[a:a + ln] = 0
                    gap_at[a // 2000] = 1
            h[f"ch{c}/samples"] = x
            rows = [(((rtp0 + i) & 0xFFFFFFFF), min(2000, n - i), start + i * 10**4,
                     gap_at.get(i // 2000, 0), int(i == 0)) for i in range(0, n, 2000)]
            h[f"ch{c}/packets"] = np.array(rows, dtype=[("rtp", "u4"), ("n", "u4"),
                                                        ("host_ns", "i8"), ("gaps", "u2"),
                                                        ("epoch", "u1")])
            for j in range(0, n, RATE):           # one poll a second
                polls.append((c, start + j * 10**4, (rtp0 + j) & 0xFFFFFFFF, j * 1296, BLOCK_IN,
                              129_600_000, RATE, start + j * 10**4 - GPS_TO_UTC_NS
                              + late_ns(late_rng, poll_late_ms), 0.0, -2,
                              255))
        tunes = []
        for k in range(p.frequency_count):
            due = T0 - 10**9 if k < 2 else p.step_start_ns(T0, k - 1) + 10**8
            sent = p.step_start_ns(T0, k) if k in late else due + 10**6
            tunes.append((k % 2, p.frequency_hz(k), k, 0, due, sent))
            if k not in unconfirmed:
                j = round((sent + confirm_ns - start) * RATE / 1e9) // BLOCK_OUT * BLOCK_OUT
                polls.append((k % 2, sent + confirm_ns, (rtp0 + j) & 0xFFFFFFFF, j * 1296, BLOCK_IN,
                              129_600_000, RATE, start + j * 10**4 - GPS_TO_UTC_NS
                              + late_ns(late_rng, poll_late_ms),
                              p.frequency_hz(k), k, 0))
        end = p.step_start_ns(T0, p.frequency_count)
        tunes += [(c, p.freq_start_hz - (50_000, 75_000)[c], -1, 0, end + 10**8, end + 10**8 + 10**6)
                  for c in (0, 1)]
        polls = [r[:7] + (r[7] + (int(ch1_late_ms * 1e6) if r[0] == 1 else 0),) + r[8:]
                 for r in polls]
        if bad_counter is not None:
            polls = [r[:3] + (r[3] + i * 7 * BLOCK_IN // 3,) + r[4:] if r[0] == bad_counter else r
                     for i, r in enumerate(polls)]
        polls.sort(key=lambda r: r[1])
        h["polls"] = np.array(polls, dtype=[("channel", "u1"), ("host_ns", "i8"),
                                            ("rtp_timesnap", "i8"), ("input_samples", "i8"),
                                            ("filter_blocksize", "i8"), ("input_samprate", "i8"),
                                            ("output_samprate", "i8"), ("gps_time_ns", "i8"),
                                            ("frequency", "f8"), ("step", "i4"),
                                            ("sounding", "u1")])
        h["tunes"] = np.array(tunes, dtype=[("channel", "u1"), ("freq_hz", "f8"), ("step", "i4"),
                                            ("sounding", "u1"), ("due_ns", "i8"),
                                            ("sent_host_ns", "i8")])
    return Path(path)


@pytest.fixture
def capture(tmp_path):
    return lambda **kw: make_capture(tmp_path / "cap.h5", **kw)
