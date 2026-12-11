"""A fake radiod for capture tests: channels that stream 100 kS/s in real time."""
import threading
import time
from types import SimpleNamespace

import numpy as np


class FakeControl:
    def __init__(self, rate=100_000):
        self.rate = rate
        self.calls = []
        self.freq = {}
        self.t_start = time.time_ns()

    fail_on_ensure = None

    def ensure_channel(self, **kw):
        self.calls.append(("ensure", kw, time.time_ns()))
        if self.fail_on_ensure is not None and len(
                [c for c in self.calls if c[0] == "ensure"]) == self.fail_on_ensure:
            raise TimeoutError("fake ensure failure")
        ssrc = int(kw["frequency_hz"]) // 1000
        self.freq[ssrc] = kw["frequency_hz"]
        return SimpleNamespace(ssrc=ssrc, frequency=kw["frequency_hz"])

    def set_frequency(self, ssrc, f):
        self.calls.append(("tune", ssrc, f))
        self.freq[ssrc] = f

    def set_channel_lifetime(self, ssrc, frames, encoding=None):
        self.calls.append(("lifetime", ssrc, frames, encoding))

    def remove_channel(self, ssrc):
        self.calls.append(("remove", ssrc))

    def poll_status(self, ssrc, timeout):
        self.calls.append(("poll", ssrc))
        now = time.time_ns()
        rtp = round((now - self.t_start) * self.rate / 1e9)
        return SimpleNamespace(
            frontend=SimpleNamespace(input_samples=rtp * 1296, input_samprate=129_600_000),
            gps_time=now - 18 * 10**9, rtp_timesnap=rtp & 0xFFFFFFFF, filter_blocksize=2592,
            output_samprate=self.rate, frequency=self.freq[ssrc])


class FakeStream:
    def __init__(self, control, info, cb, batch=2000, silent=False):
        self.silent = silent
        self.control, self.info, self.cb, self.batch = control, info, cb, batch
        self.stop_ev = threading.Event()

    def start(self):
        if self.silent:
            return
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        rate = self.control.rate
        sent = 0
        while not self.stop_ev.is_set():
            due = self.control.t_start + sent * 1e9 / rate
            if time.time_ns() < due:
                time.sleep(0.002)
                continue
            x = (np.ones(self.batch) * (self.control.freq[self.info.ssrc] / 1e6)).astype(
                np.complex64)
            self.cb(x, SimpleNamespace(delivered_rtp_start=sent & 0xFFFFFFFF, batch_gaps=[],
                                       epoch_start=sent == 0))
            sent += self.batch

    def stop(self):
        self.stop_ev.set()
