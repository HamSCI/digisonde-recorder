import json
import time

import h5py
import numpy as np
import pytest
from hamsci_dsp.digisonde import Program

from digisonde_recorder.capture import estimate_bytes, run
from fakes import FakeControl, FakeStream

FAST = Program(name="fast", interval_s=1, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
               freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=4, ipp_us=10000)   # 4 steps, 40 ms


def test_refuses_when_disk_too_small(tmp_path):
    ctl = FakeControl()
    with pytest.raises(RuntimeError, match="refuses to start"):
        run("x", FAST, tmp_path / "c.h5", control=ctl, stream_factory=None,
            free_bytes=lambda d: 2 * estimate_bytes(FAST, 1, 2.0) - 1)
    assert ctl.calls == []


def test_refuses_more_than_three_soundings(tmp_path):
    with pytest.raises(ValueError):
        run("x", FAST, tmp_path / "c.h5", soundings=4, control=FakeControl())


def test_capture_writes_every_table(tmp_path):
    ctl = FakeControl()
    out = run("x", FAST, tmp_path / "c.h5", control=ctl,
              stream_factory=lambda info, cb: FakeStream(ctl, info, cb),
              margin_s=0.1, open_s=0.2, poll_period_s=0.05, flush_period_s=0.1,
              anchor_path=tmp_path / "none.json")
    with h5py.File(out) as h:
        assert json.loads(h.attrs["program"])["name"] == "fast"
        t0 = int(h.attrs["t0_ns"][0])
        for c in (0, 1):
            assert h[f"ch{c}/samples"].shape[0] > 0
            pk = h[f"ch{c}/packets"][:]
            assert pk["n"].sum() == h[f"ch{c}/samples"].shape[0]
        polls = h["polls"][:]
        assert set(polls["channel"]) == {0, 1}
        tunes = h["tunes"][:]
        assert list(tunes["step"]) == [0, 1, 2, 3, -1, -1]
        assert np.all(np.diff(tunes["due_ns"]) >= 0)
        assert np.all(tunes["sent_host_ns"] >= tunes["due_ns"])
        assert len(h["anchors"]) > 0 and h["anchors"][0]["text"] in (b"", "")
    ensures = [c for c in ctl.calls if c[0] == "ensure"]
    assert len(ensures) == 2 and ensures[0][1]["sample_rate"] == 100_000
    assert ensures[0][1]["low_edge"] == -15_000 and ensures[0][1]["encoding"] == 4
