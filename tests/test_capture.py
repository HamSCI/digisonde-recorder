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


SLOW = Program(name="slow", interval_s=2, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
               freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=4, ipp_us=10000)


def _run(tmp_path, ctl, p=FAST, **kw):
    sf = kw.pop("stream_factory", lambda info, cb: FakeStream(ctl, info, cb))
    args = dict(control=ctl, stream_factory=sf, margin_s=0.1, open_s=0.2, poll_period_s=0.05,
                stall_s=0.2,
                flush_period_s=0.1, anchor_path=tmp_path / "none.json")
    args.update(kw)
    return run("x", p, tmp_path / "c.h5", **args)


def test_channels_open_just_before_the_sounding(tmp_path):
    ctl = FakeControl()
    out = _run(tmp_path, ctl, p=SLOW)
    with h5py.File(out) as h:
        t0 = int(h.attrs["t0_ns"][0])
    first_open = min(c[2] for c in ctl.calls if c[0] == "ensure")
    assert first_open >= t0 - round(0.3e9) - 50_000_000


def test_every_tune_is_confirmed_by_a_poll(tmp_path):
    ctl = FakeControl()
    out = _run(tmp_path, ctl)
    with h5py.File(out) as h:
        polls = h["polls"][:]
        tunes = h["tunes"][:]
    for t in tunes:
        conf = polls[(polls["channel"] == t["channel"]) & (polls["step"] == t["step"])
                     & (polls["sounding"] == t["sounding"])]
        assert len(conf) == 1 and abs(conf["frequency"][0] - t["freq_hz"]) < 1


def test_lifetime_refresh_reasserts_f32(tmp_path):
    ctl = FakeControl()
    _run(tmp_path, ctl)
    lifes = [c for c in ctl.calls if c[0] == "lifetime"]
    assert lifes and all(c[3] == 4 for c in lifes)


def test_channels_are_removed_at_the_end(tmp_path):
    ctl = FakeControl()
    _run(tmp_path, ctl)
    removed = {c[1] for c in ctl.calls if c[0] == "remove"}
    ensured = {c[1]["frequency_hz"] // 1000 for c in ctl.calls if c[0] == "ensure"}
    assert removed == {int(x) for x in ensured}


def test_a_failed_open_releases_the_first_channel(tmp_path):
    ctl = FakeControl()
    ctl.fail_on_ensure = 2
    with pytest.raises(TimeoutError):
        _run(tmp_path, ctl)
    assert [c for c in ctl.calls if c[0] == "remove"] == [("remove", 1950)]


def test_no_samples_aborts_and_releases(tmp_path):
    ctl = FakeControl()
    with pytest.raises(RuntimeError, match="no samples"):
        _run(tmp_path, ctl, stream_factory=lambda info, cb: FakeStream(ctl, info, cb, silent=True),
             stall_s=0.3)
    assert len([c for c in ctl.calls if c[0] == "remove"]) == 2


def test_fixed_mode_never_retunes(tmp_path):
    ctl = FakeControl()
    out = _run(tmp_path, ctl, fixed_hz=(5.0e6, 7.0e6))
    with h5py.File(out) as h:
        assert len(h["tunes"]) == 0 and list(h.attrs["fixed_hz"]) == [5.0e6, 7.0e6]
    assert not [c for c in ctl.calls if c[0] == "tune"]
    assert sorted(c[1]["frequency_hz"] for c in ctl.calls if c[0] == "ensure") == [5.0e6, 7.0e6]
