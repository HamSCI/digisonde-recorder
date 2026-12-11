import numpy as np

from conftest import SMALL, T0
from digisonde_recorder.offline import cut_steps, decode, summary


def test_echo_delay_recovered_per_step(capture):
    ion = decode(capture(echoes={1: 300, 3: 420}))
    assert ion.t0_ns == T0 and ion.missing == {}
    assert int(np.nanargmax(ion.snr[0, 1])) == 300
    assert int(np.nanargmax(ion.snr[0, 3])) == 420


def test_every_step_is_cut_at_one_dwell(capture):
    steps = list(cut_steps(capture()))
    assert [k for k, _, _ in steps] == [0, 1, 2, 3]
    assert all(len(iq) == 16_000 for _, iq, _ in steps)


def test_late_retune_marks_step_missing(capture):
    ion = decode(capture(echoes={2: 300}, late={2}))
    assert ion.missing == {2: "late retune"}


def test_gap_marks_step_missing(capture):
    # step 1 starts 1.16 s after the channel's first sample: index 116000
    ion = decode(capture(echoes={1: 300}, gaps=[(1, 120_000, 640)]))
    assert ion.missing == {1: "gap"}


def test_cut_across_rtp_wrap(capture):
    a = decode(capture(echoes={1: 300, 2: 77}, rtp0=0))
    b = decode(capture(echoes={1: 300, 2: 77}, rtp0=2**32 - 150_000))
    assert b.missing == {} and np.array_equal(np.isnan(a.snr), np.isnan(b.snr))
    assert int(np.nanargmax(b.snr[0, 2])) == 77


def test_summary_names_the_missing_steps(capture):
    text = summary(decode(capture(echoes={1: 300}, late={2})))
    assert "step 2: late retune" in text and "4 steps" in text


def test_png_is_written(capture, tmp_path):
    from digisonde_recorder.plot import ionogram_png
    out = ionogram_png(decode(capture(echoes={1: 300})), tmp_path / "i.png")
    assert out.stat().st_size > 1000
