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


def test_unconfirmed_retune_marks_step_missing(capture):
    ion = decode(capture(echoes={1: 300}, unconfirmed={1}))
    assert ion.missing == {1: "unconfirmed retune"}


def test_window_past_the_channels_next_retune_is_refused(capture):
    path = capture(echoes={1: 300})
    # the fixture's lead is 0.1 s on a 0.16 s dwell: channel k%2 leaves f_k at
    # start(k+1) + 0.1 s, so a window shifted 0.15 s runs past it
    reasons = {k: r for k, _, r in cut_steps(path, onset_s=0.15)}
    assert reasons[0] == "retuned during step" and reasons[3] == "retuned during step"
    assert {k for k, iq, _ in cut_steps(path, onset_s=0.05) if iq is not None} == {0, 1, 2, 3}


def test_multiplexed_capture_decodes(tmp_path):
    from conftest import MUX, make_capture
    ion = decode(make_capture(tmp_path / "m.h5", p=MUX, echoes={1: 250, 2: 610}))
    assert ion.missing == {} and ion.snr.shape == (2, 4, 1000)
    assert int(np.nanargmax(ion.snr[0, 1])) == 250 and int(np.nanargmax(ion.snr[0, 2])) == 610


def test_a_confirmation_that_lands_after_the_step_began_still_counts(capture):
    # B4: poll_status answers a median 257 ms after the tune, after the step began;
    # the fixture's next tune on the channel comes 0.32 s after this one
    ion = decode(capture(echoes={2: 300}, confirm_ns=150_000_000))
    assert ion.missing == {}


def test_a_confirmation_after_the_channels_next_retune_does_not_count(capture):
    ion = decode(capture(echoes={2: 300}, confirm_ns=400_000_000))
    assert set(ion.missing.values()) == {"unconfirmed retune"}


def test_labels_survive_late_gps_stamps_on_the_polls(capture):
    # B4: the pair runs a median 4.5 ms, up to 47 ms, late; the least-late fit holds
    ion = decode(capture(echoes={0: 300, 1: 300, 2: 300, 3: 300}, poll_late_ms=20.0))
    assert [int(np.nanargmax(ion.snr[0, k])) for k in range(4)] == [300, 300, 300, 300]


def test_decode_takes_an_onset_override(capture):
    ion = decode(capture(echoes={1: 300}), onset_s=0.01)
    assert ion.program.onset_s == 0.01


def test_channels_agree_when_one_channels_status_stamps_run_late(capture):
    # N8UR 12-11: channel 1's GPS stamps ran a constant 0.48 ms later than
    # channel 0's, so per-channel pair labels put its echoes 48 gates late.
    # Both channels share radiod's input-sample counter; labels go through it.
    ion = decode(capture(echoes={0: 300, 1: 300, 2: 300, 3: 300}, ch1_late_ms=0.48))
    assert [int(np.nanargmax(ion.snr[0, k])) for k in range(4)] == [300, 300, 300, 300]


def test_a_channel_whose_counter_pairs_never_agree_is_refused(capture):
    ion = decode(capture(echoes={0: 300, 1: 300}, bad_counter=1))
    assert ion.missing == {1: "no map", 3: "no map"}
    assert int(np.nanargmax(ion.snr[0, 0])) == 300
