from hamsci_dsp.digisonde import Program

from digisonde_recorder.capture import estimate_bytes, next_start
from digisonde_recorder.programs import PROGRAMS
from digisonde_recorder.schedule import park_hz, tune_plan

P = PROGRAMS["14153-provisional"]
T0 = 1_796_860_800 * 10**9


def test_tune_plan_alternates_channels_one_dwell_early():
    plan = tune_plan(P, T0, lead_s=0.1)
    t5 = next(t for t in plan if t.step == 5)
    assert t5.channel == 1 and t5.freq_hz == P.frequency_hz(5)
    assert t5.at_ns == P.step_start_ns(T0, 4) + 100_000_000


def test_first_two_steps_tune_a_second_early():
    plan = tune_plan(P, T0)
    assert [(t.step, t.channel, t.at_ns) for t in plan[:2]] == [
        (0, 0, T0 - 10**9), (1, 1, T0 - 10**9)]


def test_tune_plan_parks_both_channels_after_the_last_step():
    plan = tune_plan(P, T0)
    last = P.frequency_count - 1
    tail = plan[-2:]
    assert {t.channel for t in tail} == {0, 1} and all(t.step == -1 for t in tail)
    assert [t.freq_hz for t in sorted(tail, key=lambda t: t.channel)] == [park_hz(P, 0),
                                                                          park_hz(P, 1)]
    assert all(t.at_ns >= P.step_start_ns(T0, last + 1) for t in tail)
    assert [t.at_ns for t in plan] == sorted(t.at_ns for t in plan)


def test_park_frequencies_differ_so_the_channels_get_their_own_ssrc():
    assert park_hz(P, 0) != park_hz(P, 1) and park_hz(P, 1) < P.freq_start_hz


def test_next_start_skips_a_sounding_in_progress():
    assert next_start(P, T0 + 10 * 10**9, margin_s=2.0) == T0 + 450 * 10**9


def test_next_start_leaves_time_to_open():
    assert next_start(P, T0 - 6 * 10**9, margin_s=2.0) == T0 + 450 * 10**9
    assert next_start(P, T0 - 8 * 10**9, margin_s=2.0) == T0


def test_estimate_bytes_for_one_sounding():
    sweep = P.frequency_count * P.dwell_s
    assert estimate_bytes(P, 1, 2.0) == round(2 * 8 * 100_000 * (sweep + 4.0 + 5.0)) + 10**6


def test_lead_must_be_shorter_than_a_dwell():
    import pytest
    short = Program(name="s", interval_s=1, start_offset_s=0, onset_s=0, freq_start_hz=2.0e6,
                    freq_stop_hz=2.1e6, freq_step_hz=25e3, n_ipp=4, ipp_us=10000)
    with pytest.raises(ValueError):
        tune_plan(short, T0, lead_s=0.04)


def test_default_lead_centres_the_onset_tolerance():
    plan = tune_plan(P, T0)
    t5 = next(t for t in plan if t.step == 5)
    assert t5.at_ns == P.step_start_ns(T0, 4) + round((P.dwell_s - 0.03) / 2 * 1e9)


def test_estimate_covers_open_wait_and_the_gaps_between_soundings():
    sweep = P.frequency_count * P.dwell_s
    span = 5.0 + 2 * 2.0 + 2 * 450 + sweep
    assert estimate_bytes(P, 3, 2.0) == round(2 * 8 * 100_000 * span) + 10**6


def test_parking_waits_one_lead_after_the_sweep():
    plan = tune_plan(P, T0)
    lead = round((P.dwell_s - 0.03) / 2 * 1e9)
    assert all(t.at_ns == P.step_start_ns(T0, P.frequency_count) + lead
               for t in plan if t.step == -1)
