import pytest

from digisonde_recorder.programs import PROGRAMS


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_every_program_validates_and_carries_its_own_name(name):
    PROGRAMS[name].validate()
    assert PROGRAMS[name].name == name


def test_eglin_13383_follows_the_catalog_grid():
    p = PROGRAMS["13383-provisional"]
    assert (p.freq_start_hz, p.freq_stop_hz, p.freq_step_hz) == (2e6, 10e6, 25e3)
    assert p.interval_s == 450 and p.fine_step_hz == 5000 and p.physical_ipp_us == 10000
    assert p.frequency_count == 320


def test_eglin_13383_passes_5_1_and_6_9_mhz_when_sigma_heard_it():
    # SIGMA 2026-12-14 02:15Z listen capture: 79.39 s and 125.47 s past the 450 s grid
    p = PROGRAMS["13383-provisional"]
    for f_hz, heard_s in ((5.1e6, 79.39), (6.9e6, 125.47)):
        k = round((f_hz - p.freq_start_hz) / p.freq_step_hz)
        assert abs(p.step_start_ns(0, k) / 1e9 + 0.04 - heard_s) < 0.02


def test_listen_900_fills_most_of_each_quarter_hour():
    p = PROGRAMS["listen-900"]
    span = p.frequency_count * p.dwell_s
    assert 860 <= span <= p.interval_s


def test_eglin_13383_carries_the_code_its_sweep_measured():
    p = PROGRAMS["13383-provisional"]
    assert (p.mode, p.multiplex_block_pulses, p.multiplex_phase_pulses) == (1, 4, 5)
    assert not p.polarization_interleaved
