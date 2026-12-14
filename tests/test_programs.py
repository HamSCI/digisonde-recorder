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


def test_listen_900_fills_most_of_each_quarter_hour():
    p = PROGRAMS["listen-900"]
    span = p.frequency_count * p.dwell_s
    assert 860 <= span <= p.interval_s
