"""Programs the capture tool knows by name.  Provisional until a capture measures them."""
from hamsci_dsp.digisonde import Program

PROGRAMS = {
    # GIRO program 14153 (Millstone MHJ45, shared with Thule) as chirpsounder2's
    # catalog describes it, with the top widened to 18 MHz so a capture records
    # either reported top (16 MHz GIRO, 18 MHz chirpsounder2's W2NAF config).
    "14153-provisional": Program(
        name="14153-provisional", interval_s=450, start_offset_s=0, onset_s=0.0,
        freq_start_hz=2e6, freq_stop_hz=18e6, freq_step_hz=25e3, n_ipp=16, ipp_us=20000,
        physical_ipp_us=10000, multiplex_block_pulses=4, fine_step_hz=5000, mode=3),
    # chirpsounder2's verified W2NAF Millstone config (988c847).
    "w2naf-chirpsounder": Program(
        name="w2naf-chirpsounder", interval_s=450, start_offset_s=0, onset_s=0.0,
        freq_start_hz=2e6, freq_stop_hz=18e6, freq_step_hz=25e3, n_ipp=32, ipp_us=10000),
}
