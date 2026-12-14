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
    # GIRO program 13383 (Eglin EG931) as chirpsounder2's catalog describes it
    # (988c847): 2-10 MHz in 25 kHz steps, 100 Hz pulse rate, two fine
    # frequencies 5 kHz apart, multiplexed, no phase switching; cadence 450 s.
    # The dwell is 0.64 s, not 14153's 0.32 s: SIGMA's fixed capture of 12-14
    # 02:15Z heard its pulses pass 5.1 and 6.9 MHz at 79.39 and 125.47 s past the
    # 450 s grid, steps 124 and 196 x 0.64 s + 0.04 s onset.  So n_ipp 32.
    # Its sweep capture (02:52:30 and 03:00Z) set the rest: CodeSearch on the
    # strongest steps found mode 1 (not Millstone's 3), 10 ms pulses, two fine
    # frequencies, block 4, no interleave; decoding 49 steps at 5.5-6.7 MHz in
    # both soundings scored best with the read window 5 pulses into the
    # sequence (multiplex_phase_pulses 5).
    "13383-provisional": Program(
        name="13383-provisional", interval_s=450, start_offset_s=0, onset_s=0.0,
        freq_start_hz=2e6, freq_stop_hz=10e6, freq_step_hz=25e3, n_ipp=32, ipp_us=20000,
        physical_ipp_us=10000, multiplex_block_pulses=4, multiplex_phase_pulses=5,
        fine_step_hz=5000, mode=1),
    # Not a sounder: a listening window for fixed-frequency captures (--fixed).
    # Its "sweep" (170 dwells of 5.12 s) fills 870 s of each quarter hour, so a
    # fixed capture records 0 to 870 s past it: every sounding of a 300, 450 or
    # 900 s cadence that passes the two frequencies in that time, whatever its
    # pulse count or dwell.  For transmitters whose pulse pattern is unknown.
    "listen-900": Program(
        name="listen-900", interval_s=900, start_offset_s=0, onset_s=0.0,
        freq_start_hz=1e6, freq_stop_hz=9.5e6, freq_step_hz=50e3, n_ipp=128, ipp_us=40000),
}
