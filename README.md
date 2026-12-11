# digisonde-recorder

A sigmond client that records Digisonde soundings heard at a station and
decodes them into oblique ionograms: for each frequency in the sounder's sweep,
the delays at which its pulses arrive.  It follows a sounder's published
program with two narrow radiod channels, retuning one while the other records,
and times every sample on the station's own ruler.

This first release holds only the capture tool and an offline decoder.  The
capture writes both channels' raw IQ, every status poll and every retune to one
HDF5 file; `digisonde_recorder.offline` cuts each frequency step out of it by
UTC and decodes it with `hamsci_dsp.digisonde`.  The running client, its
sigmondb rows, ionogram files and uploads come next.

The decoding comes from chirpsounder2 (MIT licence; Juha Vierinen, Alex
Chartier, Nathaniel Frissell and others), ported to Python in hamsci-dsp.
