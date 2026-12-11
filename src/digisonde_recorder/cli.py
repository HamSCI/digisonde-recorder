"""digisonde-recorder command line."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from digisonde_recorder.programs import PROGRAMS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="digisonde-recorder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="record soundings to one HDF5 file")
    c.add_argument("--status", required=True, help="radiod status name")
    c.add_argument("--program", required=True, choices=sorted(PROGRAMS))
    c.add_argument("--soundings", type=int, default=1)
    c.add_argument("--margin", type=float, default=2.0, help="seconds kept on each side")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--fixed", type=float, nargs=2, metavar=("HZ0", "HZ1"),
                   help="hold the channels on these frequencies (onset search); no retuning")
    d = sub.add_parser("decode", help="decode a captured sounding offline")
    d.add_argument("capture", type=Path)
    d.add_argument("--sounding", type=int, default=0)
    d.add_argument("--png", type=Path)
    d.add_argument("--onset", type=float, help="override the program's onset (s)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "capture":
        from digisonde_recorder.capture import run
        out = run(a.status, PROGRAMS[a.program], a.out, soundings=a.soundings,
                  margin_s=a.margin, fixed_hz=tuple(a.fixed) if a.fixed else None)
        print(out)
        return 0
    from digisonde_recorder.offline import decode, summary
    ion = decode(a.capture, a.sounding, onset_s=a.onset)
    print(summary(ion))
    if a.png:
        from digisonde_recorder.plot import ionogram_png
        ionogram_png(ion, a.png)
    return 0


if __name__ == "__main__":
    sys.exit(main())
