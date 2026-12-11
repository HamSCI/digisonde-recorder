"""A quick-look PNG of a decoded sounding: O and X, frequency against one-way delay."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from hamsci_dsp.digisonde import Ionogram


def ionogram_png(ion: Ionogram, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, constrained_layout=True)
    f = ion.freqs_hz / 1e6
    d = ion.gates_s * 1e3
    for ax, pol, name in zip(axes, (0, 1), ("O", "X")):
        with np.errstate(divide="ignore", invalid="ignore"):
            db = 10 * np.log10(ion.snr[pol].T)
        m = ax.pcolormesh(f, d, db, shading="nearest", vmin=3, vmax=30, cmap="viridis")
        ax.set_title(f"{ion.program.name} {name}  "
                     f"{np.datetime64(ion.t0_ns, 'ns').astype('datetime64[s]')}Z")
        ax.set_xlabel("frequency (MHz)")
    axes[0].set_ylabel("one-way delay within the pulse period (ms)")
    fig.colorbar(m, ax=axes, label="SNR (dB)")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return Path(path)
