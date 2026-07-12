"""
Feature extraction for rolling-element bearing condition monitoring.

Two families of features, and the difference between them is the point
of this whole repository.

--------------------------------------------------------------------
1. TIME-DOMAIN STATISTICS  (what most ML tutorials stop at)
--------------------------------------------------------------------
  rms            Overall energy. What a handheld vibration meter reads.
                 Rises LATE. By the time RMS alarms, you are planning a
                 replacement, not preventing one.

  kurtosis       Fourth moment. Measures "spikiness".
                 Gaussian noise = 3.0. Impulses push it up.
                 Rises EARLY, because a defect makes impulses long before
                 it makes energy.
                 TRAP: once the defect spalls and impulses smear together,
                 kurtosis FALLS BACK toward 3 while the bearing is dying.
                 A kurtosis-only alarm can un-alarm itself. This is real.

  crest_factor   peak / rms. Same idea as kurtosis, same trap.
  skewness       Asymmetry.
  shape_factor   rms / mean(|x|).
  peak           max(|x|).

--------------------------------------------------------------------
2. ENVELOPE SPECTRUM AT BPFO  (what a vibration analyst actually uses)
--------------------------------------------------------------------
A bearing defect does not produce a tone at BPFO. It produces impulses
AT the BPFO RATE, and each impulse rings a high-frequency structural
resonance (here ~3.2 kHz).

So a plain FFT shows you energy at 3.2 kHz and tells you nothing useful.
The diagnostic information is in the ENVELOPE - the amplitude modulation
of that resonance.

The procedure (standard practice, ISO 13373):

    1. Band-pass around the resonance      -> isolate the ringing
    2. Hilbert transform -> |analytic|     -> extract the envelope
    3. FFT the envelope                    -> the modulation spectrum
    4. Read the amplitude at BPFO          -> defect severity

This is a PHYSICS-INFORMED feature. It answers "is there energy at the
frequency this specific bearing geometry would fail at", not "does this
look weird". It is specific: it will not fire for imbalance, misalignment,
looseness, or a bad coupling.

That specificity is the entire difference between a maintenance alert
someone acts on and one they learn to ignore.
"""

import numpy as np
import pandas as pd
from scipy import signal, stats
from pathlib import Path
import json


# ---------------------------------------------------------------- time domain
def time_features(x):
    x = np.asarray(x, dtype=float)
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    mean_abs = np.mean(np.abs(x))
    return {
        "rms": rms,
        "peak": peak,
        "kurtosis": stats.kurtosis(x, fisher=False),   # 3.0 == Gaussian
        "skewness": stats.skew(x),
        "crest_factor": peak / rms if rms > 0 else 0.0,
        "shape_factor": rms / mean_abs if mean_abs > 0 else 0.0,
    }


# ------------------------------------------------------------ envelope analysis
def envelope_spectrum(x, fs, band=(2500, 4000)):
    """Band-pass -> Hilbert envelope -> FFT. Returns (freqs, amplitude)."""
    nyq = fs / 2.0
    sos = signal.butter(4, [band[0] / nyq, band[1] / nyq], btype="band", output="sos")
    filtered = signal.sosfiltfilt(sos, x)

    env = np.abs(signal.hilbert(filtered))
    env = env - env.mean()                      # kill the DC term

    n = len(env)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(env * win)) * 2.0 / np.sum(win)
    freqs = np.fft.rfftfreq(n, 1.0 / fs)
    return freqs, spec


def band_amplitude(freqs, spec, f0, tol=2.5):
    """Peak amplitude within +/- tol Hz of f0."""
    m = (freqs >= f0 - tol) & (freqs <= f0 + tol)
    return float(spec[m].max()) if m.any() else 0.0


def envelope_features(x, fs, bpfo, shaft_hz):
    freqs, spec = envelope_spectrum(x, fs)

    bpfo_1x = band_amplitude(freqs, spec, bpfo)
    bpfo_2x = band_amplitude(freqs, spec, 2 * bpfo)
    bpfo_3x = band_amplitude(freqs, spec, 3 * bpfo)

    # Noise floor: everything outside the BPFO family and the shaft family.
    # NOTE: the floor must exclude EVERY BPFO harmonic, not just the first few.
    # An impulse train puts energy at all multiples of BPFO. If higher harmonics
    # leak into the floor estimate, the floor rises with the fault and the SNR
    # ratio cancels itself out. Found this the hard way.
    mask = np.ones_like(freqs, dtype=bool)
    for k in range(1, 9):
        mask &= ~((freqs >= k * bpfo - 5) & (freqs <= k * bpfo + 5))
    for k in range(1, 5):
        mask &= ~((freqs >= k * shaft_hz - 4) & (freqs <= k * shaft_hz + 4))
    mask &= (freqs > 20) & (freqs < 900)
    floor = float(np.median(spec[mask])) if mask.any() else 1e-9

    return {
        "bpfo_1x": bpfo_1x,
        "bpfo_2x": bpfo_2x,
        "bpfo_3x": bpfo_3x,
        # The headline feature. Amplitude at the fault frequency, normalised
        # by the local noise floor -> immune to load-driven amplitude drift.
        "bpfo_snr": bpfo_1x / floor if floor > 0 else 0.0,
        # Harmonics matter: a real defect rings at BPFO AND its multiples.
        # A single peak is more likely to be a coincidence.
        "bpfo_harmonic_sum": (bpfo_1x + bpfo_2x + bpfo_3x) / floor if floor > 0 else 0.0,
        "envelope_floor": floor,
    }


# -------------------------------------------------------------------- pipeline
def main():
    root = Path(__file__).resolve().parents[1]
    data = root / "data"

    spec = json.loads((data / "machine_spec.json").read_text())
    fs = spec["fs_hz"]
    bpfo = spec["bpfo_hz"]
    shaft = spec["shaft_hz"]

    raw = np.load(data / "vibration_raw.npz")
    truth = pd.read_csv(data / "ground_truth.csv")

    print(f"Extracting features | fs={fs} Hz  BPFO={bpfo:.2f} Hz  shaft={shaft:.2f} Hz")

    rows = []
    for h in sorted(raw.files, key=int):
        x = raw[h]
        f = {"hour": int(h)}
        f.update(time_features(x))
        f.update(envelope_features(x, fs, bpfo, shaft))
        rows.append(f)

    df = pd.DataFrame(rows).merge(truth, on="hour")
    df.to_csv(data / "features.csv", index=False)

    print(f"wrote {data/'features.csv'}  ({len(df)} rows, {len(df.columns)} cols)\n")

    print("Mean feature value by regime:")
    cols = ["rms", "kurtosis", "crest_factor", "bpfo_snr"]
    summary = df.groupby("true_regime")[cols].mean()
    order = ["healthy", "incipient", "developed", "spalling"]
    print(summary.reindex(order).round(2).to_string())
    print()
    print("Read the 'incipient' row. That is the moment you want to catch.")


if __name__ == "__main__":
    main()
