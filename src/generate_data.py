"""
Generate synthetic vibration data for a bearing run-to-failure test.

This is NOT random noise with a trend bolted on. Bearing faults have a
specific signature, and the point of this demo is that the detector keys
on the signature rather than on the amplitude.

Physics we reproduce:

  Healthy bearing
    Broadband noise + shaft rotation harmonics (1x, 2x, 3x).
    Gaussian. Kurtosis sits near 3.0.

  Incipient outer-race defect
    Each time a rolling element strikes the defect it excites a
    high-frequency structural resonance, which then rings down.
    This produces periodic IMPULSES at the Ball Pass Frequency,
    Outer race (BPFO).

    Impulses are spiky, and spikiness shows up in KURTOSIS long before
    it shows up in RMS. That is the whole basis of the early warning:
    an operator watching overall vibration level sees nothing for weeks
    while kurtosis is already climbing.

  Progressive wear
    Impulse amplitude grows. Eventually the defect spalls and spreads,
    the impulses smear together, and kurtosis FALLS BACK toward 3 even
    though the bearing is now badly damaged and RMS is through the roof.

    This is real, it is well documented, and it is a trap: a naive
    kurtosis-only alarm can un-alarm itself right before failure.

BPFO is computed from actual bearing geometry:

    BPFO = (n/2) * fr * (1 - (d/D) * cos(phi))
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

# ---- Machine + bearing spec (a plausible process pump) -------------------
SHAFT_RPM = 1780.0            # induction motor, 4-pole, ~60Hz
FR = SHAFT_RPM / 60.0         # shaft rate, Hz
N_BALLS = 9
BALL_DIA = 8.0                # mm
PITCH_DIA = 39.0              # mm
CONTACT_ANGLE = 0.0           # deep groove ball bearing

FS = 20_000                   # sampling rate, Hz
DURATION = 1.0                # seconds per snapshot
RESONANCE_HZ = 3200.0         # structural resonance the impulses excite
DAMPING = 900.0               # ring-down rate

N_SNAPSHOTS = 300             # one snapshot per hour -> 300 operating hours


def bpfo(fr, n, d, D, phi):
    """Ball Pass Frequency, Outer race."""
    return (n / 2.0) * fr * (1.0 - (d / D) * np.cos(phi))


BPFO = bpfo(FR, N_BALLS, BALL_DIA, PITCH_DIA, np.deg2rad(CONTACT_ANGLE))


def health_state(h):
    """
    Return (defect_amplitude, defect_sharpness) at operating hour h.

    Four regimes:
      0-150   healthy
      150-230 incipient defect, impulses emerge and grow
      230-275 developed defect, impulses large
      275-300 spalling, impulses smear (sharpness collapses, RMS spikes)
    """
    if h < 150:
        return 0.0, 1.0
    if h < 230:                      # incipient: amplitude ramps from 0
        t = (h - 150) / 80.0
        return 0.55 * t ** 1.5, 1.0
    if h < 275:                      # developed
        t = (h - 230) / 45.0
        return 0.55 + 1.05 * t, 1.0 - 0.25 * t
    t = (h - 275) / 25.0              # spalling: smeared, broadband
    return 1.60 + 2.4 * t, 0.75 - 0.65 * t


def make_snapshot(h):
    t = np.arange(int(FS * DURATION)) / FS
    amp, sharp = health_state(h)

    # --- baseline: shaft harmonics + broadband noise ---
    sig = (
        0.55 * np.sin(2 * np.pi * FR * t)
        + 0.22 * np.sin(2 * np.pi * 2 * FR * t + 0.7)
        + 0.09 * np.sin(2 * np.pi * 3 * FR * t + 1.9)
    )
    sig += RNG.normal(0, 0.16, t.size)

    # slow load-driven drift, so RMS is not a clean proxy for health
    sig *= 1.0 + 0.05 * np.sin(2 * np.pi * h / 90.0)

    # --- bearing fault impulses at BPFO ---
    if amp > 0:
        period = 1.0 / BPFO
        n_imp = int(DURATION / period)
        for k in range(n_imp):
            # slip: rolling elements are not perfectly periodic (1-2%)
            t0 = k * period * (1 + RNG.normal(0, 0.012))
            if t0 >= DURATION:
                continue
            idx = t >= t0
            dt = t[idx] - t0
            # Lower `sharp` = SLOWER decay = the ring lasts longer than the
            # gap between impulses = impulses overlap and fill in = the signal
            # stops being spiky. That is what spalling does. Kurtosis FALLS.
            decay = DAMPING * max(sharp, 0.10)
            ring = np.exp(-decay * dt) * np.sin(2 * np.pi * RESONANCE_HZ * dt)
            a = amp * (1 + RNG.normal(0, 0.10))
            sig[idx] += a * ring

        # spalling adds broadband energy on top of the impulses
        if sharp < 0.5:
            sig += RNG.normal(0, 0.30 * (0.5 - sharp) * 4, t.size)

    return sig


def main():
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)

    print(f"Shaft rate      : {FR:.2f} Hz ({SHAFT_RPM:.0f} rpm)")
    print(f"BPFO            : {BPFO:.2f} Hz  <- the fault frequency we look for")
    print(f"Sampling rate   : {FS} Hz")
    print(f"Snapshots       : {N_SNAPSHOTS} (1/hour)")
    print()

    rows = []
    raw = {}
    for h in range(N_SNAPSHOTS):
        s = make_snapshot(h)
        raw[h] = s.astype(np.float32)
        amp, sharp = health_state(h)
        rows.append({
            "hour": h,
            "true_defect_amplitude": amp,     # ground truth, for evaluation only
            "true_regime": (
                "healthy" if h < 150 else
                "incipient" if h < 230 else
                "developed" if h < 275 else
                "spalling"
            ),
        })

    np.savez_compressed(out / "vibration_raw.npz", **{str(k): v for k, v in raw.items()})
    pd.DataFrame(rows).to_csv(out / "ground_truth.csv", index=False)

    meta = pd.Series({
        "shaft_rpm": SHAFT_RPM, "shaft_hz": FR, "bpfo_hz": BPFO,
        "fs_hz": FS, "n_balls": N_BALLS, "ball_dia_mm": BALL_DIA,
        "pitch_dia_mm": PITCH_DIA, "resonance_hz": RESONANCE_HZ,
    })
    meta.to_json(out / "machine_spec.json", indent=2)

    print(f"wrote {out/'vibration_raw.npz'}")
    print(f"wrote {out/'ground_truth.csv'}")
    print(f"wrote {out/'machine_spec.json'}")
    print()
    print("Regimes:  healthy 0-149 | incipient 150-229 | developed 230-274 | spalling 275-299")


if __name__ == "__main__":
    main()
