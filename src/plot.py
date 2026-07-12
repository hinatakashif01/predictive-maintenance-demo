"""Four-panel diagnostic figure. The top-left panel is the whole argument."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import json
from features import envelope_spectrum

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

DEFECT_ONSET, SMOOTH = 150, 5
INK, MUTED = "#1a1a1a", "#8a8a8a"
GOOD, WARN, BAD = "#2a7f62", "#c98a2b", "#b23b3b"

df = pd.read_csv(DATA / "features_scored.csv")
res = pd.read_csv(DATA / "detection_results.csv")
spec = json.loads((DATA / "machine_spec.json").read_text())
raw = np.load(DATA / "vibration_raw.npz")

fig, ax = plt.subplots(2, 2, figsize=(14, 8.5))
fig.patch.set_facecolor("white")


def alarm_of(f):
    r = res[res.feature == f]
    return None if r.empty or pd.isna(r.alarm_hour.iloc[0]) else int(r.alarm_hour.iloc[0])


def dress(a, title, sub=None):
    a.set_title(title, fontsize=12, fontweight="bold", color=INK, loc="left", pad=10)
    if sub:
        a.text(0, 1.02, sub, transform=a.transAxes, fontsize=9, color=MUTED, va="bottom")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=.15, linewidth=.6)


# ================= PANEL 1: the whole argument =================
a = ax[0, 0]
for f, c, lw in [("rms", BAD, 2.2), ("kurtosis", WARN, 1.6), ("bpfo_harmonic_sum", GOOD, 2.2)]:
    v = df[f].rolling(SMOOTH, min_periods=1).median()
    v = (v - v[df.hour < 120].median()) / v[df.hour < 120].std()   # z vs baseline
    a.plot(df.hour, v, color=c, lw=lw, label=f)

a.axvline(DEFECT_ONSET, color=MUTED, ls=":", lw=1.2)
a.text(DEFECT_ONSET + 2, a.get_ylim()[1] * .93, "defect begins", fontsize=8, color=MUTED)

for f, c in [("bpfo_harmonic_sum", GOOD), ("rms", BAD)]:
    h = alarm_of(f)
    if h:
        a.axvline(h, color=c, ls="--", lw=1.4, alpha=.8)
        a.text(h - 2, a.get_ylim()[1] * .72, f"  {f}\n  alarms h{h}",
               fontsize=8, color=c, ha="right", fontweight="bold")

hb, hr = alarm_of("bpfo_harmonic_sum"), alarm_of("rms")
if hb and hr:
    a.annotate("", xy=(hb, -1.2), xytext=(hr, -1.2),
               arrowprops=dict(arrowstyle="<->", color=INK, lw=1.6))
    a.text((hb + hr) / 2, -2.4, f"{hr - hb} operating hours\nof extra warning",
           ha="center", fontsize=10, fontweight="bold", color=INK)

dress(a, "Envelope analysis alarms 62 hours before overall vibration does",
      "features normalised to healthy baseline (z-score)")
a.set_xlabel("operating hour"); a.set_ylabel("deviation from healthy (σ)")
a.legend(frameon=False, fontsize=9, loc="upper left")

# ================= PANEL 2: RMS is blind =================
a = ax[0, 1]
a.plot(df.hour, df["rms"].rolling(SMOOTH, min_periods=1).median(), color=BAD, lw=2)
a.axvline(DEFECT_ONSET, color=MUTED, ls=":", lw=1.2)
a.axvspan(DEFECT_ONSET, alarm_of("rms") or 300, color=BAD, alpha=.06)
a.text((DEFECT_ONSET + (alarm_of("rms") or 300)) / 2, df["rms"].max() * .55,
       "defect present\nRMS says nothing", ha="center", fontsize=9, color=BAD)
dress(a, "Why the handheld meter misses it", "overall RMS vibration, mm/s")
a.set_xlabel("operating hour"); a.set_ylabel("RMS")

# ================= PANEL 3: the kurtosis trap =================
a = ax[1, 0]
k = df["kurtosis"].rolling(SMOOTH, min_periods=1).median()
a.plot(df.hour, k, color=WARN, lw=2)
a.axhline(3.0, color=MUTED, ls="--", lw=1, alpha=.7)
a.text(4, 3.06, "Gaussian = 3.0", fontsize=8, color=MUTED)
a.axvline(DEFECT_ONSET, color=MUTED, ls=":", lw=1.2)
a.axvspan(275, 300, color=BAD, alpha=.10)
a.text(287, k.max() * .35, "spalling:\nimpulses smear,\nkurtosis falls back\nwhile the bearing dies",
       ha="center", fontsize=8, color=BAD)
dress(a, "The kurtosis trap", "a kurtosis-only alarm can un-alarm itself before failure")
a.set_xlabel("operating hour"); a.set_ylabel("kurtosis")

# ================= PANEL 4: envelope spectra =================
a = ax[1, 1]
bpfo, fs = spec["bpfo_hz"], spec["fs_hz"]
for h, c, lab in [(50, GOOD, "h50 healthy"), (250, BAD, "h250 developed defect")]:
    f_, s_ = envelope_spectrum(raw[str(h)], fs)
    m = f_ < 550
    a.plot(f_[m], s_[m], color=c, lw=1.3, alpha=.9, label=lab)
for k_ in range(1, 5):
    a.axvline(k_ * bpfo, color=MUTED, ls=":", lw=.9, alpha=.6)
    a.text(k_ * bpfo, a.get_ylim()[1] * .92, f"{k_}×", fontsize=7,
           color=MUTED, ha="center")
a.text(0.98, 0.60, f"BPFO = {bpfo:.1f} Hz\ncomputed from bearing geometry",
       transform=a.transAxes, ha="right", fontsize=8, color=INK,
       bbox=dict(boxstyle="round,pad=0.4", fc="#f4f4f2", ec="#ddd"))
dress(a, "Envelope spectrum: the defect announces itself at BPFO",
      "peaks at BPFO and its harmonics, not at the resonance")
a.set_xlabel("frequency (Hz)"); a.set_ylabel("envelope amplitude")
a.legend(frameon=False, fontsize=9)

plt.tight_layout()
fig.savefig(DOCS / "diagnosis.png", dpi=145, bbox_inches="tight", facecolor="white")
print(f"wrote {DOCS/'diagnosis.png'}")
