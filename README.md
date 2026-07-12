# Predictive Maintenance: Bearing Fault Detection

**Detects an incipient bearing defect 83 operating hours before failure. Overall vibration (what a handheld meter reads) doesn't alarm until hour 279, with 21 hours left.**

That 62-hour gap is the entire product. It's the difference between scheduling a bearing change and explaining an unplanned outage.

> **Status:** Demo build. Synthetic data, physics-based generator, fully reproducible.

![diagnosis](docs/diagnosis.png)

---

## The problem with most "predictive maintenance with ML" projects

They load a sensor CSV, throw it at Isolation Forest, report 94% accuracy, and stop.

That number is meaningless. A bearing is healthy for most of its life, so a model that always predicts "healthy" scores above 90% and is worth nothing. **Accuracy is the wrong metric.** The only question a maintenance planner asks is:

> *How many operating hours of warning do I get?*

Everything in this repo is built around that one number.

---

## What's actually being detected

A bearing defect isn't "the vibration gets bigger." It has a **specific signature**, and the detector keys on the signature, not the amplitude.

When a rolling element strikes a defect on the outer race, it excites a high-frequency structural resonance (~3.2 kHz here), which rings down. Those strikes recur at the **Ball Pass Frequency, Outer race** — computed from the bearing's physical geometry:

```
BPFO = (n/2) · fr · (1 − (d/D)·cos φ)     →  106.1 Hz
```

for a 9-ball bearing, 8mm balls, 39mm pitch diameter, at 1780 rpm.

So the fault produces **impulses at 106 Hz that ring a 3.2 kHz resonance.** A plain FFT shows you energy at 3.2 kHz and tells you nothing useful. The diagnostic information is in the *envelope* — the amplitude modulation of that resonance.

**Envelope analysis** (standard practice, ISO 13373):

1. Band-pass around the resonance → isolate the ringing
2. Hilbert transform → extract the envelope
3. FFT the envelope → the modulation spectrum
4. Read the amplitude at BPFO and its harmonics

That is a **physics-informed feature**. It answers *"is there energy at the frequency this specific bearing geometry would fail at"* — not *"does this look statistically weird."* It won't fire for imbalance, misalignment, looseness, or a bad coupling. Bottom-right panel above: at hour 50 the envelope spectrum is flat; at hour 250 there are clean peaks at BPFO and every harmonic.

**Specificity is what separates an alert someone acts on from one they learn to ignore.**

---

## Results

Trained **only on hours 0–120** (known-good baseline). Unsupervised, one-class — because if you had labelled failure data, the machine already broke, which was the thing you were hired to prevent.

Threshold: `median + 6·MAD`, with 3 consecutive exceedances required (one noisy snapshot is not a fault; nuisance alarms are how condition-monitoring programmes get switched off).

| Feature | Alarms at | Lead time | False alarm |
|---|---|---|---|
| **bpfo_harmonic_sum** | h217 | **83 h** | no |
| crest_factor | h222 | 78 h | no |
| kurtosis | h222 | 78 h | no |
| bpfo_snr | h226 | 74 h | no |
| IsolationForest | h226 | 74 h | no |
| peak | h241 | 59 h | no |
| **rms** | h279 | **21 h** | no |

Defect onset: hour 150. Failure: hour 300.

**Honest reading of this table:** kurtosis is close behind at 78 hours, and a simpler pipeline that only computed kurtosis would be *nearly* as good on lead time. The envelope feature's real advantage isn't the extra 5 hours — it's that it is **specific to this failure mode**. Kurtosis fires for any impulsive event. BPFO fires for a bearing outer-race defect. When your alarm goes off at 3am, that distinction is what determines whether anyone believes it.

Isolation Forest is included as a multivariate cross-check. It works, and it loses to a single well-chosen physics feature. That's the point.

---

## The kurtosis trap

Bottom-left panel. Kurtosis measures spikiness — Gaussian noise sits at 3.0, and impulses push it up. It's a great early indicator.

Then the defect spalls. The damage spreads, impulses smear into each other, and **kurtosis falls back toward 3.0 while the bearing is at its worst.** RMS is through the roof, kurtosis looks fine.

A kurtosis-only alarm can **un-alarm itself right before failure.** This is well documented and it is a real trap. It's why the pipeline trends multiple features and why RMS still earns its place as a late-stage confirmation.

---

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py    # synthetic run-to-failure, 300 hours
python src/features.py         # time-domain + envelope features
python src/detect.py           # lead-time comparison
python src/plot.py             # the figure above
```

Deterministic. `seed=42`. You will get the same numbers.

---

## Repo layout

```
src/
  generate_data.py   Physics-based synthetic bearing degradation
  features.py        RMS, kurtosis, crest factor + envelope analysis at BPFO
  detect.py          One-class detection, MAD thresholds, lead-time evaluation
  plot.py            Diagnostic figure
data/                Generated (gitignored except spec)
docs/diagnosis.png
```

## About the data

**It's synthetic, and the repo says so plainly.** The generator models the actual physics: shaft harmonics, broadband noise, load-driven amplitude drift, resonance ring-down, rolling-element slip (~1.2% jitter, because bearings aren't metronomes), and progressive smearing during spalling.

Real run-to-failure datasets exist — NASA IMS, Case Western, FEMTO — and the same pipeline runs on them unchanged. Synthetic data is used here because **it comes with ground truth**: I know exactly which hour the defect began, so lead time is measurable rather than estimated. You cannot honestly evaluate lead time without knowing when the fault actually started.

---

## Why I built this

I spent a year as an operations engineer doing API 653 inspection on tanks and piping at a fuel terminal, and before that ran a production line at P&G. I've done the maintenance planning that this kind of alert feeds into.

The thing I've seen kill condition-monitoring programmes isn't bad algorithms. It's alerts nobody trusts. A model that fires often and vaguely gets ignored within a month. A model that says *"outer race defect, 80 hours, here's the BPFO spectrum"* gets a work order.

---

**Hinata Kashif** · [LinkedIn](https://www.linkedin.com/in/hinata-kashif) · hinatakashif05@gmail.com
