"""
Anomaly detection and the only number that matters: LEAD TIME.

--------------------------------------------------------------------
The framing
--------------------------------------------------------------------
A predictive maintenance model is not judged on accuracy. Accuracy is
trivially gamed: a bearing is healthy most of its life, so "always say
healthy" scores 90%+ and is worthless.

The question a maintenance planner actually asks is:

    "How many operating hours of warning do I get?"

Lead time is what buys you a planned shutdown instead of an unplanned
one. A detector that fires 3 hours before failure is a very expensive
way of telling you what the noise already told you.

--------------------------------------------------------------------
Method
--------------------------------------------------------------------
Unsupervised, one-class, trained ONLY on the healthy window.

This matters. You almost never have labelled failure data - if you did,
the machine already broke, which is the thing you were hired to prevent.
What you always have is a stretch of the machine running fine.

    1. Fit on hours 0-120 (known-good baseline)
    2. Robust threshold: median + k * MAD   (not mean + k*sigma - a single
       spike would inflate sigma and desensitise the alarm)
    3. Require N consecutive exceedances before alarming (debounce).
       One noisy snapshot is not a fault. Nuisance alarms are how
       condition monitoring programmes get switched off.
    4. Report lead time against ground-truth defect onset.

Isolation Forest is included as a multivariate cross-check, but the
physics-informed feature beats it, and the README says so.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

BASELINE_END = 120        # hours of known-good data to learn from
DEFECT_ONSET = 150        # ground truth
FAILURE_HOUR = 300
K_MAD = 6.0               # threshold: median + K * MAD
DEBOUNCE = 3              # consecutive exceedances required to alarm
SMOOTH = 5                # rolling-median window (hours)

# Why smooth at all:
# A single snapshot is one second of vibration from a machine whose load,
# temperature and speed all wander. Condition monitoring TRENDS a feature;
# it does not alarm on one reading. Ratio features (bpfo_snr) are noisier
# than raw moments (kurtosis) because they divide one noisy number by
# another, so they benefit most - but the SAME smoothing is applied to
# every feature, or the comparison would be rigged.


def mad(x):
    """Median absolute deviation, scaled to be comparable to a std dev."""
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def first_alarm(series, thresh, debounce=DEBOUNCE):
    """Index of the first sustained threshold crossing."""
    over = series > thresh
    run = 0
    for i, v in enumerate(over):
        run = run + 1 if v else 0
        if run >= debounce:
            return i - debounce + 1
    return None


def evaluate(df, feature):
    df = df.copy()
    df[feature] = df[feature].rolling(SMOOTH, min_periods=1, center=False).median()
    base = df.loc[df.hour < BASELINE_END, feature].values
    thresh = np.median(base) + K_MAD * mad(base)
    idx = first_alarm(df[feature].values, thresh)

    if idx is None:
        return {"feature": feature, "threshold": thresh, "alarm_hour": None,
                "lead_time_h": 0, "detected": False, "false_alarm": False}

    hour = int(df.hour.iloc[idx])
    return {
        "feature": feature,
        "threshold": thresh,
        "alarm_hour": hour,
        "lead_time_h": FAILURE_HOUR - hour,
        "detected": True,
        # Fired during the known-healthy window = false alarm.
        "false_alarm": hour < DEFECT_ONSET,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root / "data" / "features.csv").sort_values("hour").reset_index(drop=True)

    print("=" * 74)
    print("  BEARING CONDITION MONITORING - DETECTION LEAD TIME")
    print("=" * 74)
    print(f"  Baseline window : hours 0-{BASELINE_END} (fit on healthy data only)")
    print(f"  Defect onset    : hour {DEFECT_ONSET} (ground truth)")
    print(f"  Failure         : hour {FAILURE_HOUR}")
    print(f"  Threshold       : median + {K_MAD} x MAD, {DEBOUNCE} consecutive exceedances")
    print()

    features = ["rms", "peak", "kurtosis", "crest_factor", "bpfo_snr", "bpfo_harmonic_sum"]
    results = [evaluate(df, f) for f in features]

    # ---------- Isolation Forest (multivariate cross-check) ----------
    cols = ["rms", "kurtosis", "crest_factor", "shape_factor", "bpfo_snr"]
    scaler = StandardScaler().fit(df.loc[df.hour < BASELINE_END, cols])
    iso = IsolationForest(contamination=0.02, random_state=42, n_estimators=300)
    iso.fit(scaler.transform(df.loc[df.hour < BASELINE_END, cols]))

    score = -iso.score_samples(scaler.transform(df[cols]))   # higher = more anomalous
    score = pd.Series(score).rolling(SMOOTH, min_periods=1).median().values
    base_score = score[df.hour < BASELINE_END]
    iso_thresh = np.median(base_score) + K_MAD * mad(base_score)
    idx = first_alarm(score, iso_thresh)
    if idx is not None:
        h = int(df.hour.iloc[idx])
        results.append({"feature": "IsolationForest", "threshold": iso_thresh,
                        "alarm_hour": h, "lead_time_h": FAILURE_HOUR - h,
                        "detected": True, "false_alarm": h < DEFECT_ONSET})
    else:
        results.append({"feature": "IsolationForest", "threshold": iso_thresh,
                        "alarm_hour": None, "lead_time_h": 0,
                        "detected": False, "false_alarm": False})

    res = pd.DataFrame(results).sort_values("lead_time_h", ascending=False)

    print(f"  {'FEATURE':<22}{'ALARM @':>10}{'LEAD TIME':>12}{'FALSE ALARM':>14}")
    print("  " + "-" * 58)
    for _, r in res.iterrows():
        alarm = f"h{r.alarm_hour}" if r.detected else "NEVER"
        lead = f"{int(r.lead_time_h)} h" if r.detected else "-"
        fa = "YES" if r.false_alarm else ("no" if r.detected else "-")
        print(f"  {r.feature:<22}{alarm:>10}{lead:>12}{fa:>14}")

    valid = res[(res.detected) & (~res.false_alarm)]
    best = valid.iloc[0]
    rms = res[res.feature == "rms"].iloc[0]

    print()
    print("=" * 74)
    print(f"  BEST: {best.feature} alarms at hour {best.alarm_hour} "
          f"-> {int(best.lead_time_h)} operating hours of warning")
    if rms.detected:
        gain = int(best.lead_time_h - rms.lead_time_h)
        print(f"  RMS (what a handheld meter reads) alarms at hour {rms.alarm_hour}.")
        print(f"  The physics-informed feature buys {gain} extra hours.")
    else:
        print("  RMS never alarms at all before failure.")
    print("=" * 74)
    print()
    print("  That gap is the product. It is the difference between scheduling")
    print("  a bearing change and explaining an unplanned outage.")

    res.to_csv(root / "data" / "detection_results.csv", index=False)
    df["iso_score"] = score
    df.to_csv(root / "data" / "features_scored.csv", index=False)


if __name__ == "__main__":
    main()
