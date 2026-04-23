"""
inference.py — Run the trained cardiac model on live sensor data.

Usage:
    1. Make sure cardiac_model.pkl (from notebook Section 7) is in the same folder.
    2. Make sure sampledata.txt is in the same folder.
    3. Run:  python3 inference.py
"""

import re
import pickle
import numpy as np
import pandas as pd
from collections import deque


# ── CardiacMonitor class (same as notebook Section 8) ─────────────────────
class CardiacMonitor:
    WINDOW = 10

    def __init__(self, model, encoder, features):
        self.model    = model
        self.encoder  = encoder
        self.features = features
        self.hr_buffer   = deque(maxlen=self.WINDOW)
        self.temp_buffer = deque(maxlen=self.WINDOW)

    def _slope(self, values):
        arr = np.array(values, dtype=float)
        if len(arr) < 2:
            return 0.0
        x = np.arange(len(arr))
        return round(float(np.polyfit(x, arr, 1)[0]), 4)

    def _pearson(self, hr_vals, temp_vals):
        ha = np.array(hr_vals, dtype=float)
        ta = np.array(temp_vals, dtype=float)
        if ha.std() == 0 or ta.std() == 0:
            return 0.0
        return round(float(np.corrcoef(ha, ta)[0, 1]), 4)

    def predict(self, hr, temp):
        self.hr_buffer.append(hr)
        self.temp_buffer.append(temp)
        hl, tl = list(self.hr_buffer), list(self.temp_buffer)

        hrv             = round(float(np.std(hl)), 4) if len(hl) > 1 else 0.0
        hr_trend        = self._slope(hl)
        temp_trend      = self._slope(tl)
        hr_rolling_mean = round(float(np.mean(hl)), 4)
        bpm_temp_corr   = self._pearson(hl, tl)

        fv = pd.DataFrame([{
            'hr': hr, 'temp': temp, 'hrv': hrv,
            'hr_trend': hr_trend, 'temp_trend': temp_trend,
            'hr_rolling_mean': hr_rolling_mean,
            'bpm_temp_corr': bpm_temp_corr,
        }])[self.features]

        pred_enc   = self.model.predict(fv)[0]
        pred_label = self.encoder.inverse_transform([pred_enc])[0]
        confidence = round(self.model.predict_proba(fv)[0].max() * 100, 1)

        return {
            'hr': hr, 'temp': temp,
            'prediction': pred_label,
            'confidence': confidence,
        }


# ── 1. Load the saved model ───────────────────────────────────────────────
print("Loading cardiac_model.pkl...")
with open('cardiac_model.pkl', 'rb') as f:
    bundle = pickle.load(f)

model    = bundle['model']
encoder  = bundle['encoder']
features = bundle['features']
print(f"✅ Model loaded. Classes: {list(encoder.classes_)}")


# ── 2. Parse sampledata.txt ───────────────────────────────────────────────
print("\nReading sampledata.txt...")
with open('sampledata.txt') as f:
    lines = f.read().strip().splitlines()

readings = []
for line in lines:
    m = re.match(r"BPM:\s*(\d+)\s*\|\s*Temp:\s*([\d.]+)", line)
    if m:
        readings.append((int(m.group(1)), float(m.group(2))))

print(f"✅ Parsed {len(readings)} sensor readings")


# ── 3. Run live inference ─────────────────────────────────────────────────
print("\nRunning live inference...\n")
monitor = CardiacMonitor(model, encoder, features)

print(f"{'#':>5}  {'HR':>4}  {'Temp':>6}  {'Prediction':>13}  {'Conf':>6}")
print("─" * 45)

all_results = []
for i, (hr, temp) in enumerate(readings, start=1):
    r = monitor.predict(hr, temp)
    all_results.append(r)
    # Print every 50th reading so the console isn't flooded
    if i <= 20 or i % 50 == 0:
        icon = "🟢" if r['prediction'] == 'Normal' else "🔴"
        print(f"{i:>5}  {hr:>4}  {temp:>6.2f}  {icon} {r['prediction']:>11}  {r['confidence']:>5.1f}%")


# ── 4. Summary ────────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("  SUMMARY")
print("=" * 50)
df = pd.DataFrame(all_results)
print(f"Total readings: {len(df)}")
print("\nPrediction distribution:")
for lbl, cnt in df['prediction'].value_counts().items():
    pct = cnt / len(df) * 100
    print(f"  {lbl:15s}  {cnt:5d} ({pct:5.1f}%)")

df.to_csv('live_predictions.csv', index=False)
print(f"\n✅ All {len(df)} predictions saved to live_predictions.csv")
