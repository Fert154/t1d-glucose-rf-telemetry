import argparse
import os
import numpy as np
import pandas as pd

VISITS = ["Baseline", "3M", "6M", "9M", "12M", "15M", "18M", "21M", "24M", "27M", "30M", "33M", "36M"]
SESSION_LENGTH = 1014
SPIKE_MG_DL = 40.0
MAX_GAP_READINGS = 6

def read_visit(sheet):
    header = [str(h) for h in sheet.iloc[0].tolist()]
    start = next(i for i, h in enumerate(header) if "Time Start" in h) + 1
    values = sheet.iloc[1:, start:].apply(pd.to_numeric, errors="coerce")
    values = values.loc[:, values.notna().any()]
    patients = pd.to_numeric(sheet.iloc[1:, 0], errors="coerce")
    return patients.to_numpy(), values.to_numpy(float)

def remove_spikes(x):
    x = x.copy()
    jump = np.abs(np.diff(x)) > SPIKE_MG_DL
    spikes = np.r_[False, jump]
    x[spikes] = np.nan
    return x, spikes

def fill_short_gaps(x):
    s = pd.Series(x)
    isnan = s.isna().to_numpy()
    run_id = np.cumsum(np.r_[True, isnan[1:] != isnan[:-1]])
    run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    valid = np.flatnonzero(~isnan)
    if valid.size == 0:
        return x, np.zeros_like(isnan)
    inside = (np.arange(len(x)) > valid[0]) & (np.arange(len(x)) < valid[-1])
    fillable = isnan & inside & (run_len <= MAX_GAP_READINGS)
    filled = s.interpolate(method="linear", limit_area="inside").to_numpy()
    out = x.copy()
    out[fillable] = filled[fillable]
    return out, fillable

def build(raw_path):
    book = pd.read_excel(raw_path, sheet_name=None, header=None)
    rows, masks, info = [], [], []
    for visit in VISITS:
        if visit not in book:
            continue
        patients, values = read_visit(book[visit])
        for pid, raw in zip(patients, values):
            if np.isnan(pid) or not np.isfinite(raw).any():
                continue
            raw = raw[:SESSION_LENGTH]
            raw = np.r_[raw, np.full(SESSION_LENGTH - len(raw), np.nan)]
            despiked, spikes = remove_spikes(raw)
            series, interpolated = fill_short_gaps(despiked)
            rows.append([int(pid)] + series.tolist())
            masks.append([int(pid)] + interpolated.astype(int).tolist())
            info.append({
                "Patient": int(pid), "Visit": visit,
                "raw_readings": int(np.isfinite(raw).sum()),
                "spikes_removed": int(spikes[np.isfinite(raw)].sum()),
                "interpolated": int(interpolated.sum()),
                "missing_after_fill": int(np.isnan(series).sum()),
            })
    columns = ["Patient"] + [5 * k for k in range(SESSION_LENGTH)]
    return (pd.DataFrame(rows, columns=columns), pd.DataFrame(masks, columns=columns), pd.DataFrame(info))

def main():
    ap = argparse.ArgumentParser(description="Build the CGM session file from the original Fox et al. (2018) data.")
    ap.add_argument("raw", nargs="?", default="unprocessed_cgm_data.xlsx", help="original data file (default: unprocessed_cgm_data.xlsx)")
    ap.add_argument("--out", default="combined_data.xlsx")
    args = ap.parse_args()
    if not os.path.isabs(args.raw) and not os.path.exists(args.raw):
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.raw)
        if os.path.exists(here):
            args.raw = here
    if not os.path.isabs(args.out):
        args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    data, mask, info = build(args.raw)
    with pd.ExcelWriter(args.out) as w:
        data.to_excel(w, sheet_name="Combined Data", index=False)
        mask.to_excel(w, sheet_name="Interpolated", index=False)
        info.to_excel(w, sheet_name="Sessions", index=False)
    valid = data.iloc[:, 1:].notna().to_numpy()
    print(f"Patients: {data['Patient'].nunique()}  Sessions: {len(data)}")
    print(f"Valid readings: {valid.sum()}  ({valid.sum() / 288:.0f} patient-days)")
    print(f"Spikes removed (> {SPIKE_MG_DL:.0f} mg/dL from previous reading): {info['spikes_removed'].sum()}")
    print(f"Readings interpolated (gaps of up to {MAX_GAP_READINGS} readings): {info['interpolated'].sum()}")
    print(f"Readings left missing (longer gaps and short sessions): {info['missing_after_fill'].sum()}")
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
