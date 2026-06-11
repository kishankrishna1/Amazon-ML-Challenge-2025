"""
05_predict_local.py
===================
Amazon ML Challenge 2025 — Smart Product Pricing
Run this script on YOUR LOCAL MACHINE after downloading
the prediction arrays from Google Colab/Drive.

WHAT IT DOES:
  1. Loads the three test prediction arrays from Colab
  2. Ensembles them (equal-weight average on log scale)
  3. Converts from log1p scale to actual price
  4. Clips to [0.01, 3000.0] (hard constraint from EDA)
  5. Validates and saves the final submission CSV

PREREQUISITES (download from Google Drive):
  - outputs/test_preds_lgbm.npy
  - outputs/test_preds_xgb.npy
  - outputs/test_preds_cat.npy
  - dataset/test.csv            (already on your machine)

DIRECTORY LAYOUT EXPECTED (relative to this script):
  smart_pricing/
  ├── dataset/
  │   └── test.csv
  ├── outputs/
  │   ├── test_preds_lgbm.npy   ← downloaded from Drive
  │   ├── test_preds_xgb.npy    ← downloaded from Drive
  │   └── test_preds_cat.npy    ← downloaded from Drive
  └── 05_predict_local.py       ← THIS SCRIPT

USAGE:
  cd "d:/Coding/Artificial Intelligence/00_Hackathons/1.Amazon_ML_Challenge_2025"
  python 05_predict_local.py

  # Or specify a custom base directory:
  python 05_predict_local.py --base_dir /path/to/smart_pricing

OUTPUT:
  outputs/test_out.csv  — submit this file!
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd


# ─── Argument Parsing ────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Generate final submission CSV from Colab prediction arrays.'
    )
    parser.add_argument(
        '--base_dir',
        type=str,
        default=os.path.dirname(os.path.abspath(__file__)),
        help='Project root directory (default: directory of this script).'
    )
    return parser.parse_args()


# ─── SMAPE (for validation printout) ─────────────────────────────────────────

def smape_price(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """SMAPE on the raw price scale (not log). Returns float in [0, 200]."""
    y_pred_c = np.clip(y_pred, 0.01, 3000.0)
    denom = (np.abs(y_true) + np.abs(y_pred_c)) / 2.0
    safe  = np.where(denom < 1e-8, 1e-8, denom)
    return float(np.mean(np.abs(y_true - y_pred_c) / safe) * 100)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    BASE = args.base_dir

    print('=' * 60)
    print('  05 — Generate Final Predictions')
    print('  Amazon ML Challenge 2025')
    print('=' * 60)
    print(f'\n  Base directory : {BASE}')

    # ── 1. Verify required files ──────────────────────────────────────────────
    required = {
        'LGBM predictions' : os.path.join(BASE, 'outputs', 'test_preds_lgbm.npy'),
        'XGB predictions'  : os.path.join(BASE, 'outputs', 'test_preds_xgb.npy'),
        'CAT predictions'  : os.path.join(BASE, 'outputs', 'test_preds_cat.npy'),
        'test.csv'         : os.path.join(BASE, 'dataset',  'test.csv'),
    }

    print('\n[1/5] Checking required files ...')
    all_ok = True
    for label, path in required.items():
        exists = os.path.exists(path)
        size   = os.path.getsize(path) / 1e6 if exists else 0
        status = f'✅ ({size:.1f} MB)' if exists else '❌ MISSING'
        print(f'       {status}  {label}')
        if not exists:
            all_ok = False

    if not all_ok:
        print('\n  ❌ One or more required files are missing.')
        print('     Download from Drive: outputs/test_preds_*.npy')
        print('     Then re-run this script.')
        sys.exit(1)

    # ── 2. Load prediction arrays ─────────────────────────────────────────────
    print('\n[2/5] Loading prediction arrays ...')
    test_lgbm = np.load(required['LGBM predictions'])
    test_xgb  = np.load(required['XGB predictions'])
    test_cat  = np.load(required['CAT predictions'])

    print(f'       LGBM: {test_lgbm.shape}  min={test_lgbm.min():.4f}  max={test_lgbm.max():.4f}')
    print(f'       XGB:  {test_xgb.shape}   min={test_xgb.min():.4f}   max={test_xgb.max():.4f}')
    print(f'       CAT:  {test_cat.shape}   min={test_cat.min():.4f}   max={test_cat.max():.4f}')

    # ── 3. Ensemble & convert from log1p scale ────────────────────────────────
    print('\n[3/5] Ensembling (equal-weight average on log scale) ...')
    test_log   = (test_lgbm + test_xgb + test_cat) / 3.0       # ensemble on log scale
    test_price = np.expm1(test_log)                              # back to price scale
    test_price = np.clip(test_price, 0.01, 3000.0)              # EDA-derived hard constraint

    print(f'       Log ensemble:  min={test_log.min():.4f}   max={test_log.max():.4f}')
    print(f'       Price output:  min={test_price.min():.2f}  max={test_price.max():.2f}  '
          f'mean={test_price.mean():.2f}  median={np.median(test_price):.2f}')

    # ── 4. Load test IDs & build submission ──────────────────────────────────
    print('\n[4/5] Building submission dataframe ...')
    test_df = pd.read_csv(required['test.csv'])

    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price'    : test_price.astype(np.float32),
    })

    # ── 5. Validate & save ────────────────────────────────────────────────────
    print('\n[5/5] Running validation checks ...')
    assert len(submission) == 75000,                   f'❌ Wrong row count: {len(submission)}'
    assert (submission['price'] > 0).all(),            '❌ Non-positive prices found!'
    assert submission['sample_id'].nunique() == 75000, '❌ Duplicate sample_ids!'
    assert not submission.isnull().any().any(),        '❌ NaN values in output!'
    print('       ✅ row count   == 75,000')
    print('       ✅ all prices  >  0')
    print('       ✅ sample_ids  unique')
    print('       ✅ no NaN values')

    out_path = os.path.join(BASE, 'outputs', 'test_out.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    submission.to_csv(out_path, index=False)

    print(f'\n{"=" * 60}')
    print(f'  ✅ DONE!  Submission saved →  {out_path}')
    print(f'{"=" * 60}')
    print('\nFirst 10 rows:')
    print(submission.head(10).to_string(index=False))
    print('\nPrice distribution:')
    print(submission['price'].describe().to_string())
    print('\n💡 Submit outputs/test_out.csv to the competition portal.')


if __name__ == '__main__':
    main()
