'''Write SYNTHETIC delayed-report trials into data/synthetic/.

Reference implementation of a research PROPOSAL. Every file written here is
simulated from known, arbitrary parameters, has SYNTHETIC in its name, and is
described by SYNTHETIC_metadata.json. No real (animal, human or neural) data.

Usage: python data/generate_synthetic.py [--n-per-delay 100] [--seed 0]
'''
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.toy_model.analytic import ToyParams, critical_delay  # noqa: E402
from src.toy_model.simulate import save_trials_csv, simulate_trials  # noqa: E402

OUT_DIR = ROOT / 'data' / 'synthetic'
DELAYS = list(range(1, 11))


def main(n_per_delay: int = 100, seed: int = 0, out_dir: Path = OUT_DIR) -> Path:
    params = ToyParams()
    trials = simulate_trials(params, DELAYS, n_per_delay, seed=seed)
    csv_path = save_trials_csv(trials, out_dir / 'SYNTHETIC_delayed_report_trials.csv')
    meta = {
        'label': 'SYNTHETIC - simulated from known parameters by the toy model; not real data',
        'generator': 'data/generate_synthetic.py (src.toy_model.simulate.simulate_trials)',
        'true_params': params.as_dict(),
        'critical_delay_T_star': critical_delay(params.kappa, params.sigma_p_sq, params.c_e),
        'delays': DELAYS,
        'n_per_delay': n_per_delay,
        'seed': seed,
        'n_trials': len(trials),
    }
    (out_dir / 'SYNTHETIC_metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'Wrote {len(trials)} SYNTHETIC trials to {csv_path}')
    return csv_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n-per-delay', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    main(args.n_per_delay, args.seed)
