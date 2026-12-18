"""CPU baselines: vectorized NumPy brute force (chunks of 10,000 cells, np.min over
facilities) and scipy.spatial.cKDTree. Reference distances for the GPU checks.

Owner: Ramzi · Reviewer: Rayan
Input: data/prepared/prepared_<grid>.npz (written by src/prepare.py).

The code lives in D1_health_access/cpu_baselines.py (written for D1). This
module loads it so that src/ code can import the baselines from one place,
e.g. `from src.baselines import kdtree_nearest`. Running this file runs the
same command line: python src/baselines.py --prepared data/prepared/prepared_1km.npz
"""

import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "D1_health_access" / "cpu_baselines.py"
_spec = importlib.util.spec_from_file_location("cpu_baselines", _PATH)
_module = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("cpu_baselines", _module)
_spec.loader.exec_module(_module)

brute_force_nearest = _module.brute_force_nearest
kdtree_nearest = _module.kdtree_nearest
best_time_seconds = _module.best_time_seconds
verify_nearest = _module.verify_nearest
population_within_km = _module.population_within_km
load_prepared = _module.load_prepared
run_random_smoke_test = _module.run_random_smoke_test
run_prepared = _module.run_prepared
main = _module.main

if __name__ == "__main__":
    main()
