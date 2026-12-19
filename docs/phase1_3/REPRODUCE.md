# Reproduction on the development branch

Use the repository root, pinned requirements and Python 3.11.18. Linux CPU was used, with NumPy 2.2.6, Numba 0.61.2, SciPy 1.15.3 and PyTorch 2.8.0+cpu. Keep raw data and private trusted checkpoints in ignored data/. Do not load untrusted pickle files. The downloader checks the official archive and the offline audit rechecks it and the full source manifest. Use a fresh checkout for retraining. The branch includes compact models so no re-fit is needed to inspect events.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/matplotlib"
python -m sentinel.download
python -m pytest -q
python scripts/run_phase1_3.py offline-audit
python scripts/run_phase1_3.py smoke
python scripts/run_phase1_3.py gate-only
python scripts/run_phase1_3.py train
python scripts/run_phase1_3.py resume
python scripts/run_phase1_3.py evaluate
python scripts/run_phase1_3.py replay
python scripts/run_phase1_3.py timing
python scripts/run_phase1_3.py regenerate
sha256sum -c results/phase1_3/baseline.sha256 --quiet
```

The first epoch was intentionally stopped at an atomic boundary for the restart test. Resume restores model, normalization, optimizer, sampler permutation and RNG before the next epoch. The cosine schedule is a function of completed epoch. This directory contains a single seed by design. The gate track and fit can run in parallel after smoke. The software fixed filter uses signed PCM16 input promoted by six bits, signed 24-bit state with 21 fractional bits, and arithmetic right shift of negative two's-complement values. Numba widens intermediate arithmetic to signed 64 bits before saturation to [−8388608,8388607]. The shift rounds toward negative infinity, giving a positive bias in the subtraction. Vectors retain integer input and state for impulses, both polarities, DC, alternating full-scale steps and decay into silence. There is no hardware implementation.
