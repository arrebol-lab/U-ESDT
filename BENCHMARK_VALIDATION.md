# U-ESDT benchmark validation

On 2026-12-05 the release candidate completed all 510 U-ESDT fits from the paper's 17-task protocol on arm64 macOS. This check covers the U-ESDT method in the six-method benchmark. See [benchmark data](DATA.md) for provenance and preparation.

## Configuration and checks

- Python 3.12.13, NumPy 2.4.4, SciPy 1.17.1 and pandas 3.0.2. BLAS and OpenMP thread limits were set to 1.
- The run used 30 seeds per task, 42000–42029, the 17 original frozen inputs and 20,000 objective evaluations per fit. The 1,000-NFE warm-up was excluded.
- All 510 task–seed keys were unique and matched the accepted R3 U-ESDT records. Each fit succeeded, used exactly 20,000 NFE and produced finite predictions. Array digests matched the paper run records. R², MSE and NRMSE were independently recalculated from the predictions and verified.
- The paper reference is the U-ESDT subset of the R3 results table with SHA-256 `131bc6cd4275d1ea512659e05914542fe3950fa7a5c4b0ee6483b1af6c187cb9`. The tested `uesdt/python_engine.py` has SHA-256 `0a1d18715375207e193f34be3d733ec93107b8f8e2c5ef09237bc9bdb9ff8308`.

## Comparison to the paper's Linux runs

| Check | Result |
| --- | --- |
| Median across the 17 task-mean NRMSE values | 0.010578 locally and 0.010292 in the paper |
| Median absolute relative difference in task-mean NRMSE | 1.91% |
| Task-mean NRMSE within 10% and 20% of reference | 14/17 and 16/17, respectively |
| Largest relative difference | Blackbody, 0.003466 → 0.004201 (+21.20%) |
| Other differences above 10% | Exp-Relax (High Noise) −12.36% and Rational Poly +12.36% |
| Identical stored prediction vectors across platforms | 0/510 |
| Total local wall time for the 510 measured fits | 529.64 seconds |

For the three tasks with the largest mean NRMSE differences, the original frozen Python engine was also run locally at the full budget using seed 42000 and the seed with the largest per-run relative NRMSE difference on that task. In all six cases the frozen and release engines on the same machine produced identical prediction arrays, expressions, model sizes and NFE counts. The cross-platform comparison supports task-level numerical replication, with the differences above, and the same-machine checks establish exact engine parity for the sampled runs.

## Rerun

```bash
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 python benchmarks/run_benchmark.py --runs 30 --nfe 20000 \
  --output benchmarks/results/validation/rerun.csv
python benchmarks/analyze.py --input benchmarks/results/validation/rerun.csv
```
