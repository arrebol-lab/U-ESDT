# U-ESDT

Official Python implementation of the **Ultimate EML Symbolic Decomposition Transform** (U-ESDT), a method for recovering closed-form equations from one-dimensional signals.

> **Purely Discrete Symbolic Regression: EML Signal Decomposition via MCTS and Basin-Hopping**
>
> Dongtai Li and Jie Zhang. *IEEE Transactions on Evolutionary Computation*, 2026 ([DOI: 10.1109/TEVC.2026.3761813](https://doi.org/10.1109/TEVC.2026.3761813)).

U-ESDT searches expression trees built from the Exp-Minus-Log (EML) operator. Monte Carlo Tree Search selects the discrete tree structure, Basin-Hopping with L-BFGS-B fits the continuous parameters, and ridge regression estimates the affine output layer. The default search uses 32 objective evaluations per rollout and reserves 20% of the overall budget for final refinement. A Hann-window overlap-add interface fits local equations to time-varying signals.

## Installation

Use Python 3.9 or later. The core package depends on NumPy and SciPy.

```bash
git clone https://github.com/arrebol-lab/U-ESDT.git
cd U-ESDT
python -m pip install -e .
```

## Quick start

```python
import numpy as np
from uesdt import UESDTRegressor

rng = np.random.default_rng(2026)
x = rng.uniform(0.1, 0.9, 150)
y = (x + 0.5) / (1.0 + 0.5 * x) + rng.normal(0.0, 0.02, size=x.size)

model = UESDTRegressor(max_nfe=20000, max_depth=5, random_state=42000)
model.fit(x, y)
predictions = model.predict(x)
print(model.expression_)
print(model.complexity_, model.observed_nfe_)
```

`UESDTRegressor` accepts a one-dimensional input array or an `(n_samples, 1)` array. The fitted estimator exposes the expression, tree complexity and number of objective evaluations. The functional interface is available as `uesdt.fit`.

Run the [stationary example](examples/quickstart_feynman.py) or the [chirp example](examples/nonstationary_ola.py) from the repository root.

```bash
python examples/quickstart_feynman.py
python examples/nonstationary_ola.py
```

For a time-varying signal, pass sorted sample coordinates and observations to `UESDTOverlapAdd(...).fit_predict(x, y)` or call `uesdt.fit_overlap_add`. Each window receives its own evaluation budget. The estimator exposes the fitted local expressions in `expressions_`.

## Paper benchmark

The runner covers the U-ESDT method in the paper's six-method comparison. It trains on each task's frozen observations and scores the fit against the reference target at the same input coordinates. The [reference CSV](benchmarks/paper_reference_uesdt.csv) contains the paper's U-ESDT task summaries. [DATA.md](DATA.md) describes the 15 synthetic tasks, NASA B0005 and BAM CMSX-6 C-82, including provenance and preprocessing.

Install the benchmark dependencies and run a short check.

```bash
python -m pip install -e ".[benchmark]"
python benchmarks/run_benchmark.py --smoke --nfe 2000 \
  --output benchmarks/results/smoke.csv
```

Run all 17 tasks and 30 seeds per task, using 20,000 objective evaluations per fit. Use a fresh output filename for an independent run. The runner resumes when the chosen CSV already exists.

```bash
python benchmarks/run_benchmark.py --runs 30 --nfe 20000 \
  --output benchmarks/results/uesdt_paper_protocol.csv
python benchmarks/analyze.py --input benchmarks/results/uesdt_paper_protocol.csv
```

All 510 release-candidate fits passed the input, seed, budget and metric checks on arm64 macOS. Across the 17 tasks, the median absolute relative difference in task-mean NRMSE versus the paper's Linux runs was **1.91%**. The largest difference was **+21.20%** for Blackbody. Fitted expressions and predictions can vary across platforms. [BENCHMARK_VALIDATION.md](BENCHMARK_VALIDATION.md) records the tested environment, aggregate comparisons and same-machine checks against the frozen engine.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The tests cover deterministic seeded fits, the evaluation budget, prediction through the estimator, overlap-add coverage and frozen-data integrity.

## Citation

[CITATION.cff](CITATION.cff) contains citation metadata for the software and article.

```bibtex
@ARTICLE{li2026uesdt,
  author={Li, Dongtai and Zhang, Jie},
  journal={IEEE Transactions on Evolutionary Computation}, 
  title={Purely Discrete Symbolic Regression: EML Signal Decomposition via MCTS and Basin-Hopping}, 
  year={2026},
  doi={10.1109/TEVC.2026.3761813}
}
```

## License

The software is distributed under the [MIT License](LICENSE). See [DATA.md](DATA.md) for third-party data sources and applicable terms.
