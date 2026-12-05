# Benchmark data

The U-ESDT benchmark uses 17 fixed one-dimensional tasks from Supplementary Section S1.1 of the paper. Each task has 150 observations. The data seed is 2026. Algorithm seeds 42000–42029 vary the stochastic search with the input locations and observations held fixed.

## Frozen inputs

The [manifest](benchmarks/frozen_datasets/manifest.json) maps task IDs to NPZ files, sample counts, and SHA-256 digests of the three float64 arrays. The benchmark runner verifies these digests before fitting.

| Array | Meaning |
| --- | --- |
| `X` | One-dimensional input coordinates. The task definitions specify the physical or normalized coordinate. |
| `y_noisy` | Observations supplied to the search. |
| `y_true` | Scoring target at the same coordinates. It is an analytical target for synthetic tasks and a processed measurement for engineering tasks. |

The fit and scoring locations coincide. These experiments measure recovery and denoising on a fixed design.

## Synthetic tasks

Files `01.npz`–`15.npz` contain the 15 analytical tasks. Their equations, input intervals and noise settings are implemented in [datasets.py](benchmarks/datasets.py). The five historical IDs tagged Feynman I.15.3t, I.26.2, I.39.1, I.12.2 and I.12.4 correspond to the paper's Rational Sum, Scaled Sine, Thermal Linear, Positive Linear and Negative Linear targets. Feynman II.35.21 uses normalized magnetization. The Logistic Growth, Van der Pol and Lotka–Volterra tasks use one-dimensional right-hand-side slices. Exp-Relax uses sampled signal standard deviation divided by Gaussian noise standard deviation equal to 2.

## Engineering tasks

### NASA B0005 battery aging (`16.npz`)

Source: B. Saha and K. Goebel (2007), “Battery Data Set,” NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. See the [NASA repository and recommended citation](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) under “5. Batteries” and the [dataset catalog record](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets). This benchmark uses cell B0005.

The preparation code reads the per-cycle CSV export in filename order. It integrates the absolute load current over time by the trapezoidal rule and divides by 3,600 to obtain capacity in ampere-hours. It keeps the first 150 valid discharge capacities strictly between 0.3 and 5 Ah. The input is the retained cycle index, starting at 1, divided by 100. Both target arrays contain the measured capacity series.

`16.npz` contains the derived numerical series: 150 calculated discharge capacities and their normalized cycle coordinates. NASA's catalog leaves the source dataset's license field unspecified. The repository's MIT license applies to the software.

### BAM CMSX-6 C-82 creep (`17.npz`)

Source: Ávila Calderón, L. A., Schriever, S., Han, Y., Olbricht, J., Dolabella Portella, P., and Skrotzki, B. [BAM Reference Data: Creep of Single-Crystal Ni-Based Superalloy CMSX-6, version 2.1](https://doi.org/10.5281/zenodo.20132712). Source file `Vh5205_C-82-Creep.LIS`, MD5 `bbb56d8654cab3db76efed3b978a2c08`. Source data are licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The processed series keeps the first strain reading at each unique time, divides time and strain by 180 and 28.5 respectively, and interpolates onto 150 equally spaced coordinates. The interpolated strain is the scoring reference. The observations add Gaussian noise with standard deviation 0.005. Credit the original creators and identify these transformations if redistributing the derived data.

## Regeneration and checks

Use the verified frozen arrays for comparisons to the paper. In the validation environment, regeneration from the equations and local raw-data copies agreed to floating-point precision for the synthetic arrays, all NASA arrays, and the CMSX-6 coordinates and scoring target.

The current raw-data helper advances the random stream by one uniform input draw per synthetic task. Damped Oscillator uses equally spaced inputs, so reproducing the CMSX-6 noise requires skipping that task's uniform draw while retaining its Gaussian draw. Applying this correction brought the regenerated CMSX-6 observations within `7e-18` of the frozen array. The benchmark reads the frozen observations directly.
