# pyrunmcmcbtadjust

`pyrunmcmcbtadjust` is the **Python** port of the **R** package [`runMCMCbtadjust`](https://CRAN.R-project.org/package=runMCMCbtadjust) (version 1.1.3), developed by Dr. Frédéric Gosselin (INRAE), usable for `PyMC` models sampled with `NumPyro`.

`runMCMC_btadjust()` runs Markov chains with NumPyro's NUTS (on CPU or GPU through JAX) in successive cycles. Between cycles, it adjusts burn-in and thinning, and it stops once convergence and effective sample size criteria are met or a limit on iterations or time is reached. The algorithm, its arguments, its printed messages and its output follow the R function.

## Installation

The package needs Python 3.10 or later. pip installs its dependencies (NumPy, SciPy, pandas, PyMC 5 or later, NumPyro and JAX):

```bash
pip install git+https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust
```

ArviZ is optional; `to_inference_data()` needs it:

```bash
pip install "pyrunmcmcbtadjust[arviz] @ git+https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust"
```

To change the code, clone the repository and install it in editable mode:

```bash
git clone https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust
```

```bash
pip install -e pyrunmcmcbtadjust
```

To run the chains on a GPU, install the CUDA build of JAX as its [installation guide](https://docs.jax.dev/en/latest/installation.html) describes. Nothing changes in the calls.

For float64 computations, as in R, enable JAX's 64-bit mode before building the model:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Example

The example of the R help page, with the same settings:

```python
import numpy as np
import pymc as pm
from pyrunmcmcbtadjust import runMCMC_btadjust

y1000 = np.random.default_rng(1).normal(600, 30, size=1000)
with pm.Model() as model:
    population_mean = pm.Uniform("population_mean", 0, 5000)
    population_sd = pm.Uniform("population_sd", 0, 100)
    pm.Deterministic("population_variance", population_sd ** 2)
    pm.Normal("mass", population_mean, population_sd, observed=y1000)

fit = runMCMC_btadjust(model = model,
                       Nchains = 3,
                       params = ["population_mean", "population_sd", "population_variance"],
                       niter_min = 1000, 
                       niter_max = 300000, 
                       nburnin_min = 100,
                       nburnin_max = 200000,
                       thin_min = 1,
                       thin_max = 1000, 
                       neff_min = 1000, 
                       conv_max = 1.05,
                       control = {"print.diagnostics": True, "neff.method": "Coda"})

fit.attributes["final.params"]["converged"]     # attributes(fit)$final.params$converged
fit[0]                                           # first chain, a pandas DataFrame
fit.as_matrix()                                  # as.matrix(fit)
fit.to_inference_data()                          # for az.summary, az.plot_trace...
```

## From R to Python

- **Arguments**: they keep their R names with dots replaced by underscores, because Python names cannot contain dots: `params.conv` becomes `params_conv` and `control.MCMC` becomes `control_MCMC`.
- **Settings in `control`**: the keys keep their R names (`"time.max"`, `"neff.method"`, `"conv.thorough.check"`...), so R control lists can be copied as dictionaries. The underscore forms (`"time_max"`) are accepted too. All R components are there with the same defaults. `thinmult.in.resetMV.temporary` and `innerprint` have no effect (they act on Nimble storage and rstan printing).
- **The model**: either `model`, a `pymc.Model`, or `code`, a function that builds the model from `data` and `constants`, like Nimble's `code`, `data` and `constants`. Data and constants are then summarized in the output, as in R.
- **Initial values**: `inits` is `None`, a function, or a list of `Nchains` dictionaries on the natural scale (keys are variable names). Free variables without an initial value start at PyMC's initial point, jittered if `control_MCMC["jitter"]`.
- **Parameter names**: elements are named as Nimble names them, 1-based and in column-major order (`beta[2]`, `B[1,1]`, `B[2,1]`...). In `params`, `params_conv` and `params_save` you can give a whole variable (`"beta"`) or a single element (`"beta[2]"`).
- **The sampler (`control_MCMC`)**: the Nimble-, JAGS- and greta-specific components (`confModel.expression.toadd`, `n.adapt`, `RNG.names`, `parallelize`, `APT`...) are replaced by NUTS settings named as in PyMC:
  - `"sampler"`: `"NUTS"` (default) or `"HMC"`.
  - `"warmup"`: number of adaptation iterations, default 1000, done once before the first cycle.
  - `"target_accept"`: default 0.8.
  - `"nuts_kwargs"`: other NumPyro kernel arguments (`max_tree_depth`, `dense_mass`...).
  - `"chain_method"`: `"vectorized"` (default, all chains on one device), `"parallel"` (one device per chain) or `"sequential"`.
  - `"jitter"`: jitter the initial values you did not give, default True.
  - `"WAIC"`, `"WAIC.Nsamples"`: online WAIC (WAIC, lppd, pWAIC) over `WAIC.Nsamples` extra values of every chain, returned in `final.params["WAIC"]`.
  - `include/monitor/save AllStochNodes` and `include/monitor/save ParentNodes`: as in R. A "stochastic node" is a free random variable.
  - `"extraCalculations"`: a function, called at the end with the dictionary of the local variables of `runMCMC_btadjust()`. Its value goes into `final.params["extraResults"]`.
- **Output**: an `mcmc_list`, a list with one pandas DataFrame per retained chain. Rows are labelled by iteration, as coda's `mcpar`. The R attributes are in `.attributes`: `"call.params"`, `"final.params"` (with `"divergences"` by chain added), `"final.diags"` and `"sessionInfo"`.
- **Diagnostics**: coda's `gelman.diag`, `effectiveSize`, `geweke.diag`, `heidel.diag` and `summary`, rstan's `monitor` (`n_eff`) and ggmcmc's `ggs_Rhat` are ported in `diagnostics.py`, so neither R nor these packages are needed.
- **`findMCMC_strong_corrs(mcmcList, corrMethod, minCorr, namesToRemove)`**: ported too, with `namesToRemove` as regular expressions.

## Differences with the original R function

- The warmup (NUTS adaptation) is done once before the first cycle and is not counted in `niter.tot`, as Nimble's `n.adapt`. `duration.MCMC.transient` includes it, as for greta.
- With `chain_method = "vectorized"`, removed fixed chains are still run on the device. Their values are replaced by those of the first retained chain, as in R, and they are not in the output.
- A diagnostic that is NaN (for example a constant parameter in `params_conv`) never meets a criterion. R stops with an error in that case.
- `params` of length one are not doubled (an R workaround for coda dropping dimensions).
- On the same chains, the port takes exactly R's decisions (see the tests), with one floating-point exception. R's `log` and `exp` sometimes differ from the C library's in the last bit, and the number of iterations of a cycle is rounded up with `ceiling()`. When that value falls right on an integer, a cycle can be one iteration longer or shorter than in R. The two runs then split their chains differently, but both are valid.

## Status

This is a development version (0.0.0.9000).

- Checked: the coda diagnostics against coda; the decisions of `runMCMC_btadjust()` against R's on 14 scenarios; small PyMC models with known answers on CPU, with PyMC 6.5.1, NumPyro 0.22.0 and JAX 0.9.2.
- Not checked yet: runs on a GPU, and the `"Stan"` effective sample size (the default `neff.method`) and the `"Gelman_new"` convergence diagnostic against rstan and ggmcmc.

## Tests

Run them from the repository's root folder, for example: `python tests/pymc_models.py`.

- `tests/diagnostics_vs_coda.py` compares the diagnostics with coda (needs Rscript with coda).
- `tests/btadjust_vs_R.py` runs R's `runMCMC_btadjust()` and this port on the same pre-generated chains, through a stand-in for Nimble and NumPyro. It checks that both take the same decisions: iterations, burn-in, thin and saved values (needs Rscript with runMCMCbtadjust, nimble and coda).
- `tests/pymc_models.py` fits small PyMC models with known answers (needs PyMC, NumPyro and JAX).

## Credits and licence

The algorithm and the R code are by Frédéric Gosselin (INRAE): runMCMCbtadjust, R package v. 1.1.3, [doi:10.32614/CRAN.package.runMCMCbtadjust](https://doi.org/10.32614/CRAN.package.runMCMCbtadjust), copyright INRAE, licence CeCILL-2.1. The Python port is by A. F. Rossignol and keeps the CeCILL-2.1 license.

Please report problems in the repository's [issues](https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust/issues).
