# pyrunmcmcbtadjust

`pyrunmcmcbtadjust` is the Python port of the R package [`runMCMCbtadjust`](https://CRAN.R-project.org/package=runMCMCbtadjust) (v. 1.1.3), developed by Dr. Frédéric Gosselin (INRAE). It drives any MCMC sampler written as a sampler object, and comes with one for `PyMC` models sampled with `NumPyro`.

`runMCMC_btadjust()` runs the chains of a sampler object in successive cycles. Between cycles, it adjusts burn-in and thinning, and it stops once convergence and effective sample size criteria are met or a limit on iterations or time is reached. The algorithm, its arguments, its printed messages and its output follow the R function.

## Installation

The package needs Python 3.10 or later. The plain installation brings NumPy, SciPy and pandas, which is all a sampler object of your own needs:

```bash
pip install git+https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust
```

For PyMC models, install it with PyMC 5 or later, NumPyro and JAX:

```bash
pip install "pyrunmcmcbtadjust[pymc] @ git+https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust"
```

ArviZ is optional; `to_inference_data()` needs it. Extras combine, as in `[pymc,arviz]`:

```bash
pip install "pyrunmcmcbtadjust[arviz] @ git+https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust"
```

To change the code, clone the repository and install it in editable mode (add `[pymc]` for PyMC models, as in `"pyrunmcmcbtadjust[pymc]"`):

```bash
git clone https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust
```

```bash
pip install -e pyrunmcmcbtadjust
```

## Sampler objects

A sampler object holds its own model, chains, starting values, seed and warmup. `runMCMC_btadjust()` uses it through these members only:

| Member | Contract |
|---|---|
| `names` | A list of distinct character strings, one per column, in the order of the third axis of the arrays. Elements of a variable follow the package's convention: 1-based, column-major, `beta[2]`, `B[1,1]`, `B[2,1]`. |
| `adapt()` | No argument. Called once before the first cycle. Its iterations are not counted in `niter.tot`. |
| `run(niter, nburnin, thin)` | Advances every chain by `niter` iterations from its current state. The first `nburnin` are discarded. Then one value is kept at the end of every `thin` iterations, `(niter - nburnin) // thin` in all, and the remaining iterations are run without being kept. Returns a float array of shape (`Nchains`, kept values, number of names). Successive calls continue the same chains. The three arguments can arrive as floats that hold whole numbers. |
| `divergences` | An integer NumPy array, one entry per chain; zeros for a sampler that has no divergences. |
| `waic(nsamples, thin)` | Needed only when `control_MCMC["WAIC"]` is true. Returns a list with, for each chain, `{"WAIC": {"WAIC": ..., "lppd": ..., "pWAIC": ...}}`. |
| `warmup` | Optional: the number of warmup iterations, used in the messages, in the default of `check.convergence.firstrun` and in `duration.MCMC.transient`. Without it, `control_MCMC["warmup"]` is used. |
| `Nchains` | Optional: the number of chains, then the default of the `Nchains` argument. Without it, `Nchains` must be given. |

For example, a random-walk Metropolis sampler for the mean of a normal sample of known standard deviation, in NumPy:

```python
import numpy as np
from pyrunmcmcbtadjust import runMCMC_btadjust

class Metropolis:

    names = ["mu"]
    warmup = 0

    def __init__(self, y, Nchains, seed = 1):
        self.y = y
        self.Nchains = Nchains
        self.rng = np.random.default_rng(seed)
        self.mu = self.rng.normal(0, 10, size = Nchains)            # dispersed starting points
        self.divergences = np.zeros(Nchains, dtype = int)

    def logp(self, mu):
        return -0.5 * ((self.y[None, :] - mu[:, None]) ** 2).sum(axis = 1)

    def adapt(self):
        pass

    def run(self, niter, nburnin, thin):
        niter, nburnin, thin = int(niter), int(nburnin), int(thin)
        kept = np.zeros((self.Nchains, (niter - nburnin) // thin, 1))
        for i in range(1, niter + 1):
            proposal = self.mu + 0.2 * self.rng.normal(size = self.Nchains)
            accept = np.log(self.rng.random(self.Nchains)) < self.logp(proposal) - self.logp(self.mu)
            self.mu = np.where(accept, proposal, self.mu)
            if i > nburnin and (i - nburnin) % thin == 0:
                kept[:, (i - nburnin) // thin - 1, 0] = self.mu
        return kept

y = np.random.default_rng(1).normal(3, 1, size = 100)
fit = runMCMC_btadjust(Metropolis(y, Nchains = 3),
                       params = ["mu"],
                       niter_min = 1000,
                       niter_max = 100000,
                       nburnin_min = 100,
                       nburnin_max = 50000,
                       thin_min = 1,
                       thin_max = 100,
                       neff_min = 1000,
                       conv_max = 1.05)

fit.attributes["final.params"]["converged"]      # attributes(fit)$final.params$converged
fit[0]                                           # first chain, a pandas DataFrame
fit.as_matrix()                                  # as.matrix(fit)
```

The function checks the object before calling `adapt()`: the members, the names, and that every entry of `params`, `params_conv` and `params_save` matches a name (equal to it, or followed by `[`). It also checks the shape of every array that `run()` returns. With `remove.fixedchains`, removed chains go on running in the object and their values are replaced, as in R. With a sampler object:

- `model`, `code` and `inits` cannot be given, nor the `includeAllStochNodes`, `monitorAllStochNodes`, `saveAllStochNodes`, `includeParentNodes`, `monitorParentNodes` and `saveParentNodes` components of `control_MCMC`, since they need a PyMC model;
- the `sampler`, `target_accept`, `nuts_kwargs`, `chain_method` and `jitter` components of `control_MCMC` have no effect, and a warning says so: they are settings of the sampler object itself. `control["seed"]` and `control["check.installation"]` have no effect either;
- nothing imports PyMC, PyTensor, NumPyro or JAX, so the plain installation is enough;
- `call.params["sampler"]` gives the class of the object.

## PyMC models

`PyMCSampler` is the sampler object for PyMC models: NumPyro's NUTS (or HMC) on a `pymc.Model`, on CPU or GPU through JAX. It needs the `[pymc]` installation, and is loaded only when it is used. Its arguments:

- `model`: a `pymc.Model`;
- `Nchains`: number of chains;
- `inits`: `None`, a function, or a list of `Nchains` dictionaries on the natural scale (keys are variable names). Free variables without an initial value start at PyMC's initial point, jittered if `jitter`;
- `monitors`: names of the variables (free variables or Deterministics) whose values are returned, default all of them;
- `warmup`: number of adaptation iterations, default 1000, done once before the first cycle;
- `sampler`: `"NUTS"` (default) or `"HMC"`;
- `target_accept`: default 0.8;
- `nuts_kwargs`: other NumPyro kernel arguments (`max_tree_depth`, `dense_mass`...);
- `chain_method`: `"vectorized"` (default, all chains on one device), `"parallel"` (one device per chain) or `"sequential"`;
- `jitter`: jitter the initial values you did not give, default True;
- `seed`: default 1.

The example of the R help page, with the same settings:

```python
import numpy as np
import pymc as pm
from pyrunmcmcbtadjust import PyMCSampler, runMCMC_btadjust

y1000 = np.random.default_rng(1).normal(600, 30, size=1000)
with pm.Model() as model:
    population_mean = pm.Uniform("population_mean", 0, 5000)
    population_sd = pm.Uniform("population_sd", 0, 100)
    pm.Deterministic("population_variance", population_sd ** 2)
    pm.Normal("mass", population_mean, population_sd, observed=y1000)

fit = runMCMC_btadjust(PyMCSampler(model, Nchains = 3),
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

fit.to_inference_data()                          # for az.summary, az.plot_trace...
```

The R-style call gives the same run: `model` (or `code` with `data` and `constants`), `Nchains` and `inits` as arguments of `runMCMC_btadjust()`, and the other settings of the `PyMCSampler` in `control_MCMC`, with `control["seed"]` as its seed. It then monitors only the variables of `params`, `params_conv` and `params_save`:

```python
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
                       control = {"print.diagnostics": True, "neff.method": "Coda"},
                       control_MCMC = {"target_accept": 0.8})
```

To run the chains on a GPU, install the CUDA build of JAX as its [installation guide](https://docs.jax.dev/en/latest/installation.html) describes. Nothing changes in the calls. For float64 computations, as in R, enable JAX's 64-bit mode before building the model:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## From R to Python

- **Arguments**: they keep their R names with dots replaced by underscores, because Python names cannot contain dots: `params.conv` becomes `params_conv` and `control.MCMC` becomes `control_MCMC`. The first argument, `sampler`, has no R counterpart. R's first arguments, `code`, `data`, `constants`, `model`, `MCMC_language` and `inits`, come last, as the R-style shortcut to a `PyMCSampler`.
- **Settings in `control`**: the keys keep their R names (`"time.max"`, `"neff.method"`, `"conv.thorough.check"`...), so R control lists can be copied as dictionaries. The underscore forms (`"time_max"`) are accepted too. All R components are there with the same defaults. `thinmult.in.resetMV.temporary` and `innerprint` have no effect (they act on Nimble storage and rstan printing). One component has no R counterpart: `"remove.fixedparams"` (see [Parameters fixed in all chains](#parameters-fixed-in-all-chains)).
- **The model**: a sampler object, or, in the R-style call, either `model`, a `pymc.Model`, or `code`, a function that builds the model from `data` and `constants`, like Nimble's `code`, `data` and `constants`. Data and constants are then summarized in the output, as in R.
- **Parameter names**: elements are named as Nimble names them, 1-based and in column-major order (`beta[2]`, `B[1,1]`, `B[2,1]`...). In `params`, `params_conv` and `params_save` you can give a whole variable (`"beta"`) or a single element (`"beta[2]"`).
- **`control_MCMC`**: the Nimble-, JAGS- and greta-specific components (`confModel.expression.toadd`, `n.adapt`, `RNG.names`, `parallelize`, `APT`...) are not kept. For any sampler:
  - `"WAIC"`, `"WAIC.Nsamples"`: WAIC (WAIC, lppd, pWAIC) over `WAIC.Nsamples` extra values of every chain, from the sampler's `waic()`, returned in `final.params["WAIC"]`.
  - `"extraCalculations"`: a function, called at the end with the dictionary of the local variables of `runMCMC_btadjust()`. Its value goes into `final.params["extraResults"]`.
  - `"warmup"`: default 1000, for a sampler object without a `warmup` of its own.

  For the R-style call only, the settings of its `PyMCSampler`, named as in PyMC: `"sampler"`, `"warmup"`, `"target_accept"`, `"nuts_kwargs"`, `"chain_method"` and `"jitter"` (see [PyMC models](#pymc-models)), and `include/monitor/save AllStochNodes` and `include/monitor/save ParentNodes`, as in R. A "stochastic node" is a free random variable.
- **Output**: an `mcmc_list`, a list with one pandas DataFrame per retained chain. Rows are labelled by iteration, as coda's `mcpar`. The R attributes are in `.attributes`: `"call.params"`, `"final.params"` (with `"divergences"` by chain and `"fixed.params"` added), `"final.diags"` and `"sessionInfo"`.
- **Diagnostics**: coda's `gelman.diag`, `effectiveSize`, `geweke.diag`, `heidel.diag` and `summary`, rstan's `monitor` (`n_eff`) and ggmcmc's `ggs_Rhat` are ported in `diagnostics.py`, so neither R nor these packages are needed.
- **`findMCMC_strong_corrs(mcmcList, corrMethod, minCorr, namesToRemove)`**: ported too, with `namesToRemove` as regular expressions.

## Parameters fixed in all chains

A parameter with one single value in every value of every chain has no convergence diagnostic (NaN), and it keeps a run from ever converging. This happens with parameters that take a known value whenever some discrete state does not occur, such as a partial correlation that is exactly 0 while a graph has no edge, when no chain ever visits that state.

With `control = {"remove.fixedparams": True}` (default `False`), each time the diagnostics are computed, the diagnosed parameters whose maximum equals their minimum over all the retained chains and all the values under diagnosis are set aside from the statistics on which the function decides (maximum, median and mean of the convergence diagnostic and of the effective sample size) and from their printed summaries. The other parameters are diagnosed as before, so the run takes the same decisions as one that leaves these parameters out of `params_conv`. Then:

- `final.params["fixed.params"]` lists the diagnosed parameters that are fixed in the final values (an empty list when there is none, `None` when the option is off);
- `final.diags["conv"]` and `final.diags["neff"]` keep one row per parameter, with NaN for the fixed ones, and the summary rows, `final.params["neff.min"]` and `final.params["neff.median"]` are computed without them;
- with `print.diagnostics`, the number of parameters set aside is printed with each state of the diagnostics;
- if every diagnosed parameter is fixed, the function stops with an error.

The option does not say that a fixed parameter has converged: it says that the parameter cannot be diagnosed on these values, and lists it. A parameter fixed in each chain at values that differ between chains, or fixed in some chains only, is not set aside and still fails. Chains are removed first (`remove.fixedchains`), and fixed parameters are determined on the retained chains.

## Differences with the original R function

- The first argument is a sampler object, which R does not have; R's model arguments come last (see [From R to Python](#from-r-to-python)).
- The warmup (NUTS adaptation) is done once before the first cycle and is not counted in `niter.tot`, as Nimble's `n.adapt`. `duration.MCMC.transient` includes it, as for greta.
- With `chain_method = "vectorized"`, removed fixed chains are still run on the device. Their values are replaced by those of the first retained chain, as in R, and they are not in the output.
- A diagnostic that is NaN (for example, a constant parameter in `params_conv`) never meets a criterion. R stops with an error in that case. With `control = {"remove.fixedparams": True}`, constant parameters are set aside instead (see [Parameters fixed in all chains](#parameters-fixed-in-all-chains)).
- The `"remove.fixedparams"` component of `control` has no counterpart in R.
- `params` of length one are not doubled (an R workaround for coda dropping dimensions).
- On the same chains, the port takes exactly R's decisions (see the tests), with one floating-point exception. R's `log` and `exp` sometimes differ from the C library's in the last bit, and the number of iterations of a cycle is rounded up with `ceiling()`. When that value falls right on an integer, a cycle can be one iteration longer or shorter than in R. The two runs then split their chains differently, but both are valid.

## Status

This is a development version (0.0.0.9000).

## Credits and license

The algorithm and the R code are by Frédéric Gosselin (INRAE): runMCMCbtadjust, R package v. 1.1.3, [doi:10.32614/CRAN.package.runMCMCbtadjust](https://doi.org/10.32614/CRAN.package.runMCMCbtadjust), copyright INRAE, licence CeCILL-2.1. The Python port is by A. F. Rossignol and keeps the CeCILL-2.1 license.

Please report problems in the repository's [issues](https://github.com/arthur-f-rossignol/pyrunmcmcbtadjust/issues).
