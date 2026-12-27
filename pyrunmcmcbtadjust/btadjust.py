################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for any MCMC sampler, PyMC models included                         ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... runMCMC_btadjust()                                         ##
##  File ......... pyrunmcmcbtadjust/btadjust.py                              ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-26           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

# runMCMC_btadjust() of the R package runMCMCbtadjust 1.1.3, for any sampler object, among which the
# PyMCSampler of pymc.py for PyMC models sampled with NumPyro. The code follows the R function section
# by section and keeps its variable names (dots become underscores); the Nimble, Jags and Greta parts
# are replaced by the sampler object, which model or code build as a PyMCSampler.

import functools
import importlib
import importlib.metadata
import importlib.util
import math
import os
import platform
import re
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import diagnostics
from .mcmc_list import mcmc_list

SEPARATOR = "###################################################################################"

# defaults of control and control.MCMC, with the R names; components of control.MCMC are those that
# make sense here: Nimble-, Jags- and Greta-specific ones are not kept; WAIC, WAIC.Nsamples and
# extraCalculations apply to any sampler, warmup to a sampler object that has no warmup of its own, and
# the others (NUTS settings with their PyMC names, stochastic and parent nodes) to the PyMCSampler that
# model or code builds

CONTROL = {"time.max":                      None,
           "check.convergence":             True,
           "check.convergence.firstrun":    None,
           "recheck.convergence":           True,
           "convtype":                      None,
           "convtype.Gelman":               2,
           "convtype.Geweke":               [0.1, 0.5],
           "convtype.alpha":                0.05,
           "ip.nc":                         0,
           "neff.method":                   "Stan",
           "Ncycles.target":                2,
           "props.conv":                    [0.25, 0.5, 0.75],
           "min.Nvalues":                   None,
           "min.thinmult":                  1.1,
           "force.niter.max":               False,
           "force.time.max":                False,
           "time.max.turns.off.niter.max":  False,
           "safemultiplier.Nvals":          1.2,
           "max.prop.decr.neff":            0.1,
           "round.thinmult":                True,
           "thinmult.in.resetMV.temporary": True,
           "check.thinmult":                2,
           "decrease.thinmult.multiplier":  0.8,
           "decrease.thinmult.threshold":   20,
           "only.final.adapt.thin":         False,
           "identifier.to.print":           "",
           "print.diagnostics":             False,
           "conv.thorough.check":           False,
           "print.thinmult":                True,
           "innerprint":                    False,
           "seed":                          None,
           "remove.fixedchains":            True,
           "remove.fixedparams":            False,
           "check.installation":            True,
           "save.data":                     False,
           "conveff.final.allparams":       True}

CONTROL_MCMC = {"sampler":              "NUTS",
                "warmup":               1000,
                "target_accept":        0.8,
                "nuts_kwargs":          None,
                "chain_method":         "vectorized",
                "jitter":               True,
                "WAIC":                 False,
                "WAIC.Nsamples":        2000,
                "includeAllStochNodes": False,
                "monitorAllStochNodes": False,
                "saveAllStochNodes":    False,
                "includeParentNodes":   False,
                "monitorParentNodes":   False,
                "saveParentNodes":      False,
                "extraCalculations":    None}


def message(*parts):

    # R's message(): standard error

    print("".join(str(part) for part in parts), file=sys.stderr, flush=True)


def cpu_times():

    # components of R's system.time: user + system time of the process and its children, and of the
    # children only

    times = os.times()
    children = times.children_user + times.children_system

    return np.array([times.user + times.system + children, children])


def head_sum(x, k):

    # R's sum(x[1:k]); 1:0 is c(1, 0) in R, so k = 0 gives x[1]

    if k >= 1:
        return float(np.sum(x[:int(k)]))

    return float(x[0])


def seq_length(a, b):

    # R's length(a:b)

    return int(abs(b - a)) + 1


def quantile_floor(a, b, p):

    # R's floor(quantile(a:b, p)), type 7

    n = seq_length(a, b)
    index = 1 + (n - 1) * p
    lo = math.floor(index)
    h = index - lo
    value = a + lo - 1
    if h > 0:
        value = (1 - h) * value + h * (value + 1)

    return math.floor(value)


def r_seq(start, stop, by):

    # R's seq(from, to, by)

    delta = stop - start
    if abs(delta) / max(abs(stop), abs(start)) < 100 * np.finfo(float).eps:
        return np.array([start], dtype=float)
    n = delta / by
    if n < 0:
        raise ValueError("wrong sign in 'by' argument")
    values = start + np.arange(int(n + 1e-10) + 1) * by

    return np.minimum(values, stop) if by > 0 else np.maximum(values, stop)


def nearest(cumsum, refs):

    # R's which.min(abs(cumsum - ref)) for each ref (1-based, first minimum), cumsum increasing

    right = np.clip(np.searchsorted(cumsum, refs), 0, len(cumsum) - 1)
    left = np.clip(right - 1, 0, len(cumsum) - 1)
    choose_left = np.abs(cumsum[left] - refs) <= np.abs(cumsum[right] - refs)

    return np.where(choose_left, left, right) + 1


def window(x, start, end):

    # coda's window on chains whose rows are numbered 1, 2, ...

    return x[:, int(start) - 1:int(end), :]


def window_seq(x, start=None, end=None, thin=1):

    # window.seq of runMCMC_btadjust: rows from end back to start by thin; returns the rows and their
    # 1-based numbers

    start = 1 if start is None else int(start)
    end = x.shape[1] if end is None else int(end)
    indices = np.arange(end, start - 1, -int(thin))[::-1]

    return x[:, indices - 1, :], indices


def formatC_adapted(x, digits=3):

    # as.double(formatC(x, digits = 3, format = "f"))

    return float(f"{x:.{digits}f}") if np.isfinite(x) else float(x)


def name_of(values, names, target):

    # first name whose value equals target, NA (None) when target is NA

    matches = np.flatnonzero(values == target)

    return names[matches[0]] if len(matches) > 0 else None


def first(value, label):

    # R's argument checks: a vector is reduced to its first element, an empty one becomes None

    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) > 1:
            print(f"{label} has more than one element. Reduced to its first element")
        return value[0] if len(value) > 0 else None

    return value


def is_logical(value):

    return isinstance(value, (bool, np.bool_))


def is_number(value):

    return isinstance(value, (int, float, np.integer, np.floating)) and not is_logical(value)


def merged(defaults, given, label):

    # given components replace the defaults; names may use underscores instead of dots

    renamed = {}
    for key, value in (given or {}).items():
        renamed[key if key in defaults else key.replace("_", ".")] = value
    unmatched = [key for key in renamed if key not in defaults]
    if len(unmatched) > 0:
        raise ValueError(f"The names of the {label} argument do not match the default names "
                         f"(unmatched names: {', '.join(unmatched)})")
    out = dict(defaults)
    out.update(renamed)

    return out


def union(*sets):

    # R's union over character vectors, None being empty

    out = []
    for values in sets:
        for value in values or []:
            if value not in out:
                out.append(value)

    return out if len(out) > 0 else None


def summarize_data(data):

    # summarize.data of runMCMC_btadjust: dimensions (or length) and mean of each component

    res = {}
    for name, value in data.items():
        array = np.asarray(value)
        res["dims." + name] = list(array.shape) if array.ndim > 1 else int(array.size)
        try:
            res["mean." + name] = float(np.nanmean(array.astype(float)))
        except (TypeError, ValueError):
            res["mean." + name] = np.nan

    return res


def session_info():

    # Python, platform, package versions and JAX devices: sessionInfo() of R

    info = {"python": sys.version, "platform": platform.platform()}
    for package in ["pyrunmcmcbtadjust", "pymc", "pytensor", "numpyro", "jax", "jaxlib", "numpy", "scipy",
                    "pandas"]:
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    if sys.modules.get("jax") is not None:
        jax = sys.modules["jax"]
        info["devices"] = [str(device) for device in jax.devices()]
        info["x64"] = bool(jax.config.jax_enable_x64)

    return info


def check_sampler(sampler, parameters, waic):

    # a sampler object given instead of a PyMC model: the members runMCMC_btadjust() uses, its names,
    # and the parameters asked for among them (same matching rule as indices_of)

    members = ["names", "adapt", "run", "divergences"] + (["waic"] if waic else [])
    missing = [member for member in members if not hasattr(sampler, member)]
    if len(missing) > 0:
        raise TypeError("The sampler object has no " + ", ".join(missing) + ", which runMCMC_btadjust() uses")
    for member in ["adapt", "run"] + (["waic"] if waic else []):
        if not callable(getattr(sampler, member)):
            raise TypeError(f"The member {member} of the sampler object is not a function")
    names = list(sampler.names)
    if len(names) == 0:
        raise ValueError("The sampler object has no names")
    if not all(isinstance(name, str) for name in names):
        raise TypeError("The names of the sampler object are not all character strings")
    seen = set()
    duplicated = []
    for name in names:
        if name in seen and name not in duplicated:
            duplicated.append(name)
        seen.add(name)
    if len(duplicated) > 0:
        raise ValueError("The names of the sampler object are not distinct: " + ", ".join(duplicated))
    unknown = [parameter for parameter in parameters
               if parameter not in seen and not any(re.match(parameter + r"\[", name) for name in names)]
    if len(unknown) > 0:
        raise ValueError("Parameters not found among the names of the sampler object: " + ", ".join(unknown))


def checked_values(values, Nchains, niter, nburnin, thin, Ncolumns):

    # values returned by the run of a sampler: (chains, kept values, names)

    values = np.asarray(values, dtype=float)
    expected = (Nchains, (int(niter) - int(nburnin)) // int(thin), Ncolumns)
    if values.shape != expected:
        raise ValueError(f"The sampler returned values of shape {values.shape} instead of {expected} "
                         "(chains, kept values, names)")

    return values


def expanded(table, fixed, names):

    # table by parameter computed without the fixed parameters, given back all the parameters, with NaN
    # for the fixed ones

    values = np.full((len(names),) + table.shape[1:], np.nan)
    values[~fixed] = table.to_numpy(dtype=float)
    if isinstance(table, pd.Series):
        return pd.Series(values, index=names)

    return pd.DataFrame(values, index=names, columns=table.columns)


def quiet_numpy(function):

    # divisions by zero give Inf and NaN without warnings, as in R

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return function(*args, **kwargs)

    return wrapper


@quiet_numpy
def runMCMC_btadjust(sampler=None, Nchains=None, params=None, params_conv=None, params_save=None, niter_min=100,
                     niter_max=math.inf, nburnin_min=10, nburnin_max=math.inf, thin_min=1, thin_max=math.inf,
                     neff_min=None, neff_med=None, neff_mean=None, conv_max=None, conv_med=None,
                     conv_mean=None, control=None, control_MCMC=None, model=None, code=None, data=None,
                     constants=None, inits=None, MCMC_language="PyMC"):
    """Runs the chains of a sampler object, adjusting burn-in and thinning to meet convergence and
    effective sample size criteria. Python port of runMCMC_btadjust() (R package runMCMCbtadjust 1.1.3,
    F. Gosselin, INRAE): same arguments (dots replaced by underscores), same algorithm, same output.

    sampler: a sampler object, which holds its own model, chains, starting values, seed and warmup, and
        has:
        names: list of distinct character strings, the names of the columns (elements of a variable
            1-based and in column-major order: beta[2], B[1,1], B[2,1]);
        adapt(): called once before the first cycle; its iterations are not counted in niter.tot;
        run(niter, nburnin, thin): advances every chain by niter iterations from its current state,
            discards the first nburnin, then keeps one value at the end of every thin iterations,
            (niter - nburnin) // thin in all, and runs the remaining ones without keeping them; returns a
            float array (Nchains, kept values, names); successive calls continue the same chains; the
            three arguments can be floats holding whole numbers;
        divergences: integer array, one entry per chain (zeros if the sampler has none);
        waic(nsamples, thin): only when control_MCMC["WAIC"]; a list with, for each chain,
            {"WAIC": {"WAIC": ..., "lppd": ..., "pWAIC": ...}};
        warmup (optional): number of warmup iterations, otherwise control_MCMC["warmup"];
        Nchains (optional): number of chains, the default of the Nchains argument.
        pyrunmcmcbtadjust.PyMCSampler is one, for PyMC models sampled with NumPyro (needs the pymc extra).
        With a sampler object, model, code and inits cannot be given, nor the AllStochNodes and
        ParentNodes components of control_MCMC; its sampler, target_accept, nuts_kwargs, chain_method and
        jitter components have no effect (a warning says so: give them to the sampler object), nor have
        control["seed"] and control["check.installation"].
    Nchains: number of Markov chains; with a sampler object, by default its Nchains attribute.
    params, params_conv, params_save: names of variables or of their elements (e.g. "beta[2]", 1-based
        as in R) to monitor, to diagnose for convergence and effective sample size, and to save; an entry
        matches a column equal to it or starting with it followed by "[".
    niter_min, niter_max, nburnin_min, nburnin_max, thin_min, thin_max: bounds on the number of
        iterations, the burn-in and the thinning of each chain (after warmup).
    neff_min, neff_med, neff_mean: minimum, median and mean effective sample size to reach.
    conv_max, conv_med, conv_mean: maximum, median and mean convergence diagnostic not to exceed.
    control: dictionary of algorithm settings, with the R names and defaults ("time.max", "convtype",
        "neff.method", "seed"... see CONTROL); "time.max" in seconds; "remove.fixedparams" (not in R,
        default False): each time the diagnostics are computed, the diagnosed parameters with one single
        value in all the retained chains are set aside from the convergence and effective sample size
        statistics (NaN in final.diags["conv"] and ["neff"]); those of the final values are listed in
        final.params["fixed.params"]. Such a parameter is not said to have converged: it cannot be
        diagnosed on these values.
    control_MCMC: dictionary of sampler settings (see CONTROL_MCMC):
        WAIC, WAIC.Nsamples: WAIC (lppd, pWAIC) over WAIC.Nsamples extra values per chain, from the
            sampler's waic();
        extraCalculations: None or a function called at the end with the dictionary of the local
            variables of runMCMC_btadjust(); its value is saved in final.params["extraResults"];
        warmup: number of warmup iterations, default 1000, for a sampler object without warmup of its own
            and for model or code;
        for model or code only, the settings of the PyMCSampler they build (see its arguments): sampler
            ("NUTS" or "HMC"), target_accept (0.8), nuts_kwargs, chain_method ("vectorized"), jitter
            (True); and includeAllStochNodes, monitorAllStochNodes, saveAllStochNodes, includeParentNodes,
            monitorParentNodes, saveParentNodes: as in R, free variables for "stochastic nodes".
    model, code, data, constants, inits, MCMC_language: R-style shortcut to a PyMCSampler, instead of
        sampler. Either model, a pymc.Model, or code, a function returning a pymc.Model from data and
        constants (data and constants are then summarized in the output, as in R); inits: None, a function
        returning initial values for one chain, or a list of Nchains dictionaries of initial values
        (natural scale, keyed by variable name); the PyMCSampler monitors the variables of params,
        params_conv and params_save, with control_MCMC's settings and control["seed"]. MCMC_language:
        "PyMC", the only choice.

    Returns an mcmc_list: one pandas DataFrame per retained chain, with the attributes of the R output in
    .attributes: "call.params", "final.params", "final.diags", "sessionInfo". final.params adds
    "divergences" by chain and "fixed.params"; call.params adds "sampler", the class of the sampler
    object, when one is given.
    """
    if sampler is not None and getattr(sampler, "Nchains", None) is not None:
        if Nchains is None:
            Nchains = sampler.Nchains
        elif Nchains != sampler.Nchains:
            raise ValueError(f"Nchains is {Nchains} while the sampler object runs {sampler.Nchains} chains")
    given_MCMC = [key if key in CONTROL_MCMC else key.replace("_", ".") for key in (control_MCMC or {})]

    time_MCMC_Preparation0 = time.time()
    CPUtime_MCMC_Preparation = 0.0
    CPUtime_MCMC = 0.0
    CPUtime_MCMC_after = 0.0
    CPUtime_btadjust = 0.0
    childCPUtime_MCMC_Preparation = 0.0
    childCPUtime_MCMC = 0.0
    childCPUtime_MCMC_after = 0.0
    childCPUtime_btadjust = 0.0
    current_CPU_time = cpu_times()
    time_start = time.time()

    ##### 1. CHECKS AND PREPARATION ##############################################################

    # diagnostics of convergence and effective sample size on chains (chains, values, parameters) named
    # names; nu.burn and thin as seen by the current state of the algorithm; with condition (final
    # diagnostics), the printed summaries use these columns only; with control$remove.fixedparams, the
    # parameters with one single value in all these chains are set aside, and get NaN in the tables by
    # parameter

    def conveff(out, names, print_diagnostics=False, mcpar_thin=1, condition=None):
        names = np.asarray(names, dtype=object)
        if condition is None:
            condition = np.ones(out.shape[2], dtype=bool)
        all_names = names
        all_condition = condition
        fixed = np.zeros(out.shape[2], dtype=bool)
        if control["remove.fixedparams"]:
            fixed = np.max(out, axis=(0, 1)) == np.min(out, axis=(0, 1))
            if not np.any(condition & ~fixed):
                raise RuntimeError("All the parameters to diagnose are fixed in all the MCMC chains: nothing left to "
                                   "diagnose. Consider revising params.conv, the initial values or the model.")
            if np.any(fixed):
                out = out[:, :, ~fixed]
                names = names[~fixed]
                condition = condition[~fixed]
        tempres_params = {"Nchains":   out.shape[0],
                          "thin":      thin * mcpar_thin,
                          "niter.tot": niter_tot,
                          "Nvalues":   out.shape[1] * out.shape[0],
                          "nu.burn":   nburnin_min0 + head_sum(numIter_samplesList, index_conv_local - 1)}
        tempres_params_print = pd.DataFrame(tempres_params, index=["MCMC parameters"])
        c_names = names[condition]
        if control["convtype"] == "Gelman":
            tempg = diagnostics.gelman_diag(out, confidence=1 - control["convtype.alpha"])
            point = tempg[:, 0]
            upper = tempg[:, 1]
            tempres_conv = {"max_gelm_Upper_C_I":             np.max(upper),
                            "med_gelm_Upper_C_I":             np.median(upper),
                            "mean_gelm_Upper_C_I":            np.mean(upper),
                            "max_gelm_Point_Est":             np.max(point),
                            "name_max_gelm_Point_Est":        name_of(point, names, np.max(point)),
                            "med_gelm_Point_Est":             np.median(point),
                            "mean_gelm_Point_Est":            np.mean(point),
                            "prop_gelm_Point_Est_above_1p2":  np.mean(point > 1.2),
                            "prop_gelm_Point_Est_above_1p05": np.mean(point > 1.05),
                            "prop_gelm_Point_Est_above_1p01": np.mean(point > 1.01)}
            rows = []
            for values in [upper[condition], point[condition]]:
                rows.append({"max":          formatC_adapted(np.max(values)),
                             "median":       formatC_adapted(np.median(values)),
                             "mean":         formatC_adapted(np.mean(values)),
                             "name_max":     name_of(values, c_names, np.max(values)),
                             "prop_ab_1p2":  formatC_adapted(np.mean(values > 1.2)),
                             "prop_ab_1p05": formatC_adapted(np.mean(values > 1.05)),
                             "prop_ab_1p01": formatC_adapted(np.mean(values > 1.01))})
            tempres_conv_print = pd.DataFrame(rows, index=["Gelman_Upper_C_I", "Gelman_Point_Est"])
            tempg = pd.DataFrame(tempg, index=names, columns=["Point est.", "Upper C.I."])
        if control["convtype"] == "Gelman_new":
            rhat = diagnostics.ggs_Rhat(out)
            tempres_conv = {"max_gelm_Point_Est":             np.max(rhat),
                            "name_max_gelm_Point_Est":        name_of(rhat, names, np.max(rhat)),
                            "med_gelm_Point_Est":             np.median(rhat),
                            "mean_gelm_Point_Est":            np.mean(rhat),
                            "prop_gelm_Point_Est_above_1p2":  np.mean(rhat > 1.2),
                            "prop_gelm_Point_Est_above_1p05": np.mean(rhat > 1.05),
                            "prop_gelm_Point_Est_above_1p01": np.mean(rhat > 1.01)}
            values = rhat[condition]
            tempres_conv_print = pd.DataFrame({"max":          formatC_adapted(np.max(values)),
                                               "median":       formatC_adapted(np.median(values)),
                                               "mean":         formatC_adapted(np.mean(values)),
                                               "name_max":     name_of(values, c_names, np.max(values)),
                                               "prop_ab_1p2":  formatC_adapted(np.mean(values > 1.2)),
                                               "prop_ab_1p05": formatC_adapted(np.mean(values > 1.05)),
                                               "prop_ab_1p01": formatC_adapted(np.mean(values > 1.01))},
                                              index=["Gelman_Point_Est"])
            tempg = pd.DataFrame({"Rhat": rhat}, index=names)
        if control["convtype"] in ["Geweke", "Heidelberger"]:
            if control["convtype"] == "Geweke":
                tempg = np.abs(diagnostics.geweke_diag(out[0], control["convtype.Geweke"][0],
                                                       control["convtype.Geweke"][1]))
            else:
                tempg = 1 - diagnostics.heidel_diag(out[0], pvalue=control["convtype.alpha"])[:, 0]
            q = stats.norm.ppf([0.975, 0.995, 0.9995])
            tempres_conv = {"max_gew":              np.max(tempg),
                            "med_gew":              np.median(tempg),
                            "mean_gew":             np.mean(tempg),
                            "name_max_gew":         name_of(tempg, names, np.max(tempg)),
                            "prop_gew_above_p975":  np.mean(tempg > q[0]),
                            "prop_gew_above_p995":  np.mean(tempg > q[1]),
                            "prop_gew_above_p9995": np.mean(tempg > q[2])}
            values = tempg[condition]
            tempres_conv_print = pd.DataFrame({"max":          formatC_adapted(np.max(values)),
                                               "median":       formatC_adapted(np.median(values)),
                                               "mean":         formatC_adapted(np.mean(values)),
                                               "name_max":     name_of(values, c_names, np.max(values)),
                                               "prop_ab_p975":  formatC_adapted(np.mean(values > q[0])),
                                               "prop_ab_p995":  formatC_adapted(np.mean(values > q[1])),
                                               "prop_ab_p9995": formatC_adapted(np.mean(values > q[2]))},
                                              index=[control["convtype"]])
            tempg = pd.Series(tempg, index=names)
        tempsu = diagnostics.summary_statistics(out)
        names_tempsu = names if out.shape[2] > 1 else np.array(["only.parameter"], dtype=object)
        squared_SE_ratio = (tempsu[:, 3] / tempsu[:, 2]) ** 2
        tempres_SEs = {"max_sqSEratio":            np.max(squared_SE_ratio),
                       "name_max_sqSEratio":       name_of(squared_SE_ratio, names_tempsu, np.max(squared_SE_ratio)),
                       "med_sqSEratio":            np.median(squared_SE_ratio),
                       "prop_sqSEratio_above_2":   np.mean(squared_SE_ratio > 2),
                       "prop_sqSEratio_above_1p2": np.mean(squared_SE_ratio > 1.2)}
        if control["neff.method"] == "Stan":
            tempm = diagnostics.monitor_n_eff(out)
        else:
            tempm = diagnostics.effectiveSize(out)
        tempres_neff = {"min_neff":              np.min(tempm),
                        "name_min_neff":         name_of(tempm, names, np.min(tempm)),
                        "med_neff":              np.median(tempm),
                        "mean_neff":             np.mean(tempm),
                        "prop_neff_below_1000":  np.mean(tempm < 1000),
                        "prop_neff_below_5000":  np.mean(tempm < 5000),
                        "prop_neff_below_10000": np.mean(tempm < 10000)}
        values = tempm[condition]
        tempres_neff_print = pd.DataFrame({"min":            formatC_adapted(np.min(values)),
                                           "median":         formatC_adapted(np.median(values)),
                                           "mean":           formatC_adapted(np.mean(values)),
                                           "name_min":       name_of(values, c_names, np.min(values)),
                                           "prop_bel_1000":  formatC_adapted(np.mean(values < 1000)),
                                           "prop_bel_5000":  formatC_adapted(np.mean(values < 5000)),
                                           "prop_bel_10000": formatC_adapted(np.mean(values < 10000))},
                                          index=["Neff            "])
        if print_diagnostics:
            print(SEPARATOR)
            print("Current state of diagnostics:")
            print(tempres_params_print)
            if control["remove.fixedparams"]:
                print("Number of parameters fixed in all chains, set aside: ", int(np.sum(fixed & all_condition)))
            print(SEPARATOR)
            print(tempres_conv_print)
            print(SEPARATOR)
            print(tempres_neff_print)
            print(SEPARATOR)
        tempres = {**tempres_params, **tempres_conv, **tempres_neff, **tempres_SEs}
        tempg_all = tempg
        tempm_all = pd.Series(tempm, index=names)
        if np.any(fixed):
            tempg_all = expanded(tempg_all, fixed, all_names)
            tempm_all = expanded(tempm_all, fixed, all_names)
        tempres["final"] = {"params":     tempres_params_print,
                            "conv_synth": tempres_conv_print,
                            "neff_synth": tempres_neff_print,
                            "conv":       tempg_all,
                            "neff":       tempm_all}
        if control["remove.fixedparams"]:
            tempres["fixed.params"] = list(all_names[fixed & all_condition])
        return tempres

    # final diagnostics, and the diagnosed parameters set aside as fixed (None without
    # control$remove.fixedparams)

    def conveff_final(out, names, indices_conv, conveff_final_allparams=True, print_diagnostics=False):
        condition_conv = np.isin(np.arange(out.shape[2]), indices_conv)
        if not conveff_final_allparams:
            out = out[:, :, condition_conv]
            names = list(np.asarray(names, dtype=object)[condition_conv])
            condition_conv = np.ones(out.shape[2], dtype=bool)
        tempres = conveff(out, names, print_diagnostics, 1, condition_conv)
        return tempres["final"], tempres.get("fixed.params")

    # convergence and effective sample size criteria (NaN never meets a criterion)

    def checking_convergence(diags, convtype, convtype_Gelman, conv_max, conv_med, conv_mean):
        if convtype == "Gelman":
            suffix = "Point_Est" if convtype_Gelman == 1 else "Upper_C_I"
            keys = ["max_gelm_" + suffix, "med_gelm_" + suffix, "mean_gelm_" + suffix]
        elif convtype == "Gelman_new":
            keys = ["max_gelm_Point_Est", "med_gelm_Point_Est", "mean_gelm_Point_Est"]
        else:
            keys = ["max_gew", "med_gew", "mean_gew"]
        converged = True
        for key, threshold in zip(keys, [conv_max, conv_med, conv_mean]):
            if threshold is not None and not diags[key] <= threshold:
                converged = False
        return converged

    def scale_available_convs(diags, convtype, convtype_Gelman, conv_max, conv_med, conv_mean):
        if convtype == "Gelman":
            suffix = "Point_Est" if convtype_Gelman == 1 else "Upper_C_I"
            keys = ["max_gelm_" + suffix, "med_gelm_" + suffix, "mean_gelm_" + suffix]
        elif convtype == "Gelman_new":
            keys = ["max_gelm_Point_Est", "med_gelm_Point_Est", "mean_gelm_Point_Est"]
        else:
            keys = ["max_gew", "med_gew", "mean_gew"]
        convergence = 0
        for key, threshold in [(keys[0], conv_max), (keys[2], conv_mean), (keys[1], conv_med)]:
            if threshold is not None and threshold < diags[key]:
                if convtype in ["Gelman", "Gelman_new"]:
                    ratio = (diags[key] - 1) / (threshold - 1)
                elif convtype == "Geweke":
                    ratio = diags[key] / threshold
                elif key == "med_gew":
                    ratio = logit(diags[key]) / logit(threshold - 1)
                else:
                    ratio = logit(diags[key]) / logit(threshold)
                convergence = np.max([convergence, ratio])
        return np.max([1, convergence])

    def logit(p):
        return np.log(p / (1 - p))

    def checking_neffs_reached(diags, neff_min, neff_med, neff_mean):
        neffs_reached = True
        for key, target in [("min_neff", neff_min), ("med_neff", neff_med), ("mean_neff", neff_mean)]:
            if target is not None and not diags[key] >= target:
                neffs_reached = False
        return neffs_reached

    def checking_neffs_conserved(diags, diagsref, max_prop_decr_neff, neff_min, neff_med, neff_mean,
                                 neffs_reached):
        refratio = np.inf
        for key, target in [("min_neff", neff_min), ("med_neff", neff_med), ("mean_neff", neff_mean)]:
            if target is not None and diagsref[key] / target < refratio:
                refratio = diagsref[key] / target
        neffs_conserved = True
        for key, target in [("min_neff", neff_min), ("med_neff", neff_med), ("mean_neff", neff_mean)]:
            if target is not None and not diags[key] >= (1 - max_prop_decr_neff) * refratio * target:
                neffs_conserved = False
        return neffs_conserved

    def calculate_thinmult_target(diags, adapt_thin, neff_min, neff_med, neff_mean):
        thinmult = 1
        if adapt_thin:
            N = diags["Nvalues"]
            for key, target in [("min_neff", neff_min), ("med_neff", neff_med), ("mean_neff", neff_mean)]:
                if target is not None:
                    thinmult = np.min([np.max([thinmult, N / np.float64(diags[key]) * target / neff_max]),
                                       N / Nchains / 10])
        return thinmult

    def update_thin(thin, thinmult, thin_max, roundthinmult):
        if roundthinmult:
            ceiling_thin = (thin_max // thin) * thin if math.isfinite(thin_max) else math.inf
            return np.min([thin * thinmult, ceiling_thin])
        return np.min([thin * thinmult, thin_max])

    def scale_available_neffs(diags, neff_min, neff_med, neff_mean):
        ratios = []
        for key, target in [("min_neff", neff_min), ("med_neff", neff_med), ("mean_neff", neff_mean)]:
            if target is not None:
                ratios.append(diags[key] / target * neff_max)
        return np.min(ratios)

    def decreased(thinmult):
        # next thin multiplier to test
        if thinmult > control["decrease.thinmult.threshold"]:
            return np.max([math.floor(control["decrease.thinmult.multiplier"] * thinmult),
                           control["decrease.thinmult.threshold"]])
        return thinmult - 1

    def thinmult_check(chains, names, start, end, thinmult, diags, converged, neffs_reached):
        # control$check.thinmult: the proposed multiplier of thin is decreased until the thinned values
        # still meet the criteria (3: convergence, effective sizes, their conservation and min.Nvalues;
        # 2: the same but conservation; 1: min.Nvalues only, diagnostics recomputed afterwards)
        stop_decrease = False
        if control["check.thinmult"] in [2, 3] or thinmult > 1:
            while thinmult > 1 and not stop_decrease:
                if control["print.thinmult"]:
                    print("Testing multiplier of thin: ", formatC_adapted(thinmult), ":")
                thinned = window_seq(chains, start, end, round(thinmult))[0]
                min_Nvalues_OK = thinned.shape[1] * thinned.shape[0] > min_Nvalues
                if control["check.thinmult"] in [2, 3]:
                    diagstemp = conveff(thinned, names, control["print.diagnostics"], round(thinmult))
                    convergedtemp = checking_convergence(diagstemp, control["convtype"], control["convtype.Gelman"],
                                                         conv_max, conv_med, conv_mean)
                    neffs_reachedtemp = checking_neffs_reached(diagstemp, neff_min, neff_med, neff_mean) \
                        if neffs_reached else True
                    stop_decrease = convergedtemp and neffs_reachedtemp and min_Nvalues_OK
                    if control["check.thinmult"] == 3:
                        stop_decrease = stop_decrease and checking_neffs_conserved(
                            diagstemp, diags, control["max.prop.decr.neff"], neff_min, neff_med, neff_mean,
                            neffs_reached)
                else:
                    stop_decrease = min_Nvalues_OK
                thinmult_prev = thinmult
                thinmult = decreased(thinmult)
            if stop_decrease:
                thinmult = thinmult_prev
                if control["check.thinmult"] in [2, 3]:
                    diags = diagstemp
            if control["print.thinmult"]:
                print("Retained multiplier of thin: ", formatC_adapted(thinmult), ":")
                print(SEPARATOR)
            if control["check.thinmult"] == 1 and stop_decrease:
                diags = conveff(window_seq(chains, start, end, round(thinmult))[0], names, control["print.diagnostics"],
                                round(thinmult))
                converged = checking_convergence(diags, control["convtype"], control["convtype.Gelman"], conv_max,
                                                 conv_med, conv_mean)
                neffs_reached = checking_neffs_reached(diags, neff_min, neff_med, neff_mean)
        return thinmult, diags, converged, neffs_reached

    def indices_of(selected):
        # columns of the names equal to, or starting with name[, of the selected parameters
        indices = []
        for parameter in selected:
            for k, name in enumerate(names_samplesList):
                if parameter == name or re.match(parameter + r"\[", name):
                    indices.append(k)
        return np.array(sorted(indices), dtype=int)

    # merging control and control.MCMC with their defaults, then checking them

    neff_values = [value for value in [neff_min, neff_med, neff_mean] if value is not None]
    neff_max = max(neff_values) if len(neff_values) > 0 else -math.inf
    previously_converged = False
    control = merged(CONTROL, control, "control")
    control_MCMC = merged(CONTROL_MCMC, control_MCMC, "control.MCMC")

    control["time.max"] = first(control["time.max"], "control$time.max")
    if control["time.max"] is None:
        control["time.max"] = math.inf
    if not is_number(control["time.max"]):
        raise TypeError("control$time.max is not of numeric type.")
    for name in ["check.convergence", "recheck.convergence", "check.installation", "save.data",
                 "conveff.final.allparams", "conv.thorough.check", "round.thinmult",
                 "thinmult.in.resetMV.temporary", "only.final.adapt.thin", "print.diagnostics", "print.thinmult",
                 "force.niter.max", "force.time.max", "time.max.turns.off.niter.max", "innerprint",
                 "remove.fixedchains", "remove.fixedparams"]:
        control[name] = first(control[name], "control$" + name)
        if control[name] is None:
            raise ValueError(f"control${name} has zero length. Not possible")
        if not is_logical(control[name]):
            raise TypeError(f"control${name} is not of logical type.")
    control["check.convergence.firstrun"] = first(control["check.convergence.firstrun"],
                                                  "control$check.convergence.firstrun")
    if control["check.convergence.firstrun"] is not None and not is_logical(control["check.convergence.firstrun"]):
        raise TypeError("control$check.convergence.firstrun is not of logical type.")
    control["convtype"] = first(control["convtype"], "control$convtype")
    if control["convtype"] is None:
        control["convtype"] = "Geweke" if Nchains == 1 else "Gelman"
    if not isinstance(control["convtype"], str):
        raise TypeError("control$convtype is not of character type as it should be")
    if control["convtype"] not in ["Gelman", "Gelman_new", "Geweke", "Heidelberger"]:
        raise ValueError("Parameter convtype in control argument should be equal either to 'Gelman', 'Gelman_new', "
                         "'Geweke' or 'Heidelberger': please change this parameter")
    if control["convtype"] in ["Gelman", "Gelman_new"] and Nchains == 1:
        raise ValueError("Impossible to use the Gelman-Rubin convergence diagnostic with only one MCMC chain: "
                         "please change Nchain or control$convtype")
    if control["convtype"] in ["Geweke", "Heidelberger"] and Nchains is not None and Nchains > 1:
        raise ValueError(f"Impossible to use the {control['convtype']} convergence diagnostic with more than one "
                         "MCMC chain: please change Nchain or control$convtype")
    control["neff.method"] = first(control["neff.method"], "control$neff.method")
    if control["neff.method"] not in ["Stan", "Coda"]:
        raise ValueError("Parameter neff.method in control argument should be equal either to 'Stan', or "
                         "'Coda': please change this parameter")
    for name in ["check.thinmult", "decrease.thinmult.multiplier", "decrease.thinmult.threshold", "convtype.alpha",
                 "ip.nc", "Ncycles.target", "min.thinmult", "safemultiplier.Nvals", "max.prop.decr.neff",
                 "convtype.Gelman"]:
        control[name] = first(control[name], "control$" + name)
        if control[name] is None:
            raise ValueError(f"control${name} has zero length. Not possible")
        if not is_number(control[name]):
            raise TypeError(f"control${name} is not of numeric type.")
    if control["check.thinmult"] not in [1, 2, 3]:
        raise ValueError("control$check.thinmult should take its value among 1, 2 or 3.")
    if not 0 < control["decrease.thinmult.multiplier"] < 1:
        raise ValueError("control$decrease.thinmult.multiplier should take its value between 0 and 1.")
    if control["decrease.thinmult.threshold"] <= 3:
        raise ValueError("control$decrease.thinmult.threshold should take its value above 3.")
    control["decrease.thinmult.threshold"] = round(control["decrease.thinmult.threshold"])
    if control["force.niter.max"] and not math.isfinite(niter_max):
        control["force.niter.max"] = False
        print("control$force.niter.max turned to FALSE because niter.max is not finite")
    if control["force.time.max"] and not math.isfinite(control["time.max"]):
        control["force.time.max"] = False
        print("control$force.time.max turned to FALSE because time.max is not finite")
    if control["time.max.turns.off.niter.max"] and not math.isfinite(control["time.max"]):
        control["time.max.turns.off.niter.max"] = False
        print("control$time.max.turns.off.niter.max turned to FALSE because control$time.max is not finite")
    if control["convtype.Gelman"] not in [1, 2]:
        raise ValueError("control$convtype.Gelman is not either 1 or 2.")
    convtype_Geweke = list(np.atleast_1d(control["convtype.Geweke"]))
    if len(convtype_Geweke) > 2:
        print("control$convtype.Geweke has more than two elements. Reduced to its first two elements")
        convtype_Geweke = convtype_Geweke[:2]
    if len(convtype_Geweke) <= 1:
        raise ValueError("control$convtype.Geweke has zero or one length. Not possible")
    control["convtype.Geweke"] = sorted(float(v) for v in convtype_Geweke)
    if min(control["convtype.Geweke"]) <= 0 and max(control["convtype.Geweke"]) >= 1:
        raise ValueError("control$convtype.Geweke does not have components strictly between 0 and 1.")
    if sum(control["convtype.Geweke"]) >= 1:
        raise ValueError("control$convtype.Geweke should have a sum strictly less than 1.")
    if not 0 < control["convtype.alpha"] < 1:
        raise ValueError("control$convtype.alpha should be between 0 and 1")
    control["Ncycles.target"] = round(control["Ncycles.target"])
    if control["Ncycles.target"] < 1:
        raise ValueError("control$Ncycles.target should be greater than 1.")
    if callable(control["min.Nvalues"]):
        control["min.Nvalues"] = control["min.Nvalues"]()
    control["min.Nvalues"] = first(control["min.Nvalues"], "control$min.Nvalues")
    if control["min.Nvalues"] is None:
        control["min.Nvalues"] = neff_max
    if not is_number(control["min.Nvalues"]):
        raise TypeError("control$min.Nvalues is not of mode double.")
    if math.isfinite(control["min.Nvalues"]):
        control["min.Nvalues"] = round(control["min.Nvalues"])
    if control["min.Nvalues"] < 1:
        raise ValueError("control$min.Nvalues should be greater than 1.")
    min_Nvalues = control["min.Nvalues"]
    control["props.conv"] = [float(v) for v in np.atleast_1d(control["props.conv"])]
    if len(control["props.conv"]) < 1:
        raise ValueError("control$props.conv has zero length. Not possible")
    if min(control["props.conv"]) < 0:
        raise ValueError("props.conv values in control should all be nonnegative")
    if max(control["props.conv"]) > 1:
        raise ValueError("props.conv values in control should all be less than 1")
    if max(control["props.conv"]) < 1:
        control["props.conv"] = control["props.conv"] + [1.0]
    if control["min.thinmult"] < 1:
        raise ValueError("control$min.thinmult should be greater than 1.")
    if control["safemultiplier.Nvals"] < 1:
        raise ValueError("safemultiplier.Nvals in control is less than 1.0 although it should not be")
    if not 0 <= control["max.prop.decr.neff"] <= 1:
        raise ValueError("max.prop.decr.neff in control should be between 0 and 1")
    control["seed"] = first(control["seed"], "control$seed")
    if control["seed"] is None:
        if sampler is None:
            print("control$seed is NULL. Replaced by 1")
        control["seed"] = 1
    if not is_number(control["seed"]):
        raise TypeError("control$seed is not of mode double.")
    control["seed"] = int(control["seed"])

    for name in ["jitter", "WAIC", "includeAllStochNodes", "monitorAllStochNodes", "saveAllStochNodes",
                 "includeParentNodes", "monitorParentNodes", "saveParentNodes"]:
        control_MCMC[name] = first(control_MCMC[name], "control.MCMC$" + name)
        if not is_logical(control_MCMC[name]):
            raise TypeError(f"control.MCMC${name} is not of logical type.")
    for name in ["warmup", "WAIC.Nsamples"]:
        control_MCMC[name] = first(control_MCMC[name], "control.MCMC$" + name)
        if not is_number(control_MCMC[name]) or control_MCMC[name] != int(control_MCMC[name]):
            raise TypeError(f"control.MCMC${name} is not of integer type.")
        control_MCMC[name] = int(control_MCMC[name])
    if control_MCMC["sampler"] not in ["NUTS", "HMC"]:
        raise ValueError("control.MCMC$sampler should be either 'NUTS' or 'HMC'")
    if control_MCMC["chain_method"] not in ["vectorized", "parallel", "sequential"]:
        raise ValueError("control.MCMC$chain_method should be 'vectorized', 'parallel' or 'sequential'")
    if not 0 < control_MCMC["target_accept"] < 1:
        raise ValueError("control.MCMC$target_accept should be between 0 and 1")
    if control_MCMC["extraCalculations"] is not None and not callable(control_MCMC["extraCalculations"]):
        raise TypeError("control.MCMC$extraCalculations is not a function.")

    # a sampler object holds its own model, starting values and warmup

    warmup = control_MCMC["warmup"]
    if sampler is not None:
        if model is not None or code is not None:
            raise ValueError("The model and code arguments cannot be given with a sampler object, which holds its "
                             "own model")
        if inits is not None:
            raise ValueError("The inits argument cannot be given with a sampler object, which holds its own starting "
                             "values")
        for name in ["includeAllStochNodes", "monitorAllStochNodes", "saveAllStochNodes", "includeParentNodes",
                     "monitorParentNodes", "saveParentNodes"]:
            if control_MCMC[name]:
                raise ValueError(f"control.MCMC${name} cannot be TRUE with a sampler object, since it needs a PyMC "
                                 "model")
        ignored = [name for name in ["sampler", "target_accept", "nuts_kwargs", "chain_method", "jitter"]
                   if name in given_MCMC]
        if getattr(sampler, "warmup", None) is not None and "warmup" in given_MCMC:
            ignored.append("warmup")
        if len(ignored) > 0:
            warnings.warn("control.MCMC$" + ", control.MCMC$".join(ignored) + " have no effect with a sampler "
                          "object: give them to the sampler object itself")
        if getattr(sampler, "warmup", None) is not None:
            warmup = sampler.warmup
            if not is_number(warmup) or warmup != int(warmup):
                raise TypeError("The warmup of the sampler object is not of integer type.")
            warmup = int(warmup)

    if control["check.installation"] and sampler is None:
        for package in ["pymc", "pytensor", "numpyro", "jax"]:
            if importlib.util.find_spec(package) is None:
                raise ImportError(f"Since MCMC_language is 'PyMC', package '{package}' should be installed, which "
                                  "is not the case")
    if control_MCMC["saveAllStochNodes"] and not control_MCMC["includeAllStochNodes"]:
        control_MCMC["includeAllStochNodes"] = True
        print("Component includeAllStochNodes of control.MCMC turned to TRUE because saveAllStochNodes is TRUE")
    if control_MCMC["monitorAllStochNodes"] and not control_MCMC["includeAllStochNodes"]:
        control_MCMC["includeAllStochNodes"] = True
        print("Component includeAllStochNodes of control.MCMC turned to TRUE because monitorAllStochNodes is TRUE")
    if control_MCMC["saveParentNodes"] and not control_MCMC["includeParentNodes"]:
        control_MCMC["includeParentNodes"] = True
        print("Component includeParentNodes of control.MCMC turned to TRUE because saveParentNodes is TRUE")
    if control_MCMC["monitorParentNodes"] and not control_MCMC["includeParentNodes"]:
        control_MCMC["includeParentNodes"] = True
        print("Component includeParentNodes of control.MCMC turned to TRUE because monitorParentNodes is TRUE")

    # arguments of the call

    params, params_conv, params_save = [[value] if isinstance(value, str) else value
                                        for value in [params, params_conv, params_save]]
    for label, value in [("params", params), ("params.conv", params_conv), ("params.save", params_save)]:
        if value is not None and not all(isinstance(v, str) for v in value):
            raise TypeError(f"parameter {label} is not of character mode, but should be")
    if len(params or []) + len(params_conv or []) + len(params_save or []) == 0:
        raise ValueError("be careful, no parameter supplied: could be problematic")
    if MCMC_language != "PyMC":
        raise ValueError("MCMC_language should be 'PyMC'; please respecify this parameter accordingly")
    Nchains = first(Nchains, "Nchains")
    if Nchains is None:
        raise ValueError('argument "Nchains" is missing, with no default')
    if not is_number(Nchains):
        raise TypeError("Nchains is not of numeric type.")
    Nchains = int(Nchains)
    if inits is not None:
        if callable(inits):
            inits = [inits() for _ in range(Nchains)]
        if len(inits) != Nchains:
            raise ValueError("inits should have Nchains components, which is not the case")
    for label, value in [("niter.min", niter_min), ("niter.max", niter_max), ("nburnin.min", nburnin_min),
                         ("nburnin.max", nburnin_max), ("thin.min", thin_min), ("thin.max", thin_max)]:
        if not is_number(value):
            raise TypeError(f"{label} is not of numeric type, although it should.")
        if value < 0:
            warnings.warn(f"{label} is negative, which is strange")
    for label, value in [("neff.min", neff_min), ("neff.mean", neff_mean), ("neff.med", neff_med),
                         ("conv.max", conv_max), ("conv.mean", conv_mean), ("conv.med", conv_med)]:
        if value is not None:
            if not is_number(value):
                raise TypeError(f"{label} is not of numeric type, although it should.")
            if value < 1:
                raise ValueError(f"{label} is less than 1, which should not be the case")
    if len(neff_values) == 0:
        raise ValueError("neff.min & neff.mean & neff.med all have zero length which leaves the function without "
                         "any information for neff. Provide one of these.")
    if conv_max is None and conv_med is None and conv_mean is None:
        raise ValueError("conv.max & conv.mean & conv.med all have zero length which leaves the function without "
                         "any information for conv. Provide one of these.")
    if control["check.convergence.firstrun"] is None:
        control["check.convergence.firstrun"] = warmup > 0
    if not control["check.convergence"]:
        control["recheck.convergence"] = False
    if not math.isfinite(control["time.max"]) and not math.isfinite(niter_max):
        raise ValueError("time.max in control & niter.max are not finite; not possible: can cause MCMC not to stop")
    if control["identifier.to.print"] != "":
        control["identifier.to.print"] = control["identifier.to.print"] + ", "
    if sampler is None and model is None and code is None:
        raise ValueError("Either a sampler object, or the model or code argument of a PyMC model, should be given")
    if sampler is None and model is None:
        model = code(data, constants)
    if math.isfinite(niter_max):
        if niter_max / thin_max > 100 * neff_max:
            warnings.warn("There is a high risk of very oversized outputs since (niter.max/thin.max)>(100*neff.max); "
                          "consider increasing thin.max")
        elif niter_max / thin_max > 10 * neff_max:
            warnings.warn("There is a high risk of oversized outputs since (niter.max/thin.max)>(10*neff.max); "
                          "consider increasing thin.max")
        elif niter_max / thin_max > 3 * neff_max:
            warnings.warn("There is a risk of slightly oversized outputs since (niter.max/thin.max)>(3*neff.max); "
                          "consider increasing thin.max")

    # state of the algorithm

    numIter_samplesList = np.zeros(0)
    force_niter_max = control["force.niter.max"]
    force_time_max = control["force.time.max"]
    index_conv = 1
    thin = thin_min
    nburnin = nburnin_min
    K_conv = len(control["props.conv"]) + 1 if control["conv.thorough.check"] else 2
    niter = np.min([np.max([niter_min, nburnin + math.ceil(K_conv * min_Nvalues / Nchains) * thin + 10]), niter_max])
    thinmult = 1
    Ncycles = 1
    niter_tot = 0
    neffs_reached = False

    # parameters to monitor, diagnose and save; "stochastic nodes" are the free random variables

    if sampler is None:
        from . import pymc as pymc_sampling
    params = union(params, union(params_conv, params_save))
    if params_save is None:
        params_save = params
    if params_conv is None:
        params_conv = params
    if control_MCMC["includeAllStochNodes"]:
        params = union(params, pymc_sampling.stochastic_names(model))
    if control_MCMC["saveAllStochNodes"]:
        params_save = union(params_save, pymc_sampling.stochastic_names(model))
    if control_MCMC["monitorAllStochNodes"]:
        params_conv = union(params_conv, pymc_sampling.stochastic_names(model))
    if control_MCMC["includeParentNodes"]:
        params = union(params, pymc_sampling.parent_names(model))
    if control_MCMC["saveParentNodes"]:
        params_save = union(params_save, pymc_sampling.parent_names(model))
    if control_MCMC["monitorParentNodes"]:
        params_conv = union(params_conv, pymc_sampling.parent_names(model))
    params = union(params, union(params_conv, params_save))
    monitors = union([parameter.split("[")[0] for parameter in params])

    # the sampler object, or the PyMCSampler of model or code: model compilation and starting points

    message("      Preparing ", Nchains, " chains...")
    if sampler is None:
        CModelMCMC = pymc_sampling.PyMCSampler(model, Nchains, inits=inits, monitors=monitors,
                                               warmup=control_MCMC["warmup"], sampler=control_MCMC["sampler"],
                                               target_accept=control_MCMC["target_accept"],
                                               nuts_kwargs=control_MCMC["nuts_kwargs"],
                                               chain_method=control_MCMC["chain_method"],
                                               jitter=control_MCMC["jitter"], seed=control["seed"])
    else:
        check_sampler(sampler, params, control_MCMC["WAIC"])
        CModelMCMC = sampler
    names_samplesList = list(CModelMCMC.names)

    time_MCMC_Preparation = time.time() - time_MCMC_Preparation0
    time_MCMC_Preparation_num = np.float64(time_MCMC_Preparation)
    delta = cpu_times() - current_CPU_time
    CPUtime_MCMC_Preparation = CPUtime_MCMC_Preparation + delta[0]
    childCPUtime_MCMC_Preparation = childCPUtime_MCMC_Preparation + delta[1]

    # adaptation (warmup of the kernel)

    current_CPU_time = cpu_times()
    time_MCMC0 = time.time()
    message("      Running adaptation (", warmup, " warmup iterations) for ", Nchains, " chains...")
    CModelMCMC.adapt()
    time_MCMC = time.time() - time_MCMC0
    time_MCMC_num = np.float64(time_MCMC)
    delta = cpu_times() - current_CPU_time
    CPUtime_MCMC = CPUtime_MCMC + delta[0]
    childCPUtime_MCMC = childCPUtime_MCMC + delta[1]

    ##### 2. FIRST CYCLE #########################################################################

    current_CPU_time = cpu_times()
    time_MCMC0 = time.time()
    message(control["identifier.to.print"], "Cycle ", Ncycles, "...")
    print(SEPARATOR)
    nburnin_min0 = nburnin_min
    message("      Running ", Nchains, " chains, with ", int(niter), " iterations...")
    samplesList = checked_values(CModelMCMC.run(niter, nburnin, thin), Nchains, niter, nburnin, thin,
                                 len(names_samplesList))
    time_MCMC = time.time() - time_MCMC0
    time_MCMC_num = np.float64(time_MCMC)
    delta = cpu_times() - current_CPU_time
    CPUtime_MCMC = CPUtime_MCMC + delta[0]
    childCPUtime_MCMC = childCPUtime_MCMC + delta[1]

    current_CPU_time = cpu_times()
    numIter_samplesList = np.concatenate([numIter_samplesList, np.repeat(float(thin), samplesList.shape[1])])
    size_samplesList = samplesList.shape[1]
    niter_tot_previous = niter_tot
    niter_tot = niter_tot + niter
    indices_conv = indices_of(params_conv)
    indices_save = indices_of(params_save)
    names_conv = [names_samplesList[k] for k in indices_conv]

    # chains with no variation at all are removed: in R, the sum of the variances of their columns is
    # exactly 0, which NumPy's variance often misses for a constant column; a column counts as constant
    # when its maximum equals its minimum and is finite (R's variance is NA otherwise, as it is with one
    # single value)

    Nchains_updated = Nchains
    chains_to_remove = []
    if control["remove.fixedchains"]:
        if samplesList.shape[1] > 1:
            maxima = samplesList.max(axis=1)
            constant = (maxima == samplesList.min(axis=1)) & np.isfinite(maxima)
            chains_to_remove = [c for c in range(Nchains) if np.all(constant[c])]
        Nchains_updated = Nchains - len(chains_to_remove)
        if Nchains_updated == 0:
            raise RuntimeError("All MCMC chains have fixed parameters. Consider revising the initial values or the "
                               "model.")
        if Nchains_updated == 1 and len(chains_to_remove) > 0:
            raise RuntimeError("Impossible to use the Gelman-Rubin convergence diagnostic with only one MCMC chain "
                               "(***after update of Nchains***): please change Nchain or control$convtype or update "
                               "your initial values")
    chains_kept = [c for c in range(Nchains) if c not in chains_to_remove]

    # burn-in: convergence diagnosed after removing growing proportions of the values

    index_conv0 = index_conv
    index_props_conv = 0
    index_conv_local = index_conv
    diags = conveff(window(samplesList[chains_kept][:, :, indices_conv], index_conv, size_samplesList), names_conv,
                    control["print.diagnostics"])
    if not control["conv.thorough.check"]:
        index_conv_new = quantile_floor(index_conv0, size_samplesList, control["props.conv"][index_props_conv])
        while (not checking_convergence(diags, control["convtype"], control["convtype.Gelman"], conv_max, conv_med,
                                        conv_mean)
               and nburnin_min + head_sum(numIter_samplesList, index_conv_new - 1) < nburnin_max
               and control["props.conv"][index_props_conv] < 1
               and seq_length(index_conv_new, size_samplesList) * Nchains_updated > min_Nvalues):
            index_conv_local = index_conv_new
            nburnin = nburnin_min + head_sum(numIter_samplesList, index_conv_local - 1)
            diags = conveff(window(samplesList[chains_kept][:, :, indices_conv], index_conv_local, size_samplesList),
                            names_conv, control["print.diagnostics"])
            index_props_conv = index_props_conv + 1
            index_conv_new = quantile_floor(index_conv0, size_samplesList, control["props.conv"][index_props_conv])
    else:
        diags_collection = [diags]
        for index_props_conv in range(len(control["props.conv"])):
            index_conv_new = quantile_floor(index_conv0, size_samplesList, control["props.conv"][index_props_conv])
            index_conv_local = index_conv_new
            if (nburnin_min + head_sum(numIter_samplesList, index_conv_new - 1) < nburnin_max
                    and control["props.conv"][index_props_conv] < 1
                    and seq_length(index_conv_new, size_samplesList) * Nchains_updated > min_Nvalues):
                diags_collection.append(conveff(window(samplesList[chains_kept][:, :, indices_conv], index_conv_local,
                                                       size_samplesList), names_conv, control["print.diagnostics"]))
        analysisconv_collection = [checking_convergence(x, control["convtype"], control["convtype.Gelman"], conv_max,
                                                        conv_med, conv_mean) for x in diags_collection]
        analysisneff_collection = np.array([scale_available_neffs(x, neff_min, neff_med, neff_mean)
                                            for x in diags_collection])
        indicesconv = [k for k, value in enumerate(analysisconv_collection) if value]
        if len(indicesconv) > 0:
            best = np.max(analysisneff_collection[indicesconv])
            indexopt = [k for k in indicesconv if analysisneff_collection[k] == best][0]
        else:
            indexopt = int(np.flatnonzero(analysisneff_collection == np.max(analysisneff_collection))[0])
        if indexopt > 0:
            index_conv_new = quantile_floor(index_conv0, size_samplesList, control["props.conv"][indexopt - 1])
            diags = diags_collection[indexopt]
        else:
            index_conv_new = index_conv0
            diags = diags_collection[0]
        print(f"Retained case with Nvalues={diags['Nvalues']} and nu.burn={diags['nu.burn']}")
        print(SEPARATOR)
        index_conv_local = index_conv_new
        nburnin = nburnin_min + head_sum(numIter_samplesList, index_conv_local - 1)
    converged = checking_convergence(diags, control["convtype"], control["convtype.Gelman"], conv_max, conv_med,
                                     conv_mean)
    previously_converged = previously_converged or converged
    if not control["check.convergence.firstrun"]:
        converged = False
    if not control["check.convergence"]:
        converged = True
    if converged:
        index_conv = index_conv_local

    # thinning: multiplier of thin from the effective sample sizes, checked on thinned values

    thinmult = 1
    thinmult_proposed = 1
    if converged and seq_length(index_conv, size_samplesList) * Nchains_updated > min_Nvalues:
        neffs_reached = checking_neffs_reached(diags, neff_min, neff_med, neff_mean)
        if not neffs_reached:
            thinmult = np.min([calculate_thinmult_target(diags, not control["only.final.adapt.thin"], neff_min,
                                                         neff_med, neff_mean), thin_max / thin])
            if control["print.thinmult"]:
                print("Raw multiplier of thin: ", formatC_adapted(thinmult))
                print(SEPARATOR)
            if thinmult < control["min.thinmult"]:
                thinmult = 1
            if control["round.thinmult"]:
                thinmult = round(thinmult)
            thinmult_proposed = thinmult
            thinmult, diags, converged, neffs_reached = thinmult_check(
                samplesList[:, :, indices_conv], names_conv, index_conv, size_samplesList, thinmult, diags, converged,
                neffs_reached)

    samplesList_temp = samplesList[chains_kept]
    size_samplesList_temp = size_samplesList
    index_conv_temp = index_conv
    numIter_sum = np.sum(numIter_samplesList)
    numIter_sum_conv = head_sum(numIter_samplesList, index_conv)
    iters_ref = r_seq(numIter_sum, numIter_sum_conv, -thin)[::-1]
    numIter_cumsum = np.cumsum(numIter_samplesList)
    indices_samplesList = nearest(numIter_cumsum, iters_ref)
    delta = cpu_times() - current_CPU_time
    CPUtime_btadjust = CPUtime_btadjust + delta[0]
    childCPUtime_btadjust = childCPUtime_btadjust + delta[1]

    ##### 3. NEXT CYCLES #########################################################################

    previously_converged0 = previously_converged
    while (not converged or not neffs_reached or force_niter_max or force_time_max) and niter >= thin:
        current_CPU_time = cpu_times()
        previously_converged0 = previously_converged
        thin_init = thin
        thin_theoretical = thin * thinmult_proposed
        thin = update_thin(thin, thinmult, thin_max, control["round.thinmult"])
        if not converged or seq_length(index_conv, size_samplesList) * Nchains_updated <= min_Nvalues:
            available_neffs = 0
        else:
            available_neffs = scale_available_neffs(diags, neff_min, neff_med, neff_mean)
        duration = np.float64(time.time() - time_start)
        niter_previous = niter
        niter = -1

        # number of iterations of the next cycle: the bounds shared by all the cases (minimum to diagnose,
        # niter.max, time.max), then the case

        floor_niter = nburnin + math.ceil(K_conv * min_Nvalues / Nchains) * thin + 10 - niter_tot
        max_niter = (math.inf if control["time.max.turns.off.niter.max"] else niter_max) - niter_tot
        time_niter = ((control["time.max"] - duration)
                      * np.max([0.5, time_MCMC_num / (duration - time_MCMC_Preparation_num)])
                      * (niter_tot + 0) / time_MCMC_num)
        if not converged:
            if not previously_converged:
                scaleconvs = scale_available_convs(diags, control["convtype"], control["convtype.Gelman"], conv_max,
                                                   conv_med, conv_mean)
                logscale = np.log(scaleconvs - 1) - control["ip.nc"]
                niter = np.ceil(np.min([np.max([round(niter_tot / Ncycles) * 1 / (1 + np.exp(logscale))
                                                + niter_tot * 1 / (1 + np.exp(-logscale)), floor_niter]),
                                        max_niter, time_niter]))
            else:
                niter = np.ceil(np.min([np.max([round(niter_tot / Ncycles), floor_niter]), max_niter, time_niter]))
            if Ncycles > 1 or control["check.convergence.firstrun"]:
                print("Case of niter update: Non convergence")
                print(SEPARATOR)
        if (converged and not neffs_reached
                and seq_length(index_conv, size_samplesList) * Nchains_updated <= min_Nvalues):
            niter = np.ceil(np.min([np.max([(min_Nvalues - (seq_length(index_conv, size_samplesList) * Nchains_updated)
                                             / Nchains_updated) + 10, floor_niter]), max_niter, time_niter]))
            if Ncycles > 1 or control["check.convergence.firstrun"]:
                print("Case of niter update: Convergence but not enough values after convergence to safely update thin")
                print(SEPARATOR)
        if (converged and not neffs_reached
                and seq_length(index_conv, size_samplesList) * Nchains_updated > min_Nvalues):
            needed = math.ceil((control["safemultiplier.Nvals"] * neff_max - available_neffs) / Nchains_updated)
            if (Ncycles + 1) / control["Ncycles.target"] < 0.95:
                niter = np.ceil((Ncycles + 1) / control["Ncycles.target"]
                                * np.min([np.max([needed * thin_theoretical, floor_niter]), max_niter, time_niter]))
                if Ncycles > 1 or control["check.convergence.firstrun"]:
                    print("Case of niter update: Convergence but not in the last planned cycle")
                    print(SEPARATOR)
            else:
                niter = np.min([np.max([needed * thin_theoretical, floor_niter]), max_niter, time_niter])
                if Ncycles > 1 or control["check.convergence.firstrun"]:
                    print("Case of niter update: Convergence and trying to reach end of MCMC at the end of next cycle")
                    print(SEPARATOR)
        if converged and neffs_reached and (force_niter_max or force_time_max):
            niter = np.ceil(np.min([niter_max - niter_tot, time_niter]))
            if Ncycles > 1 or control["check.convergence.firstrun"]:
                print("Case of niter update: Convergence and enough values after convergence; since force.niter.max, "
                      "performing iterations to reach niter.max")
                print(SEPARATOR)
        if niter <= thin:
            niter = -1
        if niter <= 0:
            if Ncycles > 1 or control["check.convergence.firstrun"]:
                print("Number of planned new iterations non-positive: end of MCMC cycles")
                print(SEPARATOR)
            niter = -1
            thin = thin_init
        delta = cpu_times() - current_CPU_time
        CPUtime_btadjust = CPUtime_btadjust + delta[0]
        childCPUtime_btadjust = childCPUtime_btadjust + delta[1]

        if niter >= thin:

            # next cycle: the chains go on from where they stopped, with the new thin

            current_CPU_time = cpu_times()
            time_MCMC0 = time.time()
            niter = int(np.ceil(niter))
            thin = int(np.ceil(thin))
            Ncycles = Ncycles + 1
            message(control["identifier.to.print"], "Cycle ", Ncycles, "...")
            print(SEPARATOR)
            chains_to_update = chains_kept
            message("      Running ", Nchains, " chains, with ", niter, " iterations...")
            new = checked_values(CModelMCMC.run(niter, 0, thin), Nchains, niter, 0, thin, len(names_samplesList))
            samplesList = np.concatenate([samplesList, new], axis=1)
            for c in chains_to_remove:
                samplesList[c] = samplesList[chains_to_update[0]]
            time_MCMC_duration = time.time() - time_MCMC0
            time_MCMC = time_MCMC + time_MCMC_duration
            time_MCMC_num = np.float64(time_MCMC)
            delta = cpu_times() - current_CPU_time
            CPUtime_MCMC = CPUtime_MCMC + delta[0]
            childCPUtime_MCMC = childCPUtime_MCMC + delta[1]

            # values on the sequence of the current thin, counted from the end of the chains

            current_CPU_time = cpu_times()
            numIter_samplesList = np.concatenate([numIter_samplesList,
                                                  np.repeat(float(thin), samplesList.shape[1] - size_samplesList)])
            size_samplesList = samplesList.shape[1]
            niter_tot_previous = niter_tot
            niter_tot = niter_tot + niter
            index_conv0 = 1
            numIter_sum = np.sum(numIter_samplesList)
            numIter_sum_conv = head_sum(numIter_samplesList, index_conv)
            iters_ref = r_seq(numIter_sum, numIter_sum_conv, -thin)[::-1]
            numIter_cumsum = np.cumsum(numIter_samplesList)
            indices_samplesList = nearest(numIter_cumsum, iters_ref)
            index_conv_temp = 1
            index_conv0_temp = index_conv_temp
            samplesList_temp = samplesList[chains_kept][:, indices_samplesList - 1, :]
            size_samplesList_temp = samplesList_temp.shape[1]
            index_conv_local = indices_samplesList[index_conv_temp - 1]
            diags = conveff(window(samplesList_temp[:, :, indices_conv], index_conv_temp, size_samplesList_temp),
                            names_conv, control["print.diagnostics"])
            if not converged or control["recheck.convergence"] or control["conv.thorough.check"]:
                if not control["conv.thorough.check"]:
                    index_props_conv = 0
                    index_conv_new = quantile_floor(index_conv0_temp, size_samplesList_temp,
                                                    control["props.conv"][index_props_conv])
                    index_conv_new0 = indices_samplesList[index_conv_new - 1]
                    while (not checking_convergence(diags, control["convtype"], control["convtype.Gelman"], conv_max,
                                                    conv_med, conv_mean)
                           and nburnin_min + head_sum(numIter_samplesList, index_conv_new0 - 1) < nburnin_max
                           and control["props.conv"][index_props_conv] < 1
                           and seq_length(index_conv_new, size_samplesList_temp) * Nchains_updated > min_Nvalues):
                        index_conv_temp = index_conv_new
                        index_conv_local = indices_samplesList[index_conv_temp - 1]
                        nburnin = nburnin_min + head_sum(numIter_samplesList, index_conv_local - 1)
                        diags = conveff(window(samplesList_temp[:, :, indices_conv], index_conv_temp,
                                               size_samplesList_temp), names_conv, control["print.diagnostics"])
                        index_props_conv = index_props_conv + 1
                        index_conv_new = quantile_floor(index_conv0_temp, size_samplesList_temp,
                                                        control["props.conv"][index_props_conv])
                        index_conv_new0 = indices_samplesList[index_conv_new - 1]
                else:
                    diags_collection = [diags]
                    for index_props_conv in range(len(control["props.conv"])):
                        index_conv_new = quantile_floor(index_conv0_temp, size_samplesList_temp,
                                                        control["props.conv"][index_props_conv])
                        index_conv_local = indices_samplesList[index_conv_new - 1]
                        if (nburnin_min + head_sum(numIter_samplesList, index_conv_local - 1) < nburnin_max
                                and control["props.conv"][index_props_conv] < 1
                                and seq_length(index_conv_new, size_samplesList_temp) * Nchains_updated > min_Nvalues):
                            diags_collection.append(conveff(window(samplesList_temp[:, :, indices_conv], index_conv_new,
                                                                   size_samplesList_temp), names_conv,
                                                            control["print.diagnostics"]))
                    analysisconv_collection = [checking_convergence(x, control["convtype"], control["convtype.Gelman"],
                                                                    conv_max, conv_med, conv_mean)
                                               for x in diags_collection]
                    analysisneff_collection = np.array([scale_available_neffs(x, neff_min, neff_med, neff_mean)
                                                        for x in diags_collection])
                    indicesconv = [k for k, value in enumerate(analysisconv_collection) if value]
                    if len(indicesconv) > 0:
                        best = np.max(analysisneff_collection[indicesconv])
                        indexopt = [k for k in indicesconv if analysisneff_collection[k] == best][0]
                    else:
                        indexopt = int(np.flatnonzero(analysisneff_collection == np.max(analysisneff_collection))[0])
                    if indexopt > 0:
                        index_conv_new = quantile_floor(index_conv0_temp, size_samplesList_temp,
                                                        control["props.conv"][indexopt - 1])
                        diags = diags_collection[indexopt]
                    else:
                        index_conv_new = index_conv0_temp
                        diags = diags_collection[0]
                    print(f"Retained case with Nvalues={diags['Nvalues']} and nu.burn={diags['nu.burn']}")
                    print(SEPARATOR)
                    index_conv_new0 = indices_samplesList[index_conv_new - 1]
                    index_conv_temp = index_conv_new
                    index_conv_local = indices_samplesList[index_conv_temp - 1]
                    nburnin = nburnin_min + head_sum(numIter_samplesList, index_conv_new0 - 1)
                converged = checking_convergence(diags, control["convtype"], control["convtype.Gelman"], conv_max,
                                                 conv_med, conv_mean)
                previously_converged = previously_converged or converged
                if converged:
                    index_conv = int(indices_samplesList[index_conv_temp - 1])
            thinmult = 1
            if converged and seq_length(index_conv_temp, size_samplesList_temp) * Nchains_updated > min_Nvalues:
                neffs_reached = checking_neffs_reached(diags, neff_min, neff_med, neff_mean)
                if not neffs_reached:
                    thinmult = np.min([calculate_thinmult_target(diags, not control["only.final.adapt.thin"], neff_min,
                                                                 neff_med, neff_mean), thin_max / thin])
                    if control["print.thinmult"]:
                        print("Raw multiplier of thin: ", formatC_adapted(thinmult))
                        print(SEPARATOR)
                    if thinmult < control["min.thinmult"]:
                        thinmult = 1
                    if control["round.thinmult"]:
                        thinmult = round(thinmult)
                    thinmult_proposed = thinmult
                    thinmult, diags, converged, neffs_reached = thinmult_check(
                        samplesList_temp[:, :, indices_conv], names_conv, index_conv_temp, size_samplesList_temp,
                        thinmult, diags, converged, neffs_reached)
            delta = cpu_times() - current_CPU_time
            CPUtime_btadjust = CPUtime_btadjust + delta[0]
            childCPUtime_btadjust = childCPUtime_btadjust + delta[1]

    print(SEPARATOR)
    print("Main MCMC sampling finished.")
    print(SEPARATOR)

    ##### 4. FINAL THINNING ######################################################################

    current_CPU_time = cpu_times()
    if converged:
        diags = conveff(window_seq(samplesList_temp[:, :, indices_conv], index_conv_temp, size_samplesList_temp, 1)[0],
                        names_conv, control["print.diagnostics"])
        thinmult = np.min([calculate_thinmult_target(diags, True, neff_min, neff_med, neff_mean), thin_max / thin])
        if control["print.thinmult"]:
            print("Final max raw multiplier of thin: ", formatC_adapted(thinmult))
            print(SEPARATOR)
        if thinmult < control["min.thinmult"]:
            thinmult = 1
        if control["round.thinmult"]:
            thinmult = round(thinmult)
        stop_decrease = False
        refNvalues = window(samplesList_temp[:, :, indices_conv], index_conv_temp, size_samplesList_temp).shape[1] \
            * samplesList_temp.shape[0]
        while thinmult > 1 and not stop_decrease:
            if control["print.thinmult"]:
                print("Testing final multiplier of thin: ", formatC_adapted(thinmult), ":")
            thinned = window_seq(samplesList_temp[:, :, indices_conv], index_conv_temp, size_samplesList_temp,
                                 round(thinmult))[0]
            diagstemp = conveff(thinned, names_conv, control["print.diagnostics"], round(thinmult))
            convergedtemp = checking_convergence(diagstemp, control["convtype"], control["convtype.Gelman"], conv_max,
                                                 conv_med, conv_mean)
            neffs_reachedtemp = checking_neffs_reached(diagstemp, neff_min, neff_med, neff_mean) if neffs_reached \
                else True
            neffs_conserved = checking_neffs_conserved(diagstemp, diags, control["max.prop.decr.neff"], neff_min,
                                                       neff_med, neff_mean, neffs_reached)
            min_Nvalues_OK = (thinned.shape[1] * thinned.shape[0]
                              >= np.max([min_Nvalues, 0 if neffs_reached else min(refNvalues, 2 * min(neff_values))]))
            stop_decrease = (convergedtemp and neffs_reachedtemp
                             and (neffs_conserved if control["check.thinmult"] == 3 else True) and min_Nvalues_OK)
            thinmult_prev = thinmult
            thinmult = decreased(thinmult)
        if stop_decrease:
            thinmult = thinmult_prev
        if control["print.thinmult"]:
            print("Retained final multiplier of thin: ", formatC_adapted(thinmult))
            print(SEPARATOR)
        thin = update_thin(thin, thinmult, thin_max, control["round.thinmult"])
        index_conv0 = 1
        numIter_sum = np.sum(numIter_samplesList)
        numIter_sum_conv = head_sum(numIter_samplesList, index_conv)
        iters_ref = r_seq(numIter_sum, numIter_sum_conv, -thin)[::-1]
        numIter_cumsum = np.cumsum(numIter_samplesList)
        indices_samplesList = nearest(numIter_cumsum, iters_ref)
        index_conv_temp = 1
        index_conv0_temp = index_conv_temp
        samplesList_temp = samplesList[chains_kept][:, indices_samplesList - 1, :]
        size_samplesList_temp = samplesList_temp.shape[1]
        index_conv_local = indices_samplesList[index_conv_temp - 1]
    delta = cpu_times() - current_CPU_time
    CPUtime_btadjust = CPUtime_btadjust + delta[0]
    childCPUtime_btadjust = childCPUtime_btadjust + delta[1]

    ##### 5. WAIC AND EXTRA CALCULATIONS #########################################################

    current_CPU_time = cpu_times()
    time_MCMC0 = time.time()
    WAIC_results = None
    if control_MCMC["WAIC"] and converged:
        print(SEPARATOR)
        print("Performing extra MCMC sampling for WAIC calculation")
        print(SEPARATOR)
        message("      Running ", Nchains_updated, " chains for WAIC calculation...")
        WAIC_results = CModelMCMC.waic(control_MCMC["WAIC.Nsamples"], int(thin))
        WAIC_results = [WAIC_results[c] for c in chains_kept]
    time_MCMC_after = time.time() - time_MCMC0
    delta = cpu_times() - current_CPU_time
    CPUtime_MCMC_after = CPUtime_MCMC_after + delta[0]
    childCPUtime_MCMC_after = childCPUtime_MCMC_after + delta[1]

    current_CPU_time = cpu_times()
    time_MCMC0 = time.time()
    extraResults = None
    if control_MCMC["extraCalculations"] is not None:
        print(SEPARATOR)
        print("Performing extra calculations")
        print(SEPARATOR)
        try:
            extraResults = control_MCMC["extraCalculations"](dict(locals()))
        except Exception as error:
            traceback.print_exc()
            extraResults = error
    time_MCMC_after = time.time() - time_MCMC0
    delta = cpu_times() - current_CPU_time
    CPUtime_MCMC_after = CPUtime_MCMC_after + delta[0]
    childCPUtime_MCMC_after = childCPUtime_MCMC_after + delta[1]

    ##### 6. OUTPUT ##############################################################################

    current_CPU_time = cpu_times()
    if not converged:
        warnings.warn("The MCMC did not converge")
    if not neffs_reached:
        warnings.warn("The expected effective sample size was not reached")
    if converged:
        result = window(samplesList_temp[:, :, indices_save], index_conv_temp, size_samplesList_temp)
    else:
        result = samplesList_temp[:, :, indices_save]
    delta = cpu_times() - current_CPU_time
    CPUtime_btadjust = CPUtime_btadjust + delta[0]
    childCPUtime_btadjust = childCPUtime_btadjust + delta[1]
    total_duration = time.time() - time_start
    index_conv_local = indices_samplesList[index_conv_temp - 1]
    if converged:
        final_diags, fixed_params = conveff_final(window(samplesList_temp, index_conv_temp, size_samplesList_temp),
                                                  names_samplesList, indices_conv, control["conveff.final.allparams"],
                                                  control["print.diagnostics"])
    else:
        final_diags, fixed_params = conveff_final(samplesList_temp, names_samplesList, indices_conv,
                                                  control["conveff.final.allparams"], control["print.diagnostics"])

    # attributes of the R output; durations in seconds

    def attributes(final_diags, thin, duration_btadjust):
        burnin = nburnin_min0 + (0 if (index_conv == 1 and converged) or not converged
                                 else head_sum(numIter_samplesList, index_conv - 1 if converged else size_samplesList))
        transient = warmup + nburnin_min0 + (
            0 if index_conv == 1 and converged
            else head_sum(numIter_samplesList, index_conv - 1 if converged else size_samplesList))
        transient = transient / (warmup + nburnin_min0 + np.sum(numIter_samplesList))
        call_params = {"summarized.data":   summarize_data(data) if data is not None and not control["save.data"]
                                            else None,
                       "summarized.consts": summarize_data(constants) if constants is not None
                                            and not control["save.data"] else None,
                       "data":              data if data is not None and control["save.data"]
                                            else ("data only summarized; see summarized.data component"
                                                  if data is not None else None),
                       "constants":         constants if constants is not None and control["save.data"]
                                            else ("constants only summarized; see summarized.consts component"
                                                  if constants is not None else None),
                       "code":              code,
                       "Nchains":           Nchains,
                       "params":            params,
                       "params.conv":       params_conv,
                       "params.save":       params_save,
                       "niter.min":         niter_min,
                       "niter.max":         niter_max,
                       "nburnin.min":       nburnin_min,
                       "nburnin.max":       nburnin_max,
                       "thin.min":          thin_min,
                       "thin.max":          thin_max,
                       "time.max":          control["time.max"],
                       "inits":             inits,
                       "neff.min":          neff_min,
                       "neff.med":          neff_med,
                       "neff.mean":         neff_mean,
                       "conv.max":          conv_max,
                       "conv.med":          conv_med,
                       "conv.mean":         conv_mean,
                       "control":           control,
                       "control.MCMC":      control_MCMC}
        if sampler is not None:
            call_params["sampler"] = type(sampler).__module__ + "." + type(sampler).__qualname__
        final_params = {"converged":                         converged,
                        "neffs.reached":                     neffs_reached,
                        "final.Nchains":                     Nchains_updated,
                        "removed.chains":                    [c + 1 for c in chains_to_remove],
                        "fixed.params":                      fixed_params,
                        "burnin":                            burnin,
                        "thin":                              thin,
                        "niter.tot":                         int(niter_tot),
                        "Nvalues":                           final_diags["params"]["Nvalues"].iloc[0],
                        "neff.min":                          final_diags["neff_synth"]["min"].iloc[0],
                        "neff.median":                       final_diags["neff_synth"]["median"].iloc[0],
                        "WAIC":                              WAIC_results,
                        "extraResults":                      extraResults,
                        "Temps":                             None,
                        "divergences":                       np.asarray(CModelMCMC.divergences).tolist(),
                        "duration":                          total_duration,
                        "duration.MCMC.preparation":         time_MCMC_Preparation,
                        "duration.MCMC.transient":           time_MCMC * transient,
                        "duration.MCMC.asymptotic":          time_MCMC * (1 - transient),
                        "duration.MCMC.after":               time_MCMC_after,
                        "duration.btadjust":                 duration_btadjust,
                        "CPUduration":                       CPUtime_MCMC_Preparation + CPUtime_MCMC + CPUtime_btadjust,
                        "CPUduration.MCMC.preparation":      CPUtime_MCMC_Preparation,
                        "CPUduration.MCMC.transient":        CPUtime_MCMC * transient,
                        "CPUduration.MCMC.asymptotic":       CPUtime_MCMC * (1 - transient),
                        "CPUduration.MCMC.after":            CPUtime_MCMC_after,
                        "CPUduration.btadjust":              CPUtime_btadjust,
                        "childCPUduration":                  childCPUtime_MCMC_Preparation + childCPUtime_MCMC
                                                             + childCPUtime_btadjust,
                        "childCPUduration.MCMC.preparation": childCPUtime_MCMC_Preparation,
                        "childCPUduration.MCMC.transient":   childCPUtime_MCMC * transient,
                        "childCPUduration.MCMC.asymptotic":  childCPUtime_MCMC * (1 - transient),
                        "childCPUduration.MCMC.after":       childCPUtime_MCMC_after,
                        "childCPUduration.btadjust":         childCPUtime_btadjust,
                        "time_end":                          time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        return {"call.params":  call_params,
                "final.params": final_params,
                "final.diags":  final_diags,
                "sessionInfo":  session_info(),
                "warnings":     None}

    original_attributes = attributes(final_diags, thin,
                                     total_duration - time_MCMC_Preparation - time_MCMC - time_MCMC_after)
    burnin = original_attributes["final.params"]["burnin"]
    iterations = burnin + thin * np.arange(result.shape[1])
    if not converged:
        current_result_size = result.shape[0] * result.shape[1]
        thin_end = math.floor(current_result_size / (2 * min(neff_values)))
        if thin_end > 1:
            thin = thin * thin_end
            result, iterations = window_seq(result, thin=thin_end)
            samplesList_temp = window_seq(samplesList_temp, thin=thin_end)[0]
            final_diags, fixed_params = conveff_final(samplesList_temp, names_samplesList, indices_conv,
                                                      control["conveff.final.allparams"], control["print.diagnostics"])
            new_attributes = attributes(final_diags, thin, total_duration - time_MCMC_Preparation - time_MCMC)
            new_attributes["original.attributes"] = original_attributes
            original_attributes = new_attributes
    names_save = [names_samplesList[k] for k in indices_save]
    out = mcmc_list([pd.DataFrame(chain, index=pd.Index(iterations, name="iteration"), columns=names_save)
                     for chain in result], original_attributes)

    print(SEPARATOR)
    if converged:
        print("MCMC has reached the required level of convergence.")
    else:
        print("MCMC has NOT reached the required level of convergence.")
    print(SEPARATOR)
    if neffs_reached:
        print("MCMC has reached the required level of effective values.")
    else:
        print("MCMC has NOT reached the required level of effective values.")
    print(SEPARATOR)

    return out
