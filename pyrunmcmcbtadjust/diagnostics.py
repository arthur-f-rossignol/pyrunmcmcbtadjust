################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for PyMC models sampled with NumPyro                               ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... spectrum0_ar(), gelman_diag(), effectiveSize(), ...        ##
##  File ......... pyrunmcmcbtadjust/diagnostics.py                           ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-19           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

# Convergence and effective size diagnostics used by runMCMC_btadjust(), ported line by line from
# coda 0.19-4.1 (gelman.diag, effectiveSize, spectrum0.ar, geweke.diag, heidel.diag, pcramer,
# summary.mcmc.list), stats (ar.yw with the Fortran routine eureka), rstan (monitor n_eff) and
# ggmcmc (ggs_Rhat, version BDA2). Chains are numpy arrays of shape (chains, iterations, parameters),
# or (iterations, parameters) for single-chain diagnostics.

import math

import numpy as np
from scipy import special, stats


def ar_yw(x):

    # stats::ar.yw (aic = TRUE, demean = TRUE) on each column of x: chosen order, sum of the AR
    # coefficients and innovation variance var.pred

    n, p = x.shape
    order_max = min(n - 1, math.floor(10 * math.log10(n)))
    x = x - x.mean(axis=0)
    x = x - x.mean(axis=0)
    r = np.empty((order_max + 1, p))
    for lag in range(order_max + 1):
        r[lag] = (x[:n - lag] * x[lag:]).sum(axis=0) / n

    # Levinson recursion of eureka.f, 1-based as in Fortran: r(1) is lag 0, f(l, j) the coefficients
    # of the order l model, var(l) its innovation variance

    lr = order_max
    rr = np.vstack([np.zeros((1, p)), r])
    f = np.zeros((lr + 1, lr + 1, p))
    var = np.zeros((lr + 1, p))
    a = np.zeros((lr + 1, p))
    v = rr[1].copy()
    d = rr[2].copy()
    a[1] = 1.0
    f[1, 1] = rr[2] / v
    q = f[1, 1] * rr[2]
    var[1] = (1 - f[1, 1] * f[1, 1]) * rr[1]
    for l in range(2, lr + 1):
        a[l] = -d / v
        if l > 2:
            l1 = (l - 2) // 2
            l2 = l1 + 1
            for j in range(2, l2 + 1):
                hold = a[j].copy()
                k = l - j + 1
                a[j] = a[j] + a[l] * a[k]
                a[k] = a[k] + a[l] * hold
            if 2 * l1 != l - 2:
                a[l2 + 1] = a[l2 + 1] * (1.0 + a[l])
        v = v + a[l] * d
        f[l, l] = (rr[l + 1] - q) / v
        for j in range(1, l):
            f[l, j] = f[l - 1, j] + f[l, l] * a[l - j + 1]
        var[l] = var[l - 1] * (1 - f[l, l] * f[l, l])
        if l == lr:
            break
        d = np.zeros(p)
        q = np.zeros(p)
        for i in range(1, l + 1):
            k = l - i + 2
            d = d + a[i] * rr[k]
            q = q + f[l, i] * rr[k]

    # order with the smallest AIC, as (0:order.max)[xaic == 0]

    var_pred = np.vstack([r[:1], var[1:]])
    with np.errstate(divide="ignore", invalid="ignore"):
        xaic = n * np.log(var_pred) + 2 * np.arange(order_max + 1)[:, None] + 2
    order = np.argmin(xaic, axis=0)
    columns = np.arange(p)
    ar_sum = np.zeros(p)
    for j in columns:
        ar_sum[j] = f[order[j], 1:order[j] + 1, j].sum()
    var_pred = var_pred[order, columns] * n / (n - (order + 1))

    return order, ar_sum, var_pred


def spectrum0_ar(x):

    # coda::spectrum0.ar: spectral density at frequency zero of each column of x from an AR fit,
    # zero when the residuals of a linear trend are constant (all.equal(sd, 0))

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, p = x.shape
    spec = np.zeros(p)
    order = np.zeros(p, dtype=int)
    if n < 2 or min(n - 1, math.floor(10 * math.log10(n))) < 1:
        return np.full(p, np.nan), order
    z = np.arange(1, n + 1, dtype=float)
    z = z - z.mean()
    centred = x - x.mean(axis=0)
    residuals = centred - np.outer(z, z @ centred / (z @ z))
    sd = np.sqrt((residuals ** 2).sum(axis=0) / (n - 1))
    fitted = ~(sd <= 1.5e-8)
    if fitted.any():
        order[fitted], ar_sum, var_pred = ar_yw(x[:, fitted])
        spec[fitted] = var_pred / (1 - ar_sum) ** 2

    return spec, order


def effectiveSize(x):

    # coda::effectiveSize on an mcmc.list: n var / spectrum0 by chain, summed over chains

    x = np.asarray(x, dtype=float)
    ess = np.zeros(x.shape[2])
    for chain in x:
        spec = spectrum0_ar(chain)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ess = ess + np.where(spec == 0, 0, chain.shape[0] * chain.var(axis=0, ddof=1) / spec)

    return ess


def gelman_diag(x, confidence=0.95):

    # coda::gelman.diag with autoburnin = FALSE, multivariate = FALSE, transform = FALSE: columns
    # "Point est." and "Upper C.I." of the potential scale reduction factor

    x = np.asarray(x, dtype=float)
    Nchain, Niter, Nvar = x.shape
    if Nchain < 2:
        raise ValueError("You need at least two chains")
    s2 = x.var(axis=1, ddof=1).T
    xbar = x.mean(axis=1).T
    w = s2.mean(axis=1)
    b = Niter * xbar.var(axis=1, ddof=1)
    muhat = xbar.mean(axis=1)
    var_w = s2.var(axis=1, ddof=1) / Nchain
    var_b = (2 * b ** 2) / (Nchain - 1)
    s2_centred = s2 - s2.mean(axis=1, keepdims=True)
    cov_s2_xbar2 = (s2_centred * (xbar ** 2 - (xbar ** 2).mean(axis=1, keepdims=True))).sum(axis=1)
    cov_s2_xbar = (s2_centred * (xbar - xbar.mean(axis=1, keepdims=True))).sum(axis=1)
    cov_wb = (Niter / Nchain) * (cov_s2_xbar2 - 2 * muhat * cov_s2_xbar) / (Nchain - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = (Niter - 1) * w / Niter + (1 + 1 / Nchain) * b / Niter
        var_V = ((Niter - 1) ** 2 * var_w + (1 + 1 / Nchain) ** 2 * var_b +
                 2 * (Niter - 1) * (1 + 1 / Nchain) * cov_wb) / Niter ** 2
        df_V = (2 * V ** 2) / var_V
        df_adj = (df_V + 3) / (df_V + 1)
        B_df = Nchain - 1
        W_df = (2 * w ** 2) / var_w
        R2_fixed = (Niter - 1) / Niter
        R2_random = (1 + 1 / Nchain) * (1 / Niter) * (b / w)
        R2_estimate = R2_fixed + R2_random
        quantile = np.where(np.isinf(W_df), stats.chi2.ppf((1 + confidence) / 2, B_df) / B_df,
                            stats.f.ppf((1 + confidence) / 2, B_df, np.where(np.isinf(W_df), 1, W_df)))
        R2_upper = R2_fixed + quantile * R2_random
        psrf = np.column_stack([np.sqrt(df_adj * R2_estimate), np.sqrt(df_adj * R2_upper)])

    return psrf


def window_start(start, first):

    # first row kept by coda's window.mcmc for a start time, with times 1, 2, ... and ts.eps = 1e-5

    if start < first:
        return first
    if abs(round(start) - start) <= abs(start) * 1e-5:
        return int(round(start))

    return math.floor(start) + 1


def geweke_diag(x, frac1=0.1, frac2=0.5):

    # coda::geweke.diag on one chain: z scores comparing the means of the first frac1 and the last
    # frac2 of the chain

    x = np.asarray(x, dtype=float)
    end = x.shape[0]
    xstart = [1, math.floor(end - frac2 * (end - 1))]
    xend = [math.ceil(1 + frac1 * (end - 1)), end]
    y_mean = []
    y_variance = []
    for i in range(2):
        y = x[xstart[i] - 1:xend[i]]
        y_mean.append(y.mean(axis=0))
        y_variance.append(spectrum0_ar(y)[0] / y.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (y_mean[0] - y_mean[1]) / np.sqrt(y_variance[0] + y_variance[1])

    return z


def pcramer(q, eps=1e-05):

    # coda::pcramer: distribution function of the Cramer-von Mises statistic

    if np.isnan(q):
        return np.nan
    total = 0.0
    for k in range(4):
        z = special.gamma(k + 0.5) * math.sqrt(4 * k + 1) / (special.gamma(k + 1) * math.pi ** 1.5 * math.sqrt(q))
        u = (4 * k + 1) ** 2 / (16 * q)
        if not u > -math.log(eps):
            total = total + z * math.exp(-u) * special.kv(0.25, u)

    return total


def heidel_diag(x, eps=0.1, pvalue=0.05):

    # coda::heidel.diag on one chain: columns stest, start, pvalue, htest, mean, halfwidth

    x = np.asarray(x, dtype=float)
    n, p = x.shape
    result = np.zeros((p, 6))
    n_steps = math.floor((n / 2 - 1) / (n / 10) + 1e-10)
    start_vec = np.minimum(1 + np.arange(n_steps + 1) * (n / 10), n / 2)
    for j in range(p):
        S0 = spectrum0_ar(x[window_start(n / 2, 1) - 1:, j])[0][0]
        converged = False
        first = 1
        for start in start_vec:
            first = window_start(start, first)
            Y = x[first - 1:, j]
            m = Y.shape[0]
            ybar = Y.mean()
            B = np.cumsum(Y) - ybar * np.arange(1, m + 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                I = ((B * B) / (m * S0)).sum() / m
            converged = not np.isnan(I) and pcramer(I) < 1 - pvalue
            if converged:
                break
        S0ci = spectrum0_ar(Y)[0][0]
        halfwidth = 1.96 * math.sqrt(S0ci / m)
        passed_hw = not np.isnan(halfwidth) and abs(halfwidth / ybar) <= eps
        nstart = first
        if not converged or np.isnan(I) or np.isnan(halfwidth):
            nstart = np.nan
            passed_hw = np.nan
            halfwidth = np.nan
            ybar = np.nan
        result[j] = [converged, nstart, 1 - pcramer(I), passed_hw, ybar, halfwidth]

    return result


def summary_statistics(x):

    # statistics of coda's summary.mcmc.list: Mean, SD, Naive SE, Time-series SE

    x = np.asarray(x, dtype=float)
    Nchain, Niter, Nvar = x.shape
    xlong = x.reshape(Nchain * Niter, Nvar)
    xvar = xlong.var(axis=0, ddof=1)
    xtsvar = np.zeros(Nvar)
    for chain in x:
        xtsvar = xtsvar + spectrum0_ar(chain)[0]
    xtsvar = xtsvar / Nchain
    statistics = np.column_stack([xlong.mean(axis=0), np.sqrt(xvar),
                                  np.sqrt(xvar / (Niter * Nchain)), np.sqrt(xtsvar / (Niter * Nchain))])

    return statistics


def fft_next_good_size(N):

    # rstan: smallest size at least N with only 2, 3 and 5 as prime factors

    if N <= 2:
        return 2
    while True:
        m = N
        while m % 2 == 0:
            m = m // 2
        while m % 3 == 0:
            m = m // 3
        while m % 5 == 0:
            m = m // 5
        if m <= 1:
            return N
        N = N + 1


def autocovariance(y):

    # rstan: biased autocovariance through a zero-padded FFT, with R's unnormalized inverse FFT

    N = y.shape[0]
    Mt2 = 2 * fft_next_good_size(N)
    yc = np.concatenate([y - y.mean(), np.zeros(Mt2 - N)])
    transform = np.fft.fft(yc)
    ac = np.fft.ifft(np.conj(transform) * transform) * Mt2

    return ac.real[:N] / (N ** 2 * 2)


def ess_rfun(sims):

    # rstan: effective sample size of one parameter, sims of shape (iterations, chains), with Geyer's
    # initial positive and monotone sequences; R's 1:max_t is kept as is when max_t is 0

    n_samples, chains = sims.shape
    if n_samples < 3 or not np.isfinite(sims).all() or abs(sims.max() - sims.min()) < np.finfo(float).eps:
        return np.nan
    acov = np.column_stack([autocovariance(sims[:, i]) for i in range(chains)])
    chain_mean = sims.mean(axis=0)
    mean_var = acov[0].mean() * n_samples / (n_samples - 1)
    var_plus = mean_var * (n_samples - 1) / n_samples
    if chains > 1:
        var_plus = var_plus + chain_mean.var(ddof=1)
    rho_hat_t = np.zeros(n_samples)
    t = 0
    rho_hat_even = 1.0
    rho_hat_t[t] = rho_hat_even
    rho_hat_odd = 1 - (mean_var - acov[t + 1].mean()) / var_plus
    rho_hat_t[t + 1] = rho_hat_odd
    while t < acov.shape[0] - 5 and not np.isnan(rho_hat_even + rho_hat_odd) and rho_hat_even + rho_hat_odd > 0:
        t = t + 2
        rho_hat_even = 1 - (mean_var - acov[t].mean()) / var_plus
        rho_hat_odd = 1 - (mean_var - acov[t + 1].mean()) / var_plus
        if rho_hat_even + rho_hat_odd >= 0:
            rho_hat_t[t] = rho_hat_even
            rho_hat_t[t + 1] = rho_hat_odd
    max_t = t
    if rho_hat_even > 0:
        rho_hat_t[max_t] = rho_hat_even
    t = 0
    while t <= max_t - 4:
        t = t + 2
        if rho_hat_t[t] + rho_hat_t[t + 1] > rho_hat_t[t - 2] + rho_hat_t[t - 1]:
            rho_hat_t[t] = (rho_hat_t[t - 2] + rho_hat_t[t - 1]) / 2
            rho_hat_t[t + 1] = rho_hat_t[t]
    ess = chains * n_samples
    head = rho_hat_t[:max_t].sum() if max_t > 0 else rho_hat_t[0]
    tau_hat = -1 + 2 * head + rho_hat_t[max_t]
    tau_hat = max(tau_hat, 1 / math.log10(ess))

    return ess / tau_hat


def monitor_n_eff(x):

    # column n_eff of rstan::monitor(sims, warmup = 0): round(ess_rfun) on the chains as they are

    x = np.asarray(x, dtype=float)
    n_eff = np.zeros(x.shape[2])
    for j in range(x.shape[2]):
        n_eff[j] = np.round(ess_rfun(x[:, :, j].T))

    return n_eff


def ggs_Rhat(x):

    # ggmcmc::ggs_Rhat, version_rhat = "BDA2": sqrt of ((n - 1) W / n + B / n) / W

    x = np.asarray(x, dtype=float)
    n = x.shape[1]
    B = x.mean(axis=1).var(axis=0, ddof=1) * n
    W = x.var(axis=1, ddof=1).mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Rhat = np.sqrt((W * (n - 1) / n + B / n) / W)

    return Rhat
