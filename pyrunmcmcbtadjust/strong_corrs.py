################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for PyMC models sampled with NumPyro                               ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... findMCMC_strong_corrs()                                    ##
##  File ......... pyrunmcmcbtadjust/strong_corrs.py                          ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-19           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

import re
import warnings

import numpy as np
import pandas as pd
from scipy import stats


def hoeffd(x):

    # Hoeffding's D between the columns of x, multiplied by 30 as in Hmisc::hoeffd (from -0.5 to 1
    # without ties), with mid-ranks and half counts for ties

    n, p = x.shape
    ranks = np.column_stack([stats.rankdata(x[:, j]) for j in range(p)])
    D = np.eye(p)
    for i in range(p):
        for j in range(i + 1, p):
            xi, yi = x[:, i], x[:, j]
            below_x = (xi[None, :] < xi[:, None]) + 0.5 * (xi[None, :] == xi[:, None])
            below_y = (yi[None, :] < yi[:, None]) + 0.5 * (yi[None, :] == yi[:, None])
            np.fill_diagonal(below_x, 0)
            np.fill_diagonal(below_y, 0)
            Q = (below_x * below_y).sum(axis=1)
            R, S = ranks[:, i], ranks[:, j]
            D1 = (Q * (Q - 1)).sum()
            D2 = ((R - 1) * (R - 2) * (S - 1) * (S - 2)).sum()
            D3 = ((R - 2) * (S - 2) * Q).sum()
            D[i, j] = D[j, i] = 30 * ((n - 2) * (n - 3) * D1 + D2 - 2 * (n - 2) * D3) / (
                n * (n - 1) * (n - 2) * (n - 3) * (n - 4))

    return D


def findMCMC_strong_corrs(mcmcList, corrMethod="pearson", minCorr=0.3, namesToRemove=None):
    """Pairs of parameters whose correlation (Pearson, Spearman, or Hoeffding's D) in an MCMC output exceeds
    minCorr in absolute value, from the strongest. Port of findMCMC_strong_corrs() of runMCMCbtadjust.

    mcmcList: mcmc_list, or a pandas DataFrame with one column per parameter.
    corrMethod: "pearson", "spearman" or "hoeffd" (slow).
    minCorr: number between 0 and 1.
    namesToRemove: None or regular expressions; parameters whose name matches one are not analysed.
    """

    if corrMethod not in ["pearson", "spearman", "hoeffd"]:
        raise ValueError('The corrMethod argument should take its values among "pearson", "spearman", "hoeffd"')
    if not 0 <= minCorr <= 1:
        raise ValueError("The minCorr argument should be between 0 and 1")
    Tablein = mcmcList.as_matrix() if hasattr(mcmcList, "as_matrix") else pd.DataFrame(mcmcList)
    if namesToRemove is not None:
        patterns = [namesToRemove] if isinstance(namesToRemove, str) else list(namesToRemove)
        kept = [name for name in Tablein.columns if not any(re.search(pattern, name) for pattern in patterns)]
        Tablein = Tablein[kept]
    names = list(Tablein.columns)
    values = Tablein.to_numpy(dtype=float)
    if corrMethod == "pearson":
        Table = np.corrcoef(values, rowvar=False)
    elif corrMethod == "spearman":
        Table = np.corrcoef(np.column_stack([stats.rankdata(v) for v in values.T]), rowvar=False)
    else:
        warnings.warn('findMCMC_strong_corrs can be very slow when corrMethod is "hoeffd". If so consider restricting '
                      "the analyzed parameters with argument namesToRemove, thinning the mcmc_list or using another "
                      "corrMethod.")
        Table = hoeffd(values)

    # exactly 1 on the diagonal, as Hmisc::rcorr gives, so that Table != 1 drops a parameter with itself

    np.fill_diagonal(Table, 1.0)
    rows, columns = np.nonzero((np.abs(Table) > minCorr) & (Table != 1))
    Res = pd.DataFrame({"parameter1": [names[k] for k in rows],
                        "parameter2": [names[k] for k in columns],
                        "correlation": Table[rows, columns]})

    return Res.iloc[np.argsort(-np.abs(Res["correlation"].to_numpy()), kind="stable")].reset_index(drop=True)
