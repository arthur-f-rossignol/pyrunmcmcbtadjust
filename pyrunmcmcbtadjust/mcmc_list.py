################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for any MCMC sampler, PyMC models included                         ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... mcmc_list                                                  ##
##  File ......... pyrunmcmcbtadjust/mcmc_list.py                             ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-19           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

# Output of runMCMC_btadjust(), the counterpart of coda's mcmc.list: a list with one pandas DataFrame
# per chain (rows: kept iterations, labelled as coda's mcpar; columns: parameters, named as Nimble
# does, e.g. "beta[2,1]"), and the attributes of the R object in the dictionary .attributes.

import numpy as np
import pandas as pd


class mcmc_list(list):

    def __init__(self, chains=(), attributes=None):

        super().__init__(chains)
        self.attributes = {} if attributes is None else attributes

    def __repr__(self):

        if len(self) == 0:
            return "mcmc_list: no chain"
        return (f"mcmc_list: {len(self)} chains, {self[0].shape[0]} values per chain, "
                f"{self[0].shape[1]} parameters")

    def varnames(self):

        # coda's varnames

        return list(self[0].columns)

    def as_matrix(self):

        # coda's as.matrix: the chains one below the other

        return pd.concat(list(self), ignore_index=True)

    def arrays(self):

        # one array per variable, of shape (chains, values, *variable shape), from the Nimble-style
        # column names

        values = np.stack([chain.to_numpy() for chain in self])
        groups = {}
        for k, column in enumerate(self.varnames()):
            name, _, index = column.partition("[")
            index = tuple(int(i) - 1 for i in index.rstrip("]").split(",")) if index else ()
            groups.setdefault(name, []).append((k, index))
        out = {}
        for name, items in groups.items():
            if items[0][1] == ():
                out[name] = values[:, :, items[0][0]]
                continue
            shape = tuple(max(index[d] for _, index in items) + 1 for d in range(len(items[0][1])))
            array = np.full(values.shape[:2] + shape, np.nan)
            for k, index in items:
                array[(slice(None), slice(None)) + index] = values[:, :, k]
            out[name] = array

        return out

    def to_inference_data(self):

        # ArviZ object with the posterior group, for az.summary, az.plot_trace...

        import arviz as az

        try:
            return az.from_dict(posterior=self.arrays())
        except TypeError:
            return az.from_dict({"posterior": self.arrays()})
