################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for PyMC models sampled with NumPyro                               ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... not applicable                                             ##
##  File ......... pyrunmcmcbtadjust/__init__.py                              ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-19           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

# pyrunmcmcbtadjust: runMCMC_btadjust() for PyMC models sampled with NumPyro, and the companion
# findMCMC_strong_corrs(), as in the R package runMCMCbtadjust

from .btadjust import CONTROL, CONTROL_MCMC, runMCMC_btadjust
from .mcmc_list import mcmc_list
from .strong_corrs import findMCMC_strong_corrs

__version__ = "0.0.0.9000"
