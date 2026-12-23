################################################################################
##                                                                            ##
##  pyrunmcmcbtadjust                                                         ##
##                                                                            ##
##  Python port of the R package runMCMCbtadjust 1.1.3 (F. Gosselin,          ##
##  INRAE) for PyMC models sampled with NumPyro                               ##
##                                                                            ##
##  ------------------------------------------------------------------------  ##
##                                                                            ##
##  Function ..... MCMC, stochastic_names(), parent_names()                   ##
##  File ......... pyrunmcmcbtadjust/sampler.py                               ##
##                                                                            ##
##  Version ...... 0.0.0.9000               Date ....... 2026-12-19           ##
##  Author ....... A. F. Rossignol          License .... CeCILL-2.1           ##
##                                                                            ##
################################################################################

# NumPyro NUTS (or HMC) on a PyMC model, run in successive pieces: the role played by Nimble's compiled
# MCMC and its $run(niter, nburnin, thin, reset = FALSE) in runMCMC_btadjust(). The kernel adapts its
# step size and mass matrix during a warmup phase, then the same chains are continued cycle after
# cycle with the thin decided by runMCMC_btadjust(). Chains are vectorized on one device (vmap),
# spread over devices (pmap) or run one after the other.

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from numpyro.infer import HMC, NUTS
from pymc.initial_point import make_initial_point_fn
from pymc.model_graph import ModelGraph
from pymc.sampling.jax import get_jaxified_graph

BLOCK = 512


def stochastic_names(model):

    # free random variables, the stochastic nodes that are not data in Nimble

    return [rv.name for rv in model.free_RVs]


def parent_names(model):

    # free random variables and deterministics just above the observed variables

    graph = ModelGraph(model)
    candidates = stochastic_names(model) + [v.name for v in model.deterministics]
    names = []
    for observed in model.observed_RVs:
        for name in sorted(graph.get_parent_names(observed)):
            if name in candidates and name not in names:
                names.append(name)

    return names


def flat_names(name, shape):

    # Nimble's names of the elements of a variable, 1-based and in column-major order: b[1,1], b[2,1]

    if len(shape) == 0:
        return [name]
    names = []
    for index in np.ndindex(*reversed(shape)):
        names.append(name + "[" + ",".join(str(i + 1) for i in reversed(index)) + "]")

    return names


class MCMC:

    def __init__(self, model, Nchains, inits, monitors, control_MCMC, seed):

        # potential energy (minus the log density on the unconstrained scale) and monitored variables on
        # their natural scale, both as JAX functions of the value variables

        value_vars = model.value_vars
        potential = get_jaxified_graph(inputs=value_vars, outputs=[-model.logp()])
        available = {v.name: v for v in model.unobserved_value_vars}
        unknown = [name for name in monitors if name not in available]
        if len(unknown) > 0:
            raise ValueError("Parameters not found in the model: " + ", ".join(unknown))
        constrain = get_jaxified_graph(inputs=value_vars, outputs=[available[name] for name in monitors])
        kernel_type = {"NUTS": NUTS, "HMC": HMC}[control_MCMC["sampler"]]
        kernel = kernel_type(potential_fn=lambda z: potential(*z)[0],
                             target_accept_prob=control_MCMC["target_accept"],
                             **(control_MCMC["nuts_kwargs"] or {}))

        # starting points on the unconstrained scale: inits where given, PyMC's initial point elsewhere,
        # jittered as in pm.sample when control_MCMC["jitter"]

        points = []
        for i in range(Nchains):
            overrides = {} if inits is None else dict(inits[i])
            jitter_rvs = set()
            if control_MCMC["jitter"]:
                jitter_rvs = {rv for rv in model.free_RVs if rv.name not in overrides}
            point = make_initial_point_fn(model=model, overrides=overrides, jitter_rvs=jitter_rvs,
                                          return_transformed=True)(seed + i)
            points.append([np.asarray(point[v.name]) for v in value_vars])
        values = constrain(*points[0])
        shapes = [np.shape(value) for value in values]
        dtypes = [jnp.asarray(value).dtype for value in values]
        self.names = []
        for name, shape in zip(monitors, shapes):
            self.names.extend(flat_names(name, shape))

        # one chain: a NUTS transition, discarded transitions, count (at most BLOCK) values kept every thin
        # transitions, written in a buffer of fixed size so that one compilation serves all cycles, and
        # online WAIC (Nimble's lppd and pWAIC) over n kept values; divergences counted after warmup

        def step(i, carry):
            state, divergences = carry
            state = kernel.sample(state, (), {})
            return state, divergences + state.diverging

        def burn(state, n):
            return lax.fori_loop(0, n, step, (state, jnp.zeros((), dtype=jnp.int32)))

        def keep(state, thin, count):
            def one(j, carry):
                state, divergences, buffer = carry
                state, divergences = lax.fori_loop(0, thin, step, (state, divergences))
                buffer = [b.at[j].set(v) for b, v in zip(buffer, constrain(*state.z))]
                return state, divergences, buffer
            buffer = [jnp.zeros((BLOCK,) + shape, dtype=dtype) for shape, dtype in zip(shapes, dtypes)]
            state, divergences, buffer = lax.fori_loop(0, count, one,
                                                       (state, jnp.zeros((), dtype=jnp.int32), buffer))
            return state, divergences, buffer

        def init(key, point):
            return kernel.init(key, control_MCMC["warmup"], point, (), {})

        pointwise = None
        if control_MCMC["WAIC"]:
            loglik = get_jaxified_graph(inputs=value_vars, outputs=model.logp(vars=model.observed_RVs, sum=False))
            pointwise = lambda z: jnp.concatenate([jnp.ravel(v) for v in loglik(*z)])

        def waic(state, thin, n):
            def one(j, carry):
                state, divergences, lse, mean, m2 = carry
                state, divergences = lax.fori_loop(0, thin, step, (state, divergences))
                ll = pointwise(state.z)
                lse = jnp.logaddexp(lse, ll)
                delta = ll - mean
                mean = mean + delta / (j + 1)
                m2 = m2 + delta * (ll - mean)
                return state, divergences, lse, mean, m2
            ll = pointwise(state.z)
            carry = (state, jnp.zeros((), dtype=jnp.int32), jnp.full_like(ll, -jnp.inf), jnp.zeros_like(ll),
                     jnp.zeros_like(ll))
            state, divergences, lse, mean, m2 = lax.fori_loop(0, n, one, carry)
            lppd = jnp.sum(lse - jnp.log(n))
            pWAIC = jnp.sum(m2 / (n - 1))
            return state, divergences, jnp.stack([-2 * (lppd - pWAIC), lppd, pWAIC])

        # the same functions over chains

        self.method = control_MCMC["chain_method"]
        keys = jax.random.split(jax.random.PRNGKey(seed), Nchains)
        if self.method == "sequential":
            first = jax.jit(init)
            self.state = [first(keys[i], [jnp.asarray(v) for v in points[i]]) for i in range(Nchains)]
            self._burn = jax.jit(burn)
            self._keep = jax.jit(keep)
            self._waic = jax.jit(waic)
        else:
            mapping = jax.vmap if self.method == "vectorized" else jax.pmap
            compile = jax.jit if self.method == "vectorized" else (lambda f: f)
            batch = [jnp.asarray(np.stack([point[k] for point in points])) for k in range(len(value_vars))]
            self.state = compile(mapping(init))(keys, batch)
            self._burn = compile(mapping(burn, in_axes=(0, None)))
            self._keep = compile(mapping(keep, in_axes=(0, None, None)))
            self._waic = compile(mapping(waic, in_axes=(0, None, None)))
        self.Nchains = Nchains
        self.warmup = control_MCMC["warmup"]
        self.divergences = np.zeros(Nchains, dtype=int)

    def apply(self, function, *args):

        # function on every chain; keeps the new state and returns the other outputs as numpy arrays
        # with chains on the first axis

        if self.method == "sequential":
            outputs = [function(state, *args) for state in self.state]
            self.state = [output[0] for output in outputs]
            stacked = jax.tree_util.tree_map(lambda *v: np.stack([np.asarray(x) for x in v]),
                                             *[tuple(output[1:]) for output in outputs])
            return list(stacked)
        output = function(self.state, *args)
        self.state = output[0]

        return list(jax.tree_util.tree_map(np.asarray, tuple(output[1:])))

    def adapt(self):

        # warmup: step size and mass matrix adaptation, transitions not kept

        if self.warmup > 0:
            self.apply(self._burn, jnp.asarray(self.warmup, dtype=jnp.int32))
        jax.block_until_ready(self.state)

    def run(self, niter, nburnin, thin):

        # niter transitions of every chain: the first nburnin discarded, then one value kept at the end of
        # every thin transitions, as Nimble's $run(niter, nburnin, thin); kept values are returned as an
        # array (chains, values, columns) with the columns of self.names

        niter, nburnin, thin = int(niter), int(nburnin), int(thin)
        nkeep = (niter - nburnin) // thin
        if nburnin > 0:
            self.divergences += self.apply(self._burn, jnp.asarray(nburnin, dtype=jnp.int32))[0]
        blocks = []
        kept = 0
        while kept < nkeep:
            count = min(nkeep - kept, BLOCK)
            divergences, values = self.apply(self._keep, jnp.asarray(thin, dtype=jnp.int32),
                                             jnp.asarray(count, dtype=jnp.int32))
            self.divergences += divergences
            columns = []
            for value in values:
                value = np.asarray(value, dtype=float)[:, :count]
                value = value.transpose(0, 1, *reversed(range(2, value.ndim)))
                columns.append(value.reshape(value.shape[0], value.shape[1], -1))
            blocks.append(np.concatenate(columns, axis=2))
            kept = kept + count
        remainder = niter - nburnin - nkeep * thin
        if remainder > 0:
            self.divergences += self.apply(self._burn, jnp.asarray(remainder, dtype=jnp.int32))[0]
        if len(blocks) == 0:
            return np.zeros((self.Nchains, 0, len(self.names)))

        return np.concatenate(blocks, axis=1)

    def waic(self, nsamples, thin):

        # WAIC, lppd and pWAIC of every chain over nsamples new values kept every thin transitions

        divergences, results = self.apply(self._waic, jnp.asarray(thin, dtype=jnp.int32),
                                          jnp.asarray(nsamples, dtype=jnp.int32))
        self.divergences += divergences
        out = []
        for result in results:
            out.append({"WAIC": {"WAIC": float(result[0]), "lppd": float(result[1]), "pWAIC": float(result[2])}})

        return out
