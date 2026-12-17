"""Runs one BCD solve for w14_run.py. Iteration cap from W14_MAXIT (default 100; the paper uses 1000).
A solve that fails numerically is retried from a different random start (up to 3 times)."""
import os, time
import numpy as np
from i_config import Cfg
from v_algorithm import solve_fd_isac, alphas_from_varrho

NT = int(os.environ.get("NN_NT", "16"))
MAXIT = int(os.environ.get("W14_MAXIT", "100"))


def _solve(job):
    ang, dist, rho, Hu, Hd, Hr, Hsi, seed, eta_si = job
    cfg = Cfg(Nt=NT, Nr=NT, max_iter=MAXIT, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0), dl_user=(float(ang[2]), float(dist[1]), 0.0))
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=eta_si)
    a = alphas_from_varrho(float(rho), cfg, "v3", ch)
    t0 = time.perf_counter()
    o = solve_fd_isac(ch, cfg, a=a, rng=np.random.default_rng(seed))
    return o["p"], o["w"], o["wu"], o["ud"], o["n_iter"], time.perf_counter() - t0


def safe_job(job):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    for k in range(4):
        j = list(job); j[7] = int(job[7]) + 100003 * k
        try:
            with np.errstate(all="ignore"):
                r = _solve(tuple(j))
            if all(np.all(np.isfinite(x)) for x in r[:4]):
                return tuple(r) + (k,)
        except Exception:
            pass
    return None
