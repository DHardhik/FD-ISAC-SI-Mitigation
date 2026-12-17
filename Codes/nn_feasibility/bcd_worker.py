"""Runs one BCD solve in a separate process. Kept free of PyTorch so that worker processes start quickly."""
import os, time
import numpy as np
from i_config import Cfg
from v_algorithm import solve_fd_isac, alphas_from_varrho

NN_NT = int(os.environ.get("NN_NT", "16"))      # array size (Nt = Nr), set by the launching process; inherited by spawned workers
NN_MAXIT = int(os.environ.get("NN_MAXIT", "100"))   # BCD iteration cap (the project default is 100)
NN_KAPPA = float(os.environ.get("NN_KAPPA", "16"))      # radar-term scale (default 16)
C0 = Cfg(Nt=NN_NT, Nr=NN_NT, kappa_radar=NN_KAPPA)


def cfg_for(ang, dist):
    return Cfg(Nt=NN_NT, Nr=NN_NT, kappa_radar=NN_KAPPA, max_iter=NN_MAXIT, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0), dl_user=(float(ang[2]), float(dist[1]), 0.0))


def bcd_job(job):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    ang, dist, rho, Hu, Hd, Hr, Hsi, seed = job
    cfg = cfg_for(ang, dist)
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=C0.eta_si(60.0))
    a = alphas_from_varrho(float(rho), cfg, "v3", ch)
    t0 = time.perf_counter()
    o = solve_fd_isac(ch, cfg, a=a, rng=np.random.default_rng(seed))
    return o["p"], o["w"], o["wu"], o["ud"], o["n_iter"], time.perf_counter() - t0
