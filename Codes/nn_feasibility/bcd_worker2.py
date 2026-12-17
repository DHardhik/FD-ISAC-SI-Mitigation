"""Like bcd_worker.py, but also takes the SI level and allows rho = infinity. Used by paper_figs.py."""
import os, time
import numpy as np
from i_config import Cfg
from v_algorithm import solve_fd_isac, alphas_from_varrho

NT = int(os.environ.get("NN_NT", "16"))
C0 = Cfg(Nt=NT, Nr=NT)


def cfg_for(ang, dist):
    return Cfg(Nt=NT, Nr=NT, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0), dl_user=(float(ang[2]), float(dist[1]), 0.0))


def bcd_job2(job):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    ang, dist, rho, Hu, Hd, Hr, Hsi, seed, eta_si = job
    cfg = cfg_for(ang, dist)
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=eta_si)
    a = alphas_from_varrho(float(rho), cfg, "v3", ch)
    t0 = time.perf_counter()
    o = solve_fd_isac(ch, cfg, a=a, rng=np.random.default_rng(seed))
    return o["p"], o["w"], o["wu"], o["ud"], o["n_iter"], time.perf_counter() - t0
