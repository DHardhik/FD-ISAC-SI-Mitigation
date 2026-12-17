"""Core of the neural-network approach: channel generator, objective F, the network and the reference solver.

Every method is scored with the same objective (higher is better):
    F = ln(1+gamma_u) + ln(1+gamma_d) + (16 Gt/(Nt Pd) + 16 Gr/Nr) / rho
with ||p||^2 = Pd, ||w|| = 1 and the SI null w^H Hsi p = 0 enforced exactly (w is projected away from Hsi p).
The uplink precoder and downlink combiner have closed forms, so the network only outputs p and w.
Array size comes from the environment variable NN_NT (default 16). Imported by the other scripts; not run on its own."""
import os, time, math
import numpy as np
import torch, torch.nn as nn
import multiprocessing as mp
from i_config import Cfg
from ii_channels import steering as steer_np
from iii_metrics import rate_ul, rate_dl, beampattern_gains, residual_SI_dB
from iv_updates import update_ud
from v_algorithm import solve_fd_isac, alphas_from_varrho

NN_NT = int(os.environ.get("NN_NT", "16"))      # array size Nt = Nr (default 16 = the paper)
C0 = Cfg(Nt=NN_NT, Nr=NN_NT)
Nt, Nr, Nu, Nd = C0.Nt, C0.Nr, C0.Nu, C0.Nd
KAP = float(os.environ.get("NN_KAPPA", C0.kappa_radar))   # radar-term scale kappa (default 16)  #                    # 16: radar terms are scaled so that each spans 0..16 whatever the array size
Pd, Pu, S2U, S2D = C0.Pd, C0.Pu, C0.sigma2_u, C0.sigma2_d
KR = C0.kappa_comm                      # Rician factor of Hu, Hd (10)
KSI = C0.kappa_si                       # Rician factor of Hsi (10)
DT = torch.float64
CT = torch.complex128
SCEN = dict(A=dict(ang=False, dist=False), B=dict(ang=True, dist=False), C=dict(ang=True, dist=True))


# ================================================================== scene + channel generation (torch)
def steer(theta_deg, N):
    """ULA steering vectors, theta_deg: (B,) -> (B, N) complex"""
    n = torch.arange(N, dtype=DT)
    return torch.exp(1j * 2 * math.pi * 0.5 * n[None, :] * torch.sin(torch.deg2rad(theta_deg))[:, None])


def sample_scene(B, scen, gen, rho_range=None):
    s = SCEN[scen]
    if s["ang"]:
        out = []
        need = B
        while need > 0:
            a = (torch.rand(4 * need, 3, generator=gen, dtype=DT) * 2 - 1) * 70
            ok = (a.abs() >= 8).all(1)
            d = (a[:, :, None] - a[:, None, :]).abs() + 1e3 * torch.eye(3, dtype=DT)[None]
            ok &= (d.amin((1, 2)) >= 12)
            a = a[ok][:need]; out.append(a); need -= len(a)
        ang = torch.cat(out)
    else:
        ang = torch.tensor([[45.0, -50.0, -30.0]], dtype=DT).repeat(B, 1)
    if s["dist"]:
        du = 5 + 15 * torch.rand(B, generator=gen, dtype=DT)
        dd = 50 + 100 * torch.rand(B, generator=gen, dtype=DT)
    else:
        du = torch.full((B,), 10.0, dtype=DT); dd = torch.full((B,), 100.0, dtype=DT)
    if rho_range is None:
        rho = torch.ones(B, dtype=DT)
    else:
        lo, hi = math.log(rho_range[0]), math.log(rho_range[1])
        rho = torch.exp(lo + (hi - lo) * torch.rand(B, generator=gen, dtype=DT))
    return dict(ang=ang, dist=torch.stack([du, dd], 1), rho=rho)


def _cn(shape, gen):
    return torch.complex(torch.randn(shape, generator=gen, dtype=DT), torch.randn(shape, generator=gen, dtype=DT)) / math.sqrt(2)


def rician(Nrx, Ntx, th_rx, th_tx, K, gen):
    """G = sqrt(K/(K+1)) a(th_rx) b^H(th_tx) + sqrt(1/(K+1)) CN(0,1)   (same model as ii_channels.rician, conjugate on the TX side)"""
    los = steer(th_rx, Nrx)[:, :, None] * steer(th_tx, Ntx).conj()[:, None, :]
    return math.sqrt(K / (K + 1)) * los + math.sqrt(1 / (K + 1)) * _cn((len(th_rx), Nrx, Ntx), gen)


def large_scale(d):
    """linear power gains for the user links (same formula as Cfg.eta_comm), d in metres (tensor)"""
    pl = -20 * np.log10(C0.lam / (4 * np.pi * C0.d0)) + 10 * C0.n_pl * np.log10(d.numpy() / C0.d0)
    return torch.tensor(10.0 ** (-(pl + C0.comm_extra_loss_dB) / 10), dtype=DT)


def gen_channels(scene, gen, si_dB=60.0):
    B = len(scene["ang"])
    tr, tu, td = scene["ang"][:, 0], scene["ang"][:, 1], scene["ang"][:, 2]
    eu, ed = large_scale(scene["dist"][:, 0]), large_scale(scene["dist"][:, 1])
    Gu = rician(Nr, Nu, tu, tu, KR, gen)
    Gd = rician(Nd, Nt, td, td, KR, gen)
    Gsi = rician(Nr, Nt, torch.zeros(B, dtype=DT), torch.zeros(B, dtype=DT), KSI, gen)
    Hr = C0.eta_radar() * steer(tr, Nr)[:, :, None] * steer(tr, Nt).conj()[:, None, :]
    esi = torch.full((B,), math.sqrt(C0.eta_si(si_dB)), dtype=DT)
    return dict(Hu=eu.sqrt()[:, None, None] * Gu, Hd=ed.sqrt()[:, None, None] * Gd, Hr=Hr.to(CT),
                Hsi=esi[:, None, None] * Gsi, Gu=Gu, Gd=Gd, Gsi=Gsi, b=steer(tr, Nt), eu=eu, ed=ed, esi=esi)


# ================================================================== objective (differentiable)
def F_value(p, wraw, ch, rho):
    """p: (B,Nt) with ||p||^2 = Pd; wraw: (B,Nr) unconstrained. Returns F, w (projected, unit norm), pieces."""
    Hu, Hd, Hr, Hsi, b = ch["Hu"], ch["Hd"], ch["Hr"], ch["Hsi"], ch["b"]
    s = (Hsi @ p.unsqueeze(-1)).squeeze(-1)
    ss = (s.conj() * s).sum(-1).real
    w = wraw - s * ((s.conj() * wraw).sum(-1) / ss).unsqueeze(-1)
    w = w / w.abs().pow(2).sum(-1, keepdim=True).sqrt()
    g = (Hu.conj().transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1)
    echo = ((w.conj() * (Hr @ p.unsqueeze(-1)).squeeze(-1)).sum(-1).abs()) ** 2
    Ru = torch.log1p(Pu * (g.abs() ** 2).sum(-1) / (S2U + echo))
    Rd = torch.log1p(((Hd @ p.unsqueeze(-1)).abs() ** 2).sum((-1, -2)) / S2D)
    Gt = ((b.conj() * p).sum(-1).abs()) ** 2
    Gr = ((b.conj() * w).sum(-1).abs()) ** 2
    return Ru + Rd + (KAP / Nt * Gt / Pd + KAP / Nr * Gr) / rho, w, dict(Ru=Ru, Rd=Rd, Gt=Gt, Gr=Gr)


# ================================================================== network inputs and model
def _ri(x):
    x = x.reshape(len(x), -1)
    return torch.cat([x.real, x.imag], 1)


def aligned_svec(M, ref, right=True):
    """top singular vector of M (B,r,c), phase-aligned so that <ref, v> is real positive"""
    U, S, Vh = torch.linalg.svd(M)
    v = Vh[:, 0, :].conj() if right else U[:, :, 0]
    return v * torch.exp(-1j * torch.angle((ref.conj() * v).sum(-1)))[:, None]


def make_features(ch, scene, extra=None):
    b = ch["b"] / math.sqrt(Nt)
    vd = aligned_svec(ch["Hd"], b, True)                  # strongest downlink beam
    uu = aligned_svec(ch["Hu"], b, False)                 # strongest uplink receive direction
    r = torch.deg2rad(scene["ang"])
    f = [_ri(ch["Gu"]), _ri(ch["Gd"]), _ri(ch["Gsi"]), _ri(b), _ri(vd), _ri(uu), torch.sin(r), torch.cos(r),
         (torch.log(scene["dist"]) - 3.5), torch.log(scene["rho"])[:, None] / 2.3]
    if extra is not None:
        f.append(extra)
    return torch.cat(f, 1).float(), b, vd, uu


ACTS = dict(relu=nn.ReLU, gelu=nn.GELU, tanh=nn.Tanh)


class Net(nn.Module):
    """MLP whose outputs are CORRECTIONS on top of physics-based skeletons:
       p_raw = z_p + c1 * b_target + c2 * v_down         (c complex, from the network)
       w_raw = z_w + c3 * b_target + c4 * u_up"""
    def __init__(self, D, width=512, depth=3, skeleton=True, backoff=False, act="relu", drop_gsi=False):
        super().__init__()
        self.skeleton = skeleton
        self.backoff = backoff                    # extra output: transmit power scale s in [0.1, 1] (only used when CSI is imperfect)
        layers, d = [], D
        for _ in range(depth):
            layers += [nn.Linear(d, width), ACTS[act]()]; d = width
        layers += [nn.Linear(d, 2 * Nt + 2 * Nr + 8 + (1 if backoff else 0))]
        self.net = nn.Sequential(*layers)
        if drop_gsi:                              # ablation: hide the full N x N leak table from the network
            m = torch.ones(D); a0 = 2 * Nr * Nu + 2 * Nd * Nt; m[a0:a0 + 2 * Nr * Nt] = 0; self.register_buffer("mask", m)
        else:
            self.mask = None

    def forward(self, x, b, vd, uu):
        if self.mask is not None:
            x = x * self.mask
        o = self.net(x).double()
        zp = torch.complex(o[:, :Nt], o[:, Nt:2 * Nt]); zw = torch.complex(o[:, 2 * Nt:2 * Nt + Nr], o[:, 2 * Nt + Nr:2 * Nt + 2 * Nr])
        c = o[:, 2 * Nt + 2 * Nr:2 * Nt + 2 * Nr + 8]
        cc = torch.complex(c[:, 0:4], c[:, 4:8])
        if not self.skeleton:
            cc = cc * 0
        praw = zp + cc[:, 0:1] * b + cc[:, 1:2] * vd
        p = praw / praw.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(Pd)
        if self.backoff:
            p = p * (0.1 + 0.9 * torch.sigmoid(o[:, -1]))[:, None]
        wraw = zw + cc[:, 2:3] * b + cc[:, 3:4] * uu
        return p, wraw


# ================================================================== BCD on a generated test set (parallel)
from bcd_worker import cfg_for, bcd_job as _bcd_job      # numpy-only module: spawned workers must not import torch


def run_bcd(scene, ch, seeds=None, n_jobs=None):
    n_jobs = n_jobs or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    N = len(scene["ang"])
    seeds = np.arange(N) + 1000 if seeds is None else seeds
    jobs = [(scene["ang"][i].numpy(), scene["dist"][i].numpy(), float(scene["rho"][i]), ch["Hu"][i].numpy(), ch["Hd"][i].numpy(),
             ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(), int(seeds[i])) for i in range(N)]
    with mp.get_context("spawn").Pool(n_jobs) as pool:
        res = pool.map(_bcd_job, jobs, chunksize=8)
    return dict(p=np.stack([r[0] for r in res]), w=np.stack([r[1] for r in res]), wu=np.stack([r[2] for r in res]),
                ud=np.stack([r[3] for r in res]), n_iter=np.array([r[4] for r in res]), dt=np.array([r[5] for r in res]))


def score_bcd(scene, ch, sol):
    """F of BCD's own (p, w, wu, ud) (w as BCD returns it: unit norm, SI only approximately nulled), numpy"""
    out = []
    for i in range(len(scene["ang"])):
        cfg = cfg_for(scene["ang"][i].numpy(), scene["dist"][i].numpy()); rho = float(scene["rho"][i])
        Hu, Hd, Hr, Hsi = (ch[k][i].numpy() for k in ("Hu", "Hd", "Hr", "Hsi")); p, w = sol["p"][i], sol["w"][i]
        Ru = rate_ul(w, p, sol["wu"][i], Hu, Hr + Hsi, cfg.sigma2_u); Rd = rate_dl(sol["ud"][i], p, Hd, cfg.sigma2_d)
        Gt, Gr = beampattern_gains(p, w, cfg.target[0], cfg.Nt, cfg.Nr)
        out.append(math.log(2) * (Ru + Rd) + (KAP / cfg.Nt * Gt / cfg.Pd + KAP / cfg.Nr * Gr) / rho)
    return np.array(out)


def make_testset(scen, n, seed, rho_range=None, n_jobs=None):
    gen = torch.Generator().manual_seed(seed)
    sc = sample_scene(n, scen, gen, rho_range); ch = gen_channels(sc, gen)
    sol = run_bcd(sc, ch, n_jobs=n_jobs)
    Fb = score_bcd(sc, ch, sol)
    return dict(scene=sc, ch=ch, bcd=sol, F_bcd=Fb)


# ================================================================== reference solver: multi-start gradient ascent on F
def ga_reference(ch, scene, inits, steps=600, lr=0.03):
    """maximise F over (p, w) by batched Adam from several starts (each a (p, wraw) pair); returns best F, p, w per sample.
    A strong reference (not a proof of global optimality)."""
    rho = scene["rho"]; B = len(rho)
    best = (torch.full((B,), -1e9, dtype=DT), None, None)
    for p0, w0 in inits:
        v = torch.stack([torch.cat([p0.real, p0.imag], 1), torch.cat([w0.real, w0.imag], 1)], 0).clone().requires_grad_(True)
        opt = torch.optim.Adam([v], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            p = torch.complex(v[0, :, :Nt], v[0, :, Nt:]); w = torch.complex(v[1, :, :Nr], v[1, :, Nr:])
            p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(Pd)
            F, _, _ = F_value(p, w, ch, rho)
            opt.zero_grad(); (-F.sum()).backward(); opt.step(); sched.step()
        with torch.no_grad():
            p = torch.complex(v[0, :, :Nt], v[0, :, Nt:]); w = torch.complex(v[1, :, :Nr], v[1, :, Nr:])
            p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(Pd)
            F, wn, _ = F_value(p, w, ch, rho)
        m = F > best[0]
        bp = p if best[1] is None else torch.where(m[:, None], p, best[1])
        bw = wn if best[2] is None else torch.where(m[:, None], wn, best[2])
        best = (torch.where(m, F, best[0]), bp.detach(), bw.detach())
    return best


def default_inits(ch, scene, bcd_sol=None, n_random=2, gen=None):
    """starting points: BCD's answer (if given), radar beam + 0.2 * downlink beam, and random"""
    B = len(scene["ang"]); b = ch["b"] / math.sqrt(Nt)
    vd = aligned_svec(ch["Hd"], b, True); uu = aligned_svec(ch["Hu"], b, False)
    mix = b + 0.2 * vd
    inits = [(mix / mix.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(Pd), uu + b)]
    if bcd_sol is not None:
        inits.append((torch.tensor(bcd_sol["p"]), torch.tensor(bcd_sol["w"])))
    gen = gen or torch.Generator().manual_seed(5)
    for _ in range(n_random):
        inits.append((_cn((B, Nt), gen), _cn((B, Nr), gen)))
    return inits


# ================================================================== training (online)
def _take(d, idx):
    return {k: v[idx] for k, v in d.items()}


def train_online(scen, steps, bs=512, lr=1e-3, rho_range=None, seed=0, width=512, depth=3, val=None, eval_every=500, verbose=True,
                 pool_size=None, skeleton=True, act="relu", drop_gsi=False):
    """Fresh random channels every step (no dataset, nothing to memorise). val: output of make_testset (used for model selection only
    through F, never for BCD answers). Returns (best_model, history)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 12345)
    probe = sample_scene(2, scen, gen, rho_range); D = make_features(gen_channels(probe, gen), probe)[0].shape[1]
    net = Net(D, width, depth, skeleton, False, act, drop_gsi)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    if pool_size:                                   # ablation: a FIXED data set of pool_size samples instead of fresh channels
        pool_sc = sample_scene(pool_size, scen, gen, rho_range); pool_ch = gen_channels(pool_sc, gen)
        pool_f = make_features(pool_ch, pool_sc)
    if val is not None:
        Xv, bv, vdv, uuv = make_features(val["ch"], val["scene"])
    hist, best, best_state, t0, run = [], -1e9, None, time.time(), 0.0
    for it in range(1, steps + 1):
        if pool_size:
            idx = torch.randint(pool_size, (bs,), generator=gen)
            sc, ch = _take(pool_sc, idx), _take(pool_ch, idx); X, b, vd, uu = (t[idx] for t in pool_f)
        else:
            sc = sample_scene(bs, scen, gen, rho_range); ch = gen_channels(sc, gen)
            X, b, vd, uu = make_features(ch, sc)
        p, wr = net(X, b, vd, uu)
        F, _, _ = F_value(p, wr, ch, sc["rho"]); loss = -F.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * (-loss.item()) if it > 1 else -loss.item()
        if it % eval_every == 0 or it == steps:
            rec = dict(step=it, train_F=run, secs=time.time() - t0)
            if val is not None:
                with torch.no_grad():
                    pv, wv = net(Xv, bv, vdv, uuv); Fv, _, _ = F_value(pv, wv, val["ch"], val["scene"]["rho"])
                rec["val_F"] = float(Fv.mean())
                if rec["val_F"] > best:
                    best, best_state = rec["val_F"], {k: v.clone() for k, v in net.state_dict().items()}
            hist.append(rec)
            if verbose:
                print(f"   step {it:6d}/{steps}  train F {run:7.3f}" + (f"  val F {rec['val_F']:7.3f}" if val is not None else "") + f"  ({rec['secs']:.0f}s)", flush=True)
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist


def evaluate(net, ts):
    with torch.no_grad():
        X, b, vd, uu = make_features(ts["ch"], ts["scene"])
        t0 = time.perf_counter(); p, wr = net(X, b, vd, uu); dt = time.perf_counter() - t0
        F, w, pc = F_value(p, wr, ts["ch"], ts["scene"]["rho"])
    return dict(F=F.numpy(), p=p, w=w, pieces={k: v.numpy() for k, v in pc.items()}, batch_s=dt)


# ================================================================== imperfect CSI
def _lin(x_dB, B):
    return torch.pow(10.0, torch.as_tensor(x_dB, dtype=DT).expand(B) / 10)


def estimate(ch, nmse_c_dB, nmse_si_dB, gen):
    """Channel ESTIMATES.  G_hat = G + sqrt(nmse) * CN(0,1) for the user channels (nmse_c) and the SI channel (nmse_si); nmse_*_dB is a float
    (use -inf for perfect) or a (B,) tensor.  The radar channel Hr (a function of the target angle) and the steering vector b stay exact."""
    B = len(ch["b"]); nc, ns = _lin(nmse_c_dB, B).sqrt()[:, None, None], _lin(nmse_si_dB, B).sqrt()[:, None, None]
    out = dict(ch)
    out["Gu"] = ch["Gu"] + nc * _cn(ch["Gu"].shape, gen); out["Gd"] = ch["Gd"] + nc * _cn(ch["Gd"].shape, gen); out["Gsi"] = ch["Gsi"] + ns * _cn(ch["Gsi"].shape, gen)
    out["Hu"] = ch["eu"].sqrt()[:, None, None] * out["Gu"]; out["Hd"] = ch["ed"].sqrt()[:, None, None] * out["Gd"]; out["Hsi"] = ch["esi"][:, None, None] * out["Gsi"]
    return out


def F_value_csi(p, wraw, chh, cht, rho):
    """Design from the ESTIMATES chh (SI null w.r.t. the estimated Hsi; uplink precoder and downlink combiner matched to the estimated channels),
    score on the TRUE channels cht: the leftover SI |w^H Hsi p|^2 and the mismatch of wu / ud are counted.  Reduces to F_value when chh == cht."""
    s = (chh["Hsi"] @ p.unsqueeze(-1)).squeeze(-1)
    ss = (s.conj() * s).sum(-1).real
    w = wraw - s * ((s.conj() * wraw).sum(-1) / ss).unsqueeze(-1)
    w = w / w.abs().pow(2).sum(-1, keepdim=True).sqrt()
    gh = (chh["Hu"].conj().transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1)           # what the uplink user's precoder is matched to
    gt = (cht["Hu"].conj().transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1)           # what it really sees
    sig = Pu * ((gh.conj() * gt).sum(-1).abs()) ** 2 / (gh.abs() ** 2).sum(-1)
    echo = ((w.conj() * (cht["Hr"] @ p.unsqueeze(-1)).squeeze(-1)).sum(-1).abs()) ** 2
    si_res = ((w.conj() * (cht["Hsi"] @ p.unsqueeze(-1)).squeeze(-1)).sum(-1).abs()) ** 2
    Ru = torch.log1p(sig / (S2U + echo + si_res))
    xh = (chh["Hd"] @ p.unsqueeze(-1)).squeeze(-1); xt = (cht["Hd"] @ p.unsqueeze(-1)).squeeze(-1)
    Rd = torch.log1p(((xh.conj() * xt).sum(-1).abs()) ** 2 / (S2D * (xh.abs() ** 2).sum(-1)))
    Gt = ((cht["b"].conj() * p).sum(-1).abs()) ** 2
    Gr = ((cht["b"].conj() * w).sum(-1).abs()) ** 2
    return Ru + Rd + (KAP / Nt * Gt / Pd + KAP / Nr * Gr) / rho, w, dict(Ru=Ru, Rd=Rd, Gt=Gt, Gr=Gr, si_res=si_res)


def csi_extra(nc_dB, ns_dB):
    return torch.stack([torch.as_tensor(nc_dB, dtype=DT), torch.as_tensor(ns_dB, dtype=DT)], 1).float() / 50.0


def make_csi_set(scen, n, seed, rho_range, nmse_c_range, nmse_si_range):
    g = torch.Generator().manual_seed(seed)
    sc = sample_scene(n, scen, g, rho_range); cht = gen_channels(sc, g)
    nc = nmse_c_range[0] + (nmse_c_range[1] - nmse_c_range[0]) * torch.rand(n, generator=g, dtype=DT)
    ns = nmse_si_range[0] + (nmse_si_range[1] - nmse_si_range[0]) * torch.rand(n, generator=g, dtype=DT)
    return dict(scene=sc, cht=cht, chh=estimate(cht, nc, ns, g), extra=csi_extra(nc, ns))


def train_online_csi(scen, steps, bs=512, lr=1e-3, rho_range=(0.1, 100.0), nmse_c_range=(-45.0, -10.0), nmse_si_range=(-90.0, -40.0),
                     seed=0, width=512, depth=3, backoff=True, val=None, eval_every=500, verbose=True):
    """Robust network: sees only ESTIMATED channels and the estimation quality (nmse levels), is trained on fresh random channels AND fresh random
    estimation errors every step, and is scored on the TRUE channels (loss = -F_true). Optionally learns a transmit-power back-off."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 54321)
    probe = sample_scene(2, scen, gen, rho_range); pc = gen_channels(probe, gen)
    D = make_features(pc, probe, csi_extra([0.0, 0.0], [0.0, 0.0]))[0].shape[1]
    net = Net(D, width, depth, True, backoff)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    if val is not None:
        Xv, bv, vdv, uuv = make_features(val["chh"], val["scene"], val["extra"])
    hist, best, best_state, t0, run = [], -1e9, None, time.time(), 0.0
    for it in range(1, steps + 1):
        sc = sample_scene(bs, scen, gen, rho_range); cht = gen_channels(sc, gen)
        nc = nmse_c_range[0] + (nmse_c_range[1] - nmse_c_range[0]) * torch.rand(bs, generator=gen, dtype=DT)
        ns = nmse_si_range[0] + (nmse_si_range[1] - nmse_si_range[0]) * torch.rand(bs, generator=gen, dtype=DT)
        chh = estimate(cht, nc, ns, gen)
        X, b, vd, uu = make_features(chh, sc, csi_extra(nc, ns))
        p, wr = net(X, b, vd, uu)
        F, _, _ = F_value_csi(p, wr, chh, cht, sc["rho"]); loss = -F.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * (-loss.item()) if it > 1 else -loss.item()
        if it % eval_every == 0 or it == steps:
            rec = dict(step=it, train_F=run, secs=time.time() - t0)
            if val is not None:
                with torch.no_grad():
                    pv, wv = net(Xv, bv, vdv, uuv); Fv, _, _ = F_value_csi(pv, wv, val["chh"], val["cht"], val["scene"]["rho"])
                rec["val_F"] = float(Fv.mean())
                if rec["val_F"] > best:
                    best, best_state = rec["val_F"], {k: v.clone() for k, v in net.state_dict().items()}
            hist.append(rec)
            if verbose:
                print(f"   step {it:6d}/{steps}  train F_true {run:7.3f}" + (f"  val F_true {rec['val_F']:7.3f}" if val is not None else "") + f"  ({rec['secs']:.0f}s)", flush=True)
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, hist


def score_bcd_csi(scene, chh, cht, sol):
    """F on the TRUE channels of BCD's answer, which was designed on the estimates"""
    out = []
    for i in range(len(scene["ang"])):
        cfg = cfg_for(scene["ang"][i].numpy(), scene["dist"][i].numpy()); rho = float(scene["rho"][i])
        Hu, Hd, Hr, Hsi = (cht[k][i].numpy() for k in ("Hu", "Hd", "Hr", "Hsi")); p, w = sol["p"][i], sol["w"][i]
        Ru = rate_ul(w, p, sol["wu"][i], Hu, Hr + Hsi, cfg.sigma2_u); Rd = rate_dl(sol["ud"][i], p, Hd, cfg.sigma2_d)
        Gt, Gr = beampattern_gains(p, w, cfg.target[0], cfg.Nt, cfg.Nr)
        out.append((math.log(2) * (Ru + Rd) + (KAP / cfg.Nt * Gt / cfg.Pd + KAP / cfg.Nr * Gr) / rho, Ru))
    a = np.array(out); return a[:, 0], a[:, 1]
