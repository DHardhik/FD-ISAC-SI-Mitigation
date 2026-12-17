"""Training and loading of the networks used for the penalty comparison.
  exact : the SI null is enforced by projection (as in the paper)
  pen   : no projection; the loss adds the paper-style penalty mu * |w^H Hsi p|^2 / noise instead
usage: python nn_paperfigs.py exact|pen MU STEPS TAG      -> net_v3_TAG.pt
The paper's penalty network (mu = 1e3, 8000 steps) is included as net_v3_pen_mu1e3_long.pt."""
import os, sys, time, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":
    import torch
    import nn_online as O

RHO_WIDE = (0.01, 1e4)
SI_RANGE = (20.0, 60.0)


def set_si(ch, si_dB):
    """per-sample SI power (dB above noise): rescale Hsi"""
    esi = torch.sqrt(O.S2U * torch.pow(10.0, torch.as_tensor(si_dB, dtype=O.DT) / 10) / O.Pd).expand(len(ch["b"]))
    out = dict(ch); out["esi"] = esi; out["Hsi"] = esi[:, None, None] * ch["Gsi"]
    return out


def F_pen(p, wraw, ch, rho, mu):
    """physical score (leak counted as interference, no projection) minus the paper-style penalty"""
    Hu, Hd, Hr, Hsi, b = (ch[k] for k in ("Hu", "Hd", "Hr", "Hsi", "b"))
    w = wraw / wraw.abs().pow(2).sum(-1, keepdim=True).sqrt()
    s = (Hsi @ p.unsqueeze(-1)).squeeze(-1)
    g = (Hu.conj().transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1)
    echo = ((w.conj() * (Hr @ p.unsqueeze(-1)).squeeze(-1)).sum(-1).abs()) ** 2
    si = ((w.conj() * s).sum(-1).abs()) ** 2
    Ru = torch.log1p(O.Pu * (g.abs() ** 2).sum(-1) / (O.S2U + echo + si))
    Rd = torch.log1p(((Hd @ p.unsqueeze(-1)).abs() ** 2).sum((-1, -2)) / O.S2D)
    Gt = ((b.conj() * p).sum(-1).abs()) ** 2; Gr = ((b.conj() * w).sum(-1).abs()) ** 2
    Fphys = Ru + Rd + (O.KAP / O.Nt * Gt / O.Pd + O.KAP / O.Nr * Gr) / rho
    return Fphys - mu * si / O.S2U, Fphys, si


def _rand_si(n, gen):
    return SI_RANGE[0] + (SI_RANGE[1] - SI_RANGE[0]) * torch.rand(n, generator=gen, dtype=O.DT)


def train_pen(steps, mu, seed=0, bs=512, lr=1e-3, eval_every=500, verbose=True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 999)
    gv = torch.Generator().manual_seed(777)
    sv = O.sample_scene(500, "C", gv, RHO_WIDE); chv = set_si(O.gen_channels(sv, gv), _rand_si(500, gv))
    Xv, bv, vdv, uuv = O.make_features(chv, sv, (chv["esi"] * 0 + 1)[:, None].float())      # shape probe only
    sidv = 10 * torch.log10(chv["esi"] ** 2 * O.Pd / O.S2U)
    Xv, bv, vdv, uuv = O.make_features(chv, sv, (sidv / 60)[:, None].float())
    net = O.Net(Xv.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, hist, t0, run = -1e18, None, [], time.time(), 0.0
    for it in range(1, steps + 1):
        sc = O.sample_scene(bs, "C", gen, RHO_WIDE); si_dB = _rand_si(bs, gen); ch = set_si(O.gen_channels(sc, gen), si_dB)
        X, b, vd, uu = O.make_features(ch, sc, (si_dB / 60)[:, None].float())
        p, wr = net(X, b, vd, uu)
        F, Fphys, si = F_pen(p, wr, ch, sc["rho"], mu); loss = -F.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % eval_every == 0 or it == steps:
            with torch.no_grad():
                pv, wv = net(Xv, bv, vdv, uuv); Fv, Fpv, siv = F_pen(pv, wv, chv, sv["rho"], mu)
            sup = float(10 * torch.log10(torch.median(siv) / O.S2U))
            rec = dict(step=it, val_Fpen=float(Fv.mean()), val_Fphys=float(Fpv.mean()), median_leak_re_noise_dB=sup, secs=time.time() - t0)
            hist.append(rec)
            if rec["val_Fpen"] > best:
                best, best_state = rec["val_Fpen"], {k: v.clone() for k, v in net.state_dict().items()}
            if verbose:
                print(f"   step {it:5d}/{steps} val F(physical) {rec['val_Fphys']:7.2f}  val F-penalty {rec['val_Fpen']:10.2f}  median leftover leak {sup:7.1f} dB re noise  ({rec['secs']:.0f}s)", flush=True)
    net.load_state_dict(best_state)
    return net, hist


def load_net(path):
    a = torch.load(path, weights_only=False)
    net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval()
    return net, a


def design(net, ch, sc, kind, extra=None):
    """returns (p, w) as torch tensors; kind 'exact' projects w onto the SI null, 'pen' only normalises it"""
    with torch.no_grad():
        X, b, vd, uu = O.make_features(ch, sc, extra)
        p, wr = net(X, b, vd, uu)
        if kind == "exact":
            _, w, _ = O.F_value(p, wr, ch, sc["rho"])
        else:
            w = wr / wr.abs().pow(2).sum(-1, keepdim=True).sqrt()
    return p, w


def phys_np(Hu, Hd, Hr, Hsi, p, w, wu, ud, noise):
    """communication / SI metrics with the REAL leak counted, numpy. returns Ru, Rd (bits/s/Hz), residual SI (dB re noise, floor -300), SoI/SI (dB, cap 300)"""
    hp, sp = Hr @ p, Hsi @ p
    echo = abs(np.vdot(w, hp)) ** 2; si = abs(np.vdot(w, sp)) ** 2; sig = abs(np.vdot(w, Hu @ wu)) ** 2
    Ru = math.log2(1 + sig / (noise + echo + si)); Rd = math.log2(1 + abs(np.vdot(ud, Hd @ p)) ** 2 / (np.vdot(ud, ud).real * noise))
    res = max(10 * math.log10(max(si, 1e-300) / noise), -300.0)
    soi = min(10 * math.log10((echo + sig) / max(si, 1e-300)), 300.0)
    return Ru, Rd, res, soi


def mrt_mmse(Hu, Hd, p, w, Pu, sigma_d2):
    g = Hu.conj().T @ w; wu = math.sqrt(Pu) * g / np.linalg.norm(g)
    x = Hd @ p; ud = x / (np.vdot(x, x).real + sigma_d2)
    return wu, ud


if __name__ == "__main__":
    kind, mu, steps, tag = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    torch.set_num_threads(int(os.environ.get("NN_THREADS", "8")))
    t0 = time.time()
    if kind == "exact":
        gv = torch.Generator().manual_seed(777)
        sv = O.sample_scene(500, "C", gv, RHO_WIDE); val = dict(scene=sv, ch=O.gen_channels(sv, gv))
        net, hist = O.train_online("C", steps, rho_range=RHO_WIDE, seed=0, val=val, eval_every=500)
        D = O.make_features(val["ch"], val["scene"])[0].shape[1]
    else:
        net, hist = train_pen(steps, mu)
        gv = torch.Generator().manual_seed(1); sv = O.sample_scene(4, "C", gv, RHO_WIDE); chv = set_si(O.gen_channels(sv, gv), torch.full((4,), 60.0, dtype=O.DT))
        D = O.make_features(chv, sv, torch.ones(4, 1))[0].shape[1]
    torch.save(dict(state=net.state_dict(), D=D, kind=kind, mu=mu, steps=steps, hist=hist), os.path.join(HERE, f"net_v3_{tag}.pt"))
    print(f"saved net_v3_{tag}.pt  ({time.time()-t0:.0f}s)")
