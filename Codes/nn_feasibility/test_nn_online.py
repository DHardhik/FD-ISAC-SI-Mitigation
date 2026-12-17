"""Quick checks that nn_online.py matches the numpy model of Main_Codes.  usage: python test_nn_online.py"""
import sys, os, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np, torch
import nn_online as O
from ii_channels import rician as rician_np, draw_all
from iii_metrics import rate_ul, rate_dl, beampattern_gains
from iv_updates import update_ud


def test_generator_matches_numpy_model():
    gen = torch.Generator().manual_seed(1)
    th = torch.tensor([20.0, -35.0])
    # (1) LoS part identical to the numpy model (huge K kills the random part)
    G_t = O.rician(16, 2, th, th, 1e12, gen).numpy()
    for i in range(2):
        G_n = rician_np(16, 2, float(th[i]), float(th[i]), 1e12, np.random.default_rng(0))
        assert np.allclose(G_t[i], G_n, atol=1e-5), "LoS part differs from ii_channels.rician"
    # (2) random part: E|G_ij|^2 = 1 for any K, and the random part has the right power share
    G = O.rician(16, 16, torch.zeros(4000), torch.zeros(4000), 10.0, gen)
    assert abs((G.abs() ** 2).mean().item() - 1.0) < 0.01
    los = O.steer(torch.zeros(1), 16)[:, :, None] * O.steer(torch.zeros(1), 16).conj()[:, None, :]
    resid = (G - math.sqrt(10 / 11) * los).abs().pow(2).mean().item()
    assert abs(resid - 1 / 11) < 0.003, resid


def test_large_scale_and_si_scale_match_cfg():
    d = torch.tensor([10.0, 100.0, 7.0], dtype=torch.float64)
    assert np.allclose(O.large_scale(d).numpy(), [O.C0.eta_comm(10.0), O.C0.eta_comm(100.0), O.C0.eta_comm(7.0)], rtol=1e-9)
    gen = torch.Generator().manual_seed(2)
    sc = O.sample_scene(4000, "A", gen); ch = O.gen_channels(sc, gen)
    p = torch.randn(4000, O.Nt, dtype=torch.complex128); p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(O.Pd)
    si_pow = ((ch["Hsi"] @ p.unsqueeze(-1)).abs() ** 2).mean().item()      # per-antenna SI power for unstructured p
    expect = O.C0.sigma2_u * 10 ** 6
    assert 0.8 < si_pow / expect < 1.25, si_pow / expect                    # SI = 60 dB above noise (LoS makes it vary a little)


def test_scenes_respect_constraints():
    gen = torch.Generator().manual_seed(3)
    sc = O.sample_scene(2000, "C", gen, rho_range=(0.1, 100))
    a = sc["ang"]
    assert (a.abs() >= 8).all() and (a.abs() <= 70).all()
    assert ((a[:, 0] - a[:, 1]).abs() >= 12).all() and ((a[:, 0] - a[:, 2]).abs() >= 12).all() and ((a[:, 1] - a[:, 2]).abs() >= 12).all()
    assert (sc["dist"][:, 0] >= 5).all() and (sc["dist"][:, 0] <= 20).all() and (sc["dist"][:, 1] >= 50).all() and (sc["dist"][:, 1] <= 150).all()
    assert sc["rho"].min() >= 0.1 - 1e-9 and sc["rho"].max() <= 100 + 1e-9


def test_F_matches_numpy_metrics_and_null_is_exact():
    gen = torch.Generator().manual_seed(4)
    sc = O.sample_scene(6, "C", gen, rho_range=(0.1, 100)); ch = O.gen_channels(sc, gen)
    p = torch.randn(6, O.Nt, dtype=torch.complex128); p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(O.Pd)
    wr = torch.randn(6, O.Nt, dtype=torch.complex128)
    F, w, _ = O.F_value(p, wr, ch, sc["rho"])
    for i in range(6):
        cfg = O.cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy())
        Hu, Hd, Hr, Hsi = (ch[k][i].numpy() for k in ("Hu", "Hd", "Hr", "Hsi")); pi, wi = p[i].numpy(), w[i].numpy()
        assert abs(np.vdot(wi, Hsi @ pi)) < 1e-9 * np.linalg.norm(Hsi @ pi), "SI null not exact"
        g = Hu.conj().T @ wi; wu = np.sqrt(cfg.Pu) * g / np.linalg.norm(g); ud = update_ud(pi, Hd, cfg.sigma2_d)
        Ru = rate_ul(wi, pi, wu, Hu, Hr + Hsi, cfg.sigma2_u); Rd = rate_dl(ud, pi, Hd, cfg.sigma2_d)
        Gt, Gr = beampattern_gains(pi, wi, cfg.target[0], cfg.Nt, cfg.Nr)
        Fn = math.log(2) * (Ru + Rd) + (O.KAP / cfg.Nt * Gt / cfg.Pd + O.KAP / cfg.Nr * Gr) / float(sc["rho"][i])
        assert abs(Fn - F[i].item()) < 1e-6 * max(1, abs(Fn)), (Fn, F[i].item())


def test_F_independent_of_SI_level():
    gen = torch.Generator().manual_seed(5)
    sc = O.sample_scene(8, "B", gen)
    g1 = torch.Generator().manual_seed(9); g2 = torch.Generator().manual_seed(9)
    c1 = O.gen_channels(sc, g1, si_dB=40.0); c2 = O.gen_channels(sc, g2, si_dB=60.0)
    p = torch.randn(8, O.Nt, dtype=torch.complex128); p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(O.Pd)
    wr = torch.randn(8, O.Nt, dtype=torch.complex128)
    F1, _, _ = O.F_value(p, wr, c1, sc["rho"]); F2, _, _ = O.F_value(p, wr, c2, sc["rho"])
    assert torch.allclose(F1, F2, atol=1e-8), "with an exact null F must not depend on the SI power"


def test_model_forward_and_gradients():
    gen = torch.Generator().manual_seed(6)
    sc = O.sample_scene(16, "C", gen, rho_range=(0.1, 100)); ch = O.gen_channels(sc, gen)
    X, b, vd, uu = O.make_features(ch, sc)
    net = O.Net(X.shape[1]); p, wr = net(X, b, vd, uu)
    assert p.shape == (16, O.Nt) and torch.allclose(p.abs().pow(2).sum(-1), torch.full((16,), O.Pd, dtype=torch.float64))
    F, _, _ = O.F_value(p, wr, ch, sc["rho"]); (-F.mean()).backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())


def test_csi_reduces_to_F_and_residual_SI_scales():
    gen = torch.Generator().manual_seed(7)
    sc = O.sample_scene(4000, "B", gen); cht = O.gen_channels(sc, gen)
    p = torch.randn(4000, O.Nt, dtype=torch.complex128); p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(O.Pd)
    wr = torch.randn(4000, O.Nt, dtype=torch.complex128)
    F0, _, _ = O.F_value(p, wr, cht, sc["rho"]); F1, _, _ = O.F_value_csi(p, wr, cht, cht, sc["rho"])
    assert torch.allclose(F0, F1, atol=1e-8), "F_value_csi must equal F_value for perfect estimates"
    chh = O.estimate(cht, float("-inf"), float("-inf"), gen)
    assert torch.allclose(chh["Hsi"], cht["Hsi"]) and torch.allclose(chh["Hu"], cht["Hu"])
    # leftover SI power relative to noise: E|w^H E p|^2 = nmse * eta_si * Pd = nmse * noise * 10^(SI/10)
    for nm in (-50.0, -40.0):
        chh = O.estimate(cht, float("-inf"), nm, gen)
        _, _, pc = O.F_value_csi(p, wr, chh, cht, sc["rho"])
        ratio = pc["si_res"].mean().item() / (O.S2U * 10 ** 6 * 10 ** (nm / 10))
        assert 0.8 < ratio < 1.25, (nm, ratio)
    # estimation error power on the user channels = nmse (in unit-variance units)
    chh = O.estimate(cht, -20.0, -60.0, gen)
    assert abs(((chh["Gu"] - cht["Gu"]).abs() ** 2).mean().item() - 0.01) < 0.001


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
    print("all checks passed")
