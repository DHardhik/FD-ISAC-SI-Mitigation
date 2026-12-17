"""Trains the N = 16 network with three more seeds and checks that the results barely change.
usage: NN_NT=16 python w15_seeds.py      -> w14_results/seeds_N16.json, net_w14_N16_seed{1,2,3}.pt"""
import os, sys, math, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np, torch
import nn_online as O
import paper_figs as PF
import w14_run as W
from w15_review import score

O.make_features = W.feats_nogsi
torch.set_num_threads(8)
N = O.Nt
nets = {}
a = torch.load(os.path.join(HERE, f"net_w14_N{N}.pt"), weights_only=False); n0 = O.Net(a["D"]); n0.load_state_dict(a["state"]); n0.eval(); nets[0] = n0
gv = torch.Generator().manual_seed(777)
sv = O.sample_scene(500, "C", gv, W.RHO_WIDE); val = dict(scene=sv, ch=O.gen_channels(sv, gv))   # same validation set as w14_run
for s in (1, 2, 3):
    path = os.path.join(HERE, f"net_w14_N{N}_seed{s}.pt")
    if os.path.exists(path):
        b = torch.load(path, weights_only=False); net = O.Net(b["D"]); net.load_state_dict(b["state"])
    else:
        t0 = time.time()
        net, hist = O.train_online("C", 4000, rho_range=W.RHO_WIDE, seed=s, val=val, eval_every=250, verbose=False)
        torch.save(dict(state=net.state_dict(), D=O.make_features(val["ch"], val["scene"])[0].shape[1], seed=s, seconds=time.time() - t0), path)
        print(f"seed {s} trained in {time.time()-t0:.0f}s", flush=True)
    net.eval(); nets[s] = net

D = np.load(os.path.join(W.OUTD, f"review_N{N}_designs.npz"))
sc0, ch0 = PF.paper_scene(200, 60, 1060)
gen = torch.Generator().manual_seed(424242)
scB = O.sample_scene(500, "C", gen, (0.1, 100.0)); chB = O.gen_channels(scB, gen)
assert np.allclose(scB["rho"].numpy(), D["B_rho"]), "random scenarios differ from Table I"
Fpga = D["B_PGA_F"]
out = {}
for s, net in nets.items():
    r = {}
    for rho in (0.1, 1.0, 10.0, float("inf")):
        sc = dict(sc0); sc["rho"] = torch.full((200,), W.RHO_INF_NN if math.isinf(rho) else rho, dtype=O.DT)
        with torch.no_grad():
            X, b, vd, uu = O.make_features(ch0, sc); p, wr = net(X, b, vd, uu)
        m = score(p.numpy(), wr.numpy(), ch0, torch.full((200,), rho, dtype=O.DT))
        r["inf" if math.isinf(rho) else f"{rho:g}"] = dict(F=float(m["F"].mean()), sr=float(m["sr"].mean()))
    with torch.no_grad():
        X, b, vd, uu = O.make_features(chB, scB); p, wr = net(X, b, vd, uu)
    m = score(p.numpy(), wr.numpy(), chB, scB["rho"])
    r["random"] = dict(F=float(m["F"].mean()), sr=float(m["sr"].mean()), gap_pga_pct=float(np.mean(100 * (Fpga - m["F"]) / Fpga)))
    out[s] = r
    print(f"seed {s}: " + ", ".join(f"{k}: F {v['F']:.2f} SR {v['sr']:.2f}" for k, v in r.items()) + f", gap to PGA {r['random']['gap_pga_pct']:.2f}%", flush=True)
summ = {}
for k in out[0]:
    for q in out[0][k]:
        v = np.array([out[s][k][q] for s in out]); summ[f"{k}_{q}"] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()))
json.dump(dict(per_seed=out, summary=summ), open(os.path.join(W.OUTD, f"seeds_N{N}.json"), "w"), indent=1)
print(json.dumps(summ, indent=0))
