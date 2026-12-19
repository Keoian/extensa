#!/usr/bin/env python3
"""Fit the EXTENSA_SPEC_ISO acceptance tables from EXTENSA_SPEC_TRACE files and evaluate them.

usage: python tools/spec_iso/fit_spec_iso.py [--out src/models/qwen4_moe/spec_iso_tables.inc] [--json report.json]
                                             TRACE.csv [TRACE.csv ...]

Traces should come from runs with EXTENSA_SPEC_TRACE_FULLV=1 (every slot verified, so each slot carries an
acceptance label whatever the rule would have chosen). Rows from SAM / suffix-cache / grammar rounds and rounds that
stopped on a drafted EOS are dropped.

Label: for draft slot j of the linear chain, an example exists when every slot < j was accepted; it is positive when
slot j was accepted too (conditional acceptance). Rounds where Branch B won count as slot 0 rejected.

Tables (per mode greedy / sampled T<=0.9 / sampled T>0.9 and per slot bucket 0, 1, 2, >=3), 24-point piecewise-linear
isotonic (non-decreasing) fits of the label against:
  pre:  greedy: draft_probs (top-1 prob of the slot's distribution); sampled: conf_exp = sum q^2.
  post: sampled: conf = q(drawn token).  greedy: same as pre.
Held-out check: requests are split 2:1 (train / test) by request order; the tables written are refitted on all data.
"""
import argparse, csv, json, math, sys
import numpy as np

# denser near 1: sampled conf_exp / conf pile up in 0.95..1 (a slot whose top-p support is one token has exactly 1.0)
X = np.array([0.000, 0.050, 0.100, 0.200, 0.300, 0.400, 0.500, 0.600, 0.700, 0.750, 0.800, 0.850,
              0.880, 0.910, 0.930, 0.950, 0.965, 0.975, 0.985, 0.990, 0.995, 0.998, 0.9995, 1.000])
NB = 4
MODES = ["greedy", "mid", "high"]
NS = 7


def mode_of(temp):
    if temp <= 0.0:
        return 0
    return 1 if temp <= 0.9 else 2


def load(paths):
    rounds = []
    req = -1
    for path in paths:
        prev_pos, prev_temp = None, None
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                pos, temp = int(r["pos"]), float(r["temp"])
                if prev_pos is None or pos < prev_pos or temp != prev_temp:
                    req += 1
                prev_pos, prev_temp = pos, temp
                d = dict(file=path, req=req, temp=temp, pos=pos, stoch=int(r["stoch"]), ngram=int(r["ngram"]),
                         tree=int(r["tree"]), v_rule=int(r["v_rule"]), v_a=int(r["v_a"]), v_b=int(r["v_b"]),
                         n_draft=int(r["n_draft"]), matched=int(r["matched"]), win_branch=int(r["win_branch"]),
                         eos=int(r["eos"]), verify_ms=float(r["verify_ms"]), cpu_ms=float(r["cpu_ms"]),
                         draft_ms=float(r["draft_ms"]))
                for k in ("cm_draft_ms", "cm_fixed_ms", "cm_var_ms"):
                    d[k] = float(r[k]) if k in r else float("nan")
                for nm in ("dp", "conf", "cexp", "calq", "ratio"):
                    d[nm] = [float(r[f"{nm}{j}"]) for j in range(NS)]
                d["mode"] = mode_of(temp)
                d["mA"] = d["matched"] if d["win_branch"] == 0 else 0
                rounds.append(d)
    return rounds


def usable(d):
    return d["ngram"] == 0 and d["eos"] == 0 and d["n_draft"] >= 1 and (d["mode"] == 0) == (d["stoch"] == 0)


def pre_feat(d, j):
    return d["dp"][j] if d["mode"] == 0 else d["cexp"][j]


def post_feat(d, j):
    return d["dp"][j] if d["mode"] == 0 else d["conf"][j]


def examples(rounds, mode, bucket, feat):
    xs, ys = [], []
    for d in rounds:
        if d["mode"] != mode:
            continue
        for j in range(min(d["n_draft"], NS)):
            if min(j, NB - 1) != bucket:
                continue
            if d["mA"] < j:
                break
            xs.append(feat(d, j))
            ys.append(1.0 if d["mA"] > j else 0.0)
    return np.array(xs), np.array(ys)


def pava(x, y):
    """Weighted pool-adjacent-violators on (x, y); equal x values are pooled first (a feature that is often exactly
    1.0 would otherwise be split into several blocks at the same x)."""
    ux, inv = np.unique(x, return_inverse=True)
    uw = np.bincount(inv).astype(float)
    uy = np.bincount(inv, weights=y) / uw
    bx, by, bw = [], [], []
    for xi, yi, wi in zip(ux, uy, uw):
        bx.append(xi * wi); by.append(yi * wi); bw.append(wi)
        while len(bw) > 1 and by[-2] / bw[-2] > by[-1] / bw[-1]:
            bx[-2] += bx[-1]; by[-2] += by[-1]; bw[-2] += bw[-1]
            bx.pop(); by.pop(); bw.pop()
    bw = np.array(bw)
    return np.array(bx) / bw, np.array(by) / bw, bw


def fit_table(x, y, prior=None):
    if len(x) < 30:
        return prior if prior is not None else X.copy()
    bx, by, bw = pava(x, y)
    # merge small blocks (end blocks of a few samples otherwise pin the table to 0 or 1); merging neighbours of a
    # monotone sequence keeps it monotone
    min_w = max(40.0, 0.01 * len(x))
    bx, by, bw = list(bx), list(by), list(bw)
    i = 0
    while len(bw) > 1 and i < len(bw):
        if bw[i] >= min_w:
            i += 1
            continue
        j = i + 1 if (i == 0 or (i + 1 < len(bw) and bw[i + 1] < bw[i - 1])) else i - 1
        a, b = min(i, j), max(i, j)
        w = bw[a] + bw[b]
        by[a] = (by[a] * bw[a] + by[b] * bw[b]) / w
        bx[a] = (bx[a] * bw[a] + bx[b] * bw[b]) / w
        bw[a] = w
        del bx[b], by[b], bw[b]
        i = a
    t = np.interp(X, np.array(bx), np.array(by))
    t = np.clip(np.maximum.accumulate(t), 0.0, 1.0)
    return t


def lookup(t, x):
    return float(np.interp(min(max(x, 0.0), 1.0), X, t))


def fit_all(rounds):
    tabs = []
    for m in range(3):
        pre, post = [], []
        for b in range(NB):
            pre.append(fit_table(*examples(rounds, m, b, pre_feat)))
            post.append(pre[-1] if m == 0 else fit_table(*examples(rounds, m, b, post_feat)))
        tabs.append(dict(pre=pre, post=post))
    return tabs


def metrics(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return {}
    ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    br = float(np.mean((p - y) ** 2))
    bins = np.minimum((p * 10).astype(int), 9)
    ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any():
            ece += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return dict(n=int(len(y)), logloss=round(ll, 4), brier=round(br, 4), ece=round(float(ece), 4),
                mean_p=round(float(p.mean()), 4), rate=round(float(y.mean()), 4))


def cur_slot_q(d, j):
    q = d["calq"][j]
    if d["mode"] > 0 and j == 0:  # stochastic slot-0 floor in choose_verify_window
        q = max(q, min(max(d["dp"][0], 0.02), 0.99))
    return q


def evaluate(train, test, tabs):
    """Calibration of the survival estimate the rule uses at slot k: P(slots 0..k all accepted | info at decision k).
    current: prod_{i<=k} calibrated_slot_prob;  iso: prod_{i<k} post_i * pre_k."""
    out = {}
    for m in range(3):
        cur_p, iso_p, ys, slot_cur, slot_iso, slot_y = [], [], [], [], [], []
        for d in test:
            if d["mode"] != m:
                continue
            sc, si = 1.0, 1.0
            for k in range(min(d["n_draft"], NS)):
                b = min(k, NB - 1)
                qc = cur_slot_q(d, k)
                qi = lookup(tabs[m]["pre"][b], pre_feat(d, k))
                cur_p.append(sc * qc); iso_p.append(si * qi); ys.append(1.0 if d["mA"] > k else 0.0)
                if d["mA"] >= k:
                    slot_cur.append(qc); slot_iso.append(qi); slot_y.append(1.0 if d["mA"] > k else 0.0)
                sc *= qc
                si *= lookup(tabs[m]["post"][b], post_feat(d, k))
        if ys:
            out[MODES[m]] = dict(survival_current=metrics(cur_p, ys), survival_iso=metrics(iso_p, ys),
                                 slot_current=metrics(slot_cur, slot_y), slot_iso=metrics(slot_iso, slot_y))
    return out


# ---- policy simulation (tokens(W) = 1 + min(accepted, W - 1); step time from the logged cost model) ----
def predict_step_ms(d, W):
    fixed, var, dov = d["cm_fixed_ms"], d["cm_var_ms"], d["cm_draft_ms"]
    if W <= 1:
        return max(0.1, fixed)
    n_tiles = (W + 7) // 8
    gpu_fixed = fixed * (1.0 + 0.65 * (n_tiles - 1))
    gpu_lin = 0.015 * fixed * (W - 2)
    return max(0.1, dov + gpu_fixed + gpu_lin + var * W ** 0.75)


def iso_window(d, tabs, sigma, min_v=2, max_V=8):
    m = d["mode"]
    n = max_V - 1
    w_min = min(max(min_v, 2), max_V)
    pre = lambda k: lookup(tabs[m]["pre"][min(k, NB - 1)], pre_feat(d, k))
    post = lambda k: lookup(tabs[m]["post"][min(k, NB - 1)], post_feat(d, k))
    if m == 0:
        cum, e, best, bw = 1.0, 1.0, -1.0, w_min
        for W in range(2, max_V + 1):
            cum *= pre(W - 2); e += cum
            if W >= w_min:
                r = e / predict_step_ms(d, W)
                if r > best:
                    best, bw = r, W
        return bw
    cum, e_cur, W = 1.0, 1.0, 1
    for k in range(n):
        b = pre(k)
        if k + 2 > w_min:
            cur = e_cur / predict_step_ms(d, W)
            s = cum * b; e = e_cur + s; best = e / predict_step_ms(d, k + 2)
            for j in range(k + 1, n):
                s *= min(max(sigma[j], 0.02), 0.98); e += s
                best = max(best, e / predict_step_ms(d, j + 2))
            if best <= cur:
                break
        W = k + 2
        cum *= post(k); e_cur += cum
    return W


def simulate(test, tabs, min_v=2):
    res = {}
    for m in range(3):
        rs = [d for d in test if d["mode"] == m and d["tree"] == 0 and d["n_draft"] == 7 and
              not math.isnan(d["cm_fixed_ms"])]
        if not rs:
            continue
        # live sigma: per-slot conditional acceptance EMA over the request (alpha 0.08), like SpecCostModel
        pol = {"current": [], "iso": [], "ideal": []}
        for V in range(2, 9):
            pol[f"fixed{V}"] = []
        sigma = [0.65] * 8
        last_req = None
        for d in rs:
            if d["req"] != last_req:
                sigma = [0.65] * 8; last_req = d["req"]
            acc = d["mA"]
            def tk(W):
                return 1 + min(acc, W - 1), predict_step_ms(d, W)
            pol["current"].append(tk(d["v_rule"]))
            pol["iso"].append(tk(iso_window(d, tabs, sigma, min_v)))
            pol["ideal"].append(tk(min(acc + 2, 8)))
            for V in range(2, 9):
                pol[f"fixed{V}"].append(tk(V))
            for j in range(min(acc + 1, 7)):
                sigma[j] = 0.92 * sigma[j] + 0.08 * (1.0 if acc > j else 0.0)
        r = {}
        for k, v in pol.items():
            t = sum(a for a, _ in v); ms = sum(b for _, b in v)
            r[k] = dict(tok_per_round=round(t / len(v), 3), ms_per_round=round(ms / len(v), 2),
                        tok_per_s=round(1000.0 * t / ms, 2))
        r["rounds"] = len(rs)
        res[MODES[m]] = r
    return res


def write_inc(path, tabs, info):
    f = lambda v: ", ".join("%.4ff" % x for x in v)
    lines = ["// Generated by tools/spec_iso/fit_spec_iso.py -- do not edit by hand.",
             "// " + info,
             "const float kSpecIsoX[kSpecIsoPoints] = {%s};" % f(X),
             "const SpecIsoModeTables kSpecIsoTables[kSpecIsoModes] = {"]
    for m in range(3):
        lines.append("    {  // " + MODES[m])
        for part in ("pre", "post"):
            lines.append("        {")
            for b in range(NB):
                lines.append("            {%s}," % f(tabs[m][part][b]))
            lines.append("        },")
        lines.append("    },")
    lines.append("};")
    open(path, "w", newline="\n").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--min-v", type=int, default=2)
    a = ap.parse_args()
    rounds = [d for d in load(a.traces) if usable(d)]
    reqs = sorted({d["req"] for d in rounds})
    test_reqs = set()
    for m in range(3):  # every third request of each mode is held out
        test_reqs |= set(sorted({d["req"] for d in rounds if d["mode"] == m})[2::3])
    train = [d for d in rounds if d["req"] not in test_reqs]
    test = [d for d in rounds if d["req"] in test_reqs]
    counts = {MODES[m]: sum(1 for d in rounds if d["mode"] == m) for m in range(3)}
    print("rounds by mode:", counts, "requests:", len(reqs))
    tabs_tr = fit_all(train)
    report = dict(rounds=counts, requests=len(reqs), heldout=evaluate(train, test, tabs_tr),
                  sim_heldout=simulate(test, tabs_tr, a.min_v))
    print(json.dumps(report, indent=1))
    tabs = fit_all(rounds)
    for m in range(3):
        for part in ("pre", "post"):
            for b in range(NB):
                print(MODES[m], part, b, " ".join("%.2f" % v for v in tabs[m][part][b]))
    if a.out:
        write_inc(a.out, tabs, "fitted on %d rounds (%s), %d requests" %
                  (len(rounds), ", ".join(f"{k} {v}" for k, v in counts.items()), len(reqs)))
    if a.json:
        report["tables"] = {MODES[m]: {p: [list(map(float, t)) for t in tabs[m][p]] for p in ("pre", "post")}
                            for m in range(3)}
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
