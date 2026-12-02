"""Simulasi peluang playoff (Monte Carlo), tanpa UI.
Tie-break (sama dengan versi lama): menang seri → selisih game → selisih game H2H antar tim yang seri → acak."""
import json, math, os
import numpy as np, pandas as pd
import parsing

DEFAULT_BRACKETS = [{"start": 1, "end": 2, "name": "Upper Bracket"},
                    {"start": 3, "end": 6, "name": "Play-in"},
                    {"start": 7, "end": 9, "name": "Eliminated"}]


def load_config(tournament):
    """Baca configs/<Nama_Turnamen>.json (format yang sama dengan versi lama) atau pakai default."""
    cfg = {"format": "single_table", "groups": {}, "brackets": DEFAULT_BRACKETS}
    path = os.path.join("configs", f"{tournament.replace(' ', '_')}.json")
    try:
        with open(path, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if k in cfg and v})
    except (OSError, json.JSONDecodeError):
        pass
    return cfg


def _finished(m):
    return str(m.get("finished", "")).lower() in ("1", "true")


def split_matches(matches):
    """Pisahkan seri yang sudah/belum dimainkan. played=(A,B,pemenang 0/1/2,game A,game B); unplayed=(A,B,tanggal,bestof)."""
    played, unplayed, teams = [], [], set()
    for m in matches:
        o = [parsing.normalize_team(x.get("name")) for x in m.get("match2opponents", [])]
        if len(o) < 2 or not o[0] or not o[1] or "TBD" in (o[0].upper(), o[1].upper()):
            continue
        teams.update(o[:2])
        w = str(m.get("winner", ""))
        if w in ("1", "2") or (_finished(m) and w == "0"):
            s = [0, 0]
            for g in m.get("match2games", []):
                gw = str(g.get("winner"))
                if gw in ("1", "2"):
                    s[int(gw) - 1] += 1
            played.append((o[0], o[1], int(w), s[0], s[1]))
        elif not _finished(m):
            try:
                bo = int(m.get("bestof") or 3)
            except (TypeError, ValueError):
                bo = 3
            unplayed.append((o[0], o[1], str(m.get("date") or ""), bo))
    return sorted(teams), played, unplayed


def _base(teams, played):
    n = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    W, L, GW, GL = (np.zeros(n, int) for _ in range(4))
    Dp = np.zeros((n, n), int)
    for a, b, w, sa, sb in played:
        i, j = ix[a], ix[b]
        GW[i] += sa; GL[i] += sb; GW[j] += sb; GL[j] += sa
        Dp[i, j] += sa - sb; Dp[j, i] += sb - sa
        if w == 1: W[i] += 1; L[j] += 1
        elif w == 2: W[j] += 1; L[i] += 1
    return ix, W, L, GW, GL, Dp


def _order(W, D, Hm, Dp, tie):
    n = len(W)
    key = W * 10000 + D
    order = np.argsort(-key, kind="stable")
    out, i = [], 0
    while i < n:
        j = i
        while j + 1 < n and key[order[j + 1]] == key[order[i]]:
            j += 1
        g = order[i:j + 1]
        if len(g) > 1:  # H2H antar tim yang seri, lalu acak
            sub = (Dp[np.ix_(g, g)] + Hm[np.ix_(g, g)]).sum(1)
            g = g[np.lexsort((tie[g], -sub))]
        out.extend(g.tolist())
        i = j + 1
    return out


def standings(teams, played):
    ix, W, L, GW, GL, Dp = _base(teams, played)
    D = GW - GL
    o = _order(W, D, np.zeros_like(Dp), Dp, np.zeros(len(teams)))
    return pd.DataFrame({"Rank": range(1, len(o) + 1), "Team": [teams[i] for i in o],
                         "Seri (M-K)": [f"{W[i]}-{L[i]}" for i in o],
                         "Game (M-K)": [f"{GW[i]}-{GL[i]}" for i in o], "Selisih": [int(D[i]) for i in o]})


def outcome_table(bo, p):
    """[(kode, game A, game B, peluang)]; BO2 boleh seri 1-1. Peluang memakai binomial, bukan seragam."""
    q = 1 - p
    if bo == 2:
        return [("A20", 2, 0, p * p), ("DRAW", 1, 1, 2 * p * q), ("B20", 0, 2, q * q)]
    need, rows = bo // 2 + 1, []
    for l in range(need):
        c = math.comb(need - 1 + l, l)
        rows.append((f"A{need}{l}", need, l, c * p ** need * q ** l))
        rows.append((f"B{need}{l}", l, need, c * q ** need * p ** l))
    return rows


def outcome_labels(a, b, bo):
    lab = [("Acak", "random"), (f"{a} menang (skor acak)", "A*"), (f"{b} menang (skor acak)", "B*")]
    for code, wa, wb, _ in outcome_table(bo if bo in (1, 2, 3, 5, 7) else 3, .5):
        lab.append(("Seri 1-1" if code == "DRAW" else f"{a if code[0] == 'A' else b} menang {max(wa, wb)}-{min(wa, wb)}", code))
    return lab


def simulate(teams, played, unplayed, forced, n_sim=5000, mode="strength", seed=0):
    """Return matriks [tim, peringkat-1] berisi jumlah simulasi."""
    n = len(teams)
    ix, W0, L0, GW, GL, Dp = _base(teams, played)
    rng = np.random.default_rng(seed)
    W, D = np.tile(W0, (n_sim, 1)), np.tile(GW - GL, (n_sim, 1))
    H = np.zeros((n_sim, n, n), np.int16)
    rate = (GW + 3) / (GW + GL + 6)  # win rate game yang dihaluskan
    for a, b, dt, bo in unplayed:
        if a not in ix or b not in ix:
            continue
        i, j = ix[a], ix[b]
        ra, rb = rate[i], rate[j]
        p = .5 if mode == "even" else ra * (1 - rb) / (ra * (1 - rb) + rb * (1 - ra))  # log5
        rows = outcome_table(bo if bo in (1, 2, 3, 5, 7) else 3, p)
        pr = np.array([r[3] for r in rows])
        code = forced.get((a, b, dt), "random")
        if code != "random":
            mask = np.array([r[0] == code or (code in ("A*", "B*") and r[0][0] == code[0]) for r in rows])
            if mask.any():
                pr = np.where(mask, pr, 0)
        k = rng.choice(len(rows), size=n_sim, p=pr / pr.sum())
        t = np.array([[r[0][0] == "A", r[0][0] == "B", r[1] - r[2]] for r in rows], int)[k]
        W[:, i] += t[:, 0]; W[:, j] += t[:, 1]
        D[:, i] += t[:, 2]; D[:, j] -= t[:, 2]
        H[:, i, j] += t[:, 2]; H[:, j, i] -= t[:, 2]
    tie, ranks = rng.random((n_sim, n)), np.zeros((n, n), int)
    for s in range(n_sim):
        for pos, t in enumerate(_order(W[s], D[s], H[s], Dp, tie[s])):
            ranks[t, pos] += 1
    return ranks


def result_table(teams, ranks, n_sim, brackets, current):
    n, pos = len(teams), np.arange(1, len(teams) + 1)
    df = pd.DataFrame({"Team": teams, "Rank sekarang": [current[t] for t in teams],
                       "Rata-rata rank": (ranks * pos).sum(1) / n_sim,
                       "Terbaik": [int(np.nonzero(r)[0].min() + 1) for r in ranks],
                       "Terburuk": [int(np.nonzero(r)[0].max() + 1) for r in ranks]})
    for b in brackets:
        s, e = int(b["start"]), min(int(b.get("end") or n), n)
        df[f"{b['name']} (%)"] = ranks[:, s - 1:e].sum(1) / n_sim * 100
    return df.sort_values("Rata-rata rank").reset_index(drop=True)
