"""Simulasi peluang playoff (Monte Carlo), tanpa UI.
Tie-break (sama dengan versi lama): menang seri → selisih game → selisih game H2H antar tim yang seri → acak."""
import collections, json, math, os, re
import numpy as np, pandas as pd
import parsing

DEFAULT_BRACKETS = [{"start": 1, "end": 2, "name": "Upper Bracket"},
                    {"start": 3, "end": 6, "name": "Play-in"},
                    {"start": 7, "end": 9, "name": "Eliminated"}]


def load_config(tournament):
    """Baca configs/<Nama_Turnamen>.json (format yang sama dengan versi lama) atau pakai default."""
    cfg = {"format": "single_table", "groups": {}, "brackets": DEFAULT_BRACKETS, "stages": []}
    path = os.path.join("configs", f"{tournament.replace(' ', '_')}.json")
    try:
        with open(path, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if k in cfg and v})
    except (OSError, json.JSONDecodeError):
        pass
    return cfg


def _finished(m):
    return str(m.get("finished", "")).lower() in ("1", "true")


def _bo(m, s):
    try:
        return int(m.get("bestof"))
    except (TypeError, ValueError):
        return 2 if s == [1, 1] else max(3, 2 * max(s) - 1)


def split_matches(matches, cutoff=None, tz="UTC"):
    """Return (tim, played, unplayed, actual, full).
    cutoff: seri yang tanggalnya SETELAH cutoff diperlakukan belum dimainkan; hasil nyatanya ada di `actual`
    {(A,B,tanggal): (pemenang, game A, game B)}; `full` = semua seri selesai (untuk rank akhir nyata)."""
    played, unplayed, teams, actual, full = [], [], set(), {}, []
    cut = (pd.Timestamp(cutoff).tz_localize(tz, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
           if cutoff is not None else None)  # cutoff is local time in `tz`
    for m in matches:
        o = [parsing.normalize_team(x.get("name")) for x in m.get("match2opponents", [])]
        if len(o) < 2 or not o[0] or not o[1] or "TBD" in (o[0].upper(), o[1].upper()):
            continue
        teams.update(o[:2])
        w, dt = str(m.get("winner", "")), str(m.get("date") or "")
        if w in ("1", "2") or (_finished(m) and w == "0"):
            s = [0, 0]
            for g in m.get("match2games", []):
                gw = str(g.get("winner"))
                if gw in ("1", "2"):
                    s[int(gw) - 1] += 1
            rec = (o[0], o[1], int(w), s[0], s[1])
            full.append(rec)
            when = pd.to_datetime(dt, errors="coerce", utc=True)
            if cut is not None and pd.notna(when) and when > cut:
                unplayed.append((o[0], o[1], dt, _bo(m, s)))
                actual[(o[0], o[1], dt)] = rec[2:]
            else:
                played.append(rec)
        elif not _finished(m):
            try:
                bo = int(m.get("bestof") or 3)
            except (TypeError, ValueError):
                bo = 3
            unplayed.append((o[0], o[1], dt, bo))
    unplayed.sort(key=lambda u: u[2])
    return sorted(teams), played, unplayed, actual, full


def actual_code(res):
    w, sa, sb = res
    return "DRAW" if w == 0 else (f"A{sa}{sb}" if w == 1 else f"B{sb}{sa}")


def actual_label(a, b, res):
    return f"Actual result: {a} {res[1]}-{res[2]} {b}"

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


# ---------- league ranking rules (points rule + tie-break order from the Liquipedia standings) ----------
_SCOPES, _METRICS = ("full", "ml", "h2hlegacy"), ("points", "matchscore", "gamescore", "matchdiff", "gamediff")
_NOOP_TB = {"full.disqualified", "full.manual"}  # nothing to simulate
CLASSES = ("wb", "ws", "ls", "lb", "d")  # win without losing a game, other win, loss after winning a game, loss without winning one, draw
CLASS_TEXT = {"wb": "win without dropping a game", "ws": "other win", "ls": "loss after winning a game", "lb": "loss without winning a game", "d": "draw"}


def parse_tiebreakers(ids):
    """([(scope, metric), ...], [unsupported ids]). Scope 'full' = whole table, 'ml'/'h2hlegacy' = only matches between the tied teams."""
    crit, bad = [], []
    for i in ids or []:
        if i in _NOOP_TB:
            continue
        scope, _, metric = str(i).partition(".")
        if scope in _SCOPES and metric in _METRICS:
            crit.append((scope, metric))
        else:
            bad.append(i)
    return crit, bad


def _cls(w, own, opp, me):
    """Result class of a series for team `me` (1 = first team, 2 = second); w = winner code (0 = draw)."""
    if w == 0:
        return "d"
    return ("wb" if opp == 0 else "ws") if w == me else ("lb" if own == 0 else "ls")


def _pts(rule, cls):
    return rule[CLASSES.index(cls)] if rule else 0


def _arrays(teams, played, rule=None):
    """Totals and pairwise tables of the played series: W, L, GW, GL, P (n,) and Wm, Gm, Pm (n, n; row = team, column = opponent)."""
    n, ix = len(teams), {t: i for i, t in enumerate(teams)}
    W, L, GW, GL, P = (np.zeros(n, int) for _ in range(5))
    Wm, Gm, Pm = (np.zeros((n, n), int) for _ in range(3))
    for a, b, w, sa, sb in played:
        i, j = ix[a], ix[b]
        GW[i] += sa; GL[i] += sb; GW[j] += sb; GL[j] += sa
        Gm[i, j] += sa; Gm[j, i] += sb
        if w == 1: W[i] += 1; L[j] += 1; Wm[i, j] += 1
        elif w == 2: W[j] += 1; L[i] += 1; Wm[j, i] += 1
        pa, pb = _pts(rule, _cls(w, sa, sb, 1)), _pts(rule, _cls(w, sb, sa, 2))
        P[i] += pa; P[j] += pb; Pm[i, j] += pa; Pm[j, i] += pb
    return W, L, GW, GL, P, Wm, Gm, Pm


def _metric(A, g, scope, metric):
    W, L, GW, GL, P, Wm, Gm, Pm = A
    if scope == "full":
        return {"points": P, "matchscore": W, "gamescore": GW, "matchdiff": W - L, "gamediff": GW - GL}[metric][g]
    s = np.ix_(g, g)  # mini-league: only the matches between the tied teams
    if metric == "points": return Pm[s].sum(1)
    if metric == "matchscore": return Wm[s].sum(1)
    if metric == "gamescore": return Gm[s].sum(1)
    if metric == "matchdiff": return (Wm - Wm.T)[s].sum(1)
    return (Gm - Gm.T)[s].sum(1)


def _order_rule(A, crit, tie):
    """Team indices best to worst: apply each tie-break in turn to the teams still tied, then random."""
    groups = [list(range(len(tie)))]
    for scope, metric in crit:
        if all(len(g) == 1 for g in groups):
            break
        nxt = []
        for g in groups:
            if len(g) == 1:
                nxt.append(g)
                continue
            g = np.array(g)
            v = _metric(A, g, scope, metric)
            o = np.argsort(-v, kind="stable")
            g, v = g[o], v[o]
            s = 0
            for k in range(1, len(g) + 1):
                if k == len(g) or v[k] != v[s]:
                    nxt.append(g[s:k].tolist())
                    s = k
        groups = nxt
    return [t for g in groups for t in sorted(g, key=lambda x: tie[x])]


def _synced(played, pts, wins):
    """{team: points} for teams whose Liquipedia series wins equal the wins in our data. The standings snapshot can be hours old:
    a team that has played since then is left out, so a stale snapshot cannot hide the rule. Without `wins`, every team with points counts."""
    have = {t: int(round(v)) for t, v in (pts or {}).items() if v is not None and pd.notna(v)}
    if not wins or all(v is None for v in wins.values()):
        return have
    ours = {}
    for a, b, w, sa, sb in played:
        ours[a] = ours.get(a, 0) + (w == 1)
        ours[b] = ours.get(b, 0) + (w == 2)
    return {t: v for t, v in have.items() if wins.get(t) is not None and int(wins[t]) == ours.get(t, 0)}


def infer_points_rule(played, pts, max_miss=.25, wins=None):
    """Points per result class, found by matching the points in the Liquipedia standings with the played series.
    Returns {"rule": (wb, ws, ls, lb, d), "fit": (teams matched, teams), "ambiguous": bool} or None when no rule fits well enough."""
    have = _synced(played, pts, wins)
    if len(have) < 3 or not any(have.values()):
        return None
    teams = sorted(have)
    ix = {t: i for i, t in enumerate(teams)}
    C = np.zeros((len(teams), len(CLASSES)), int)
    for a, b, w, sa, sb in played:
        if a in ix: C[ix[a], CLASSES.index(_cls(w, sa, sb, 1))] += 1
        if b in ix: C[ix[b], CLASSES.index(_cls(w, sb, sa, 2))] += 1
    y = np.array([have[t] for t in teams])
    cand = np.array([(wb, ws, ls, lb, d) for wb in range(1, 6) for ws in range(wb + 1) for ls in range(ws + 1)
                     for lb in range(ls + 1) for d in range(wb + 1)])
    fits = ((C @ cand.T) == y[:, None]).sum(0)
    cx = (cand[:, 1] != cand[:, 0]).astype(int) + (cand[:, 2] != 0) * 1 + (cand[:, 3] != 0) * 1 + (cand[:, 4] != 0) * 1  # complexity: deviations from "x points per win"
    best = fits.max()
    if best < len(teams) - int(len(teams) * max_miss):
        return None
    top = np.nonzero(fits == best)[0]
    top = top[cx[top] == cx[top].min()]
    return {"rule": tuple(int(x) for x in cand[top[0]]), "fit": (int(best), len(teams)), "ambiguous": len(top) > 1}


def points_check(played, pts, wins=None):
    """(message, rows) explaining why the points rule could not be worked out; rows = [(team, Liquipedia points, Liquipedia wins, our wins)]."""
    ours = {}
    for a, b, w, sa, sb in played:
        ours[a] = ours.get(a, 0) + (w == 1)
        ours[b] = ours.get(b, 0) + (w == 2)
    rows = [(t, (pts or {}).get(t), (wins or {}).get(t), ours.get(t, 0)) for t in sorted(pts or {})]
    vals = [v for v in (pts or {}).values() if v is not None and pd.notna(v)]
    if not vals:
        return "Liquipedia gives no points for this stage", rows
    if not any(vals):
        return "Liquipedia shows 0 points for every team (no points system, or the table is not updated yet)", rows
    sync = _synced(played, pts, wins)
    if len(sync) < 3:
        return f"the Liquipedia snapshot is out of date: only {len(sync)} of {len(vals)} teams have the same number of wins as our data (click Load to refresh)", rows
    return f"no simple points rule matches the Liquipedia points of the {len(sync)} teams that are up to date", rows


def rule_text(rule):
    wb, ws, ls, lb, d = rule
    if wb == ws and not (ls or lb or d):
        return f"{wb} point{'s' if wb != 1 else ''} per series win"
    parts = [f"{CLASS_TEXT[c]}: {v}" for c, v in zip(CLASSES, rule) if v or c in ("wb", "ws")]
    return "points: " + ", ".join(parts)


def league_rules(sinfo, full):
    """Ranking rules for one stage from its standings info. Returns None when the standings give no tie-breakers, else
    {"ok": True, "crit", "rule", "text", "fit"} to rank by the league's rules, or {"ok": False, "note"} when they cannot be used safely."""
    ids = (sinfo or {}).get("tb_ids")
    crit, bad = parse_tiebreakers(ids)
    if not ids or (not crit and not bad):
        return None
    if bad:
        return {"ok": False, "note": "these tie-breakers are not supported yet: " + ", ".join(bad)}
    if not crit:
        return None
    rule, fit, text = None, None, ""
    if any(m == "points" for _, m in crit):
        inf = infer_points_rule(full, sinfo.get("points"), wins=sinfo.get("wins"))
        if not inf:
            why, rows = points_check(full, sinfo.get("points"), sinfo.get("wins"))
            return {"ok": False, "note": "the points rule could not be worked out: " + why, "diag": rows}
        if inf["ambiguous"]:
            return {"ok": False, "note": "the points rule is still ambiguous (more results are needed to tell it apart)"}
        rule, fit, text = inf["rule"], inf["fit"], rule_text(inf["rule"])
    return {"ok": True, "crit": tuple(crit), "rule": rule, "text": text, "fit": fit}


def check_order(cur, orders):
    """(tables whose order we reproduce, tables compared): our current ranking vs Liquipedia's own table order."""
    ok = tot = 0
    for o in orders or []:
        o = [t for t in o if t]
        sel = cur[cur.Team.isin(o)]
        if len(sel) != len(o) or len(o) < 2:
            continue
        tot += 1
        ok += list(sel.sort_values("Rank").Team) == o
    return ok, tot


def simulate_rule(teams, played, unplayed, forced, crit, rule, n_sim=5000, mode="strength", seed=0):
    """Like `simulate`, but ranks by the league's own criteria (`crit`) and points rule. Returns [team, rank-1] counts."""
    n, ix = len(teams), {t: i for i, t in enumerate(teams)}
    W0, L0, GW0, GL0, P0, Wm0, Gm0, Pm0 = _arrays(teams, played, rule)
    rng = np.random.default_rng(seed)
    rep = lambda a: np.tile(a, (n_sim,) + (1,) * a.ndim)
    W, L, GW, GL, P, Wm, Gm, Pm = (rep(a).astype(np.int32) for a in (W0, L0, GW0, GL0, P0, Wm0, Gm0, Pm0))
    rate = (GW0 + 3) / (GW0 + GL0 + 6)
    for a, b, dt, bo in unplayed:
        if a not in ix or b not in ix:
            continue
        i, j = ix[a], ix[b]
        ra, rb = rate[i], rate[j]
        p = .5 if mode == "even" else ra * (1 - rb) / (ra * (1 - rb) + rb * (1 - ra))
        rows = outcome_table(bo if bo in (1, 2, 3, 5, 7) else 3, p)
        pr = np.array([r[3] for r in rows])
        code = forced.get((a, b, dt), "random")
        if code != "random":
            mask = np.array([r[0] == code or (code in ("A*", "B*") and r[0][0] == code[0]) for r in rows])
            if mask.any():
                pr = np.where(mask, pr, 0)
        k = rng.choice(len(rows), size=n_sim, p=pr / pr.sum())
        t = np.array([[r[0][0] == "A", r[0][0] == "B", r[1], r[2],
                       _pts(rule, _cls(0 if r[0] == "DRAW" else (1 if r[0][0] == "A" else 2), r[1], r[2], 1)),
                       _pts(rule, _cls(0 if r[0] == "DRAW" else (1 if r[0][0] == "A" else 2), r[2], r[1], 2))] for r in rows], int)[k]
        aw, bw, ga, gb, pa, pb = t.T
        W[:, i] += aw; W[:, j] += bw; L[:, i] += bw; L[:, j] += aw
        GW[:, i] += ga; GL[:, i] += gb; GW[:, j] += gb; GL[:, j] += ga
        P[:, i] += pa; P[:, j] += pb
        Wm[:, i, j] += aw; Wm[:, j, i] += bw
        Gm[:, i, j] += ga; Gm[:, j, i] += gb
        Pm[:, i, j] += pa; Pm[:, j, i] += pb
    tie, ranks = rng.random((n_sim, n)), np.zeros((n, n), int)
    for s in range(n_sim):
        A = (W[s], L[s], GW[s], GL[s], P[s], Wm[s], Gm[s], Pm[s])
        for pos, t in enumerate(_order_rule(A, crit, tie[s])):
            ranks[t, pos] += 1
    return ranks


def standings(teams, played, rules=None):
    ix, W, L, GW, GL, Dp = _base(teams, played)
    D = GW - GL
    if rules:  # the league's own criteria
        A = _arrays(teams, played, rules.get("rule"))
        o = _order_rule(A, rules["crit"], np.zeros(len(teams)))
        t = pd.DataFrame({"Rank": range(1, len(o) + 1), "Team": [teams[i] for i in o],
                          "Series (W-L)": [f"{W[i]}-{L[i]}" for i in o],
                          "Games (W-L)": [f"{GW[i]}-{GL[i]}" for i in o], "Diff": [int(D[i]) for i in o]})
        if rules.get("rule"):
            t.insert(2, "Pts", [int(A[4][i]) for i in o])
        return t
    o = _order(W, D, np.zeros_like(Dp), Dp, np.zeros(len(teams)))
    return pd.DataFrame({"Rank": range(1, len(o) + 1), "Team": [teams[i] for i in o],
                         "Series (W-L)": [f"{W[i]}-{L[i]}" for i in o],
                         "Games (W-L)": [f"{GW[i]}-{GL[i]}" for i in o], "Diff": [int(D[i]) for i in o]})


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


def outcome_labels(a, b, bo, actual=None):
    lab = [("Random", "random")]
    if actual:
        lab.append((actual_label(a, b, actual), actual_code(actual)))
    lab += [(f"{a} wins (any score)", "A*"), (f"{b} wins (any score)", "B*")]
    for code, wa, wb, _ in outcome_table(bo if bo in (1, 2, 3, 5, 7) else 3, .5):
        lab.append(("1-1 draw" if code == "DRAW" else f"{a if code[0] == 'A' else b} wins {max(wa, wb)}-{min(wa, wb)}", code))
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


def result_table(teams, ranks, n_sim, brackets, current, final=None):
    n, pos = len(teams), np.arange(1, len(teams) + 1)
    df = pd.DataFrame({"Team": teams, "Current rank": [current[t] for t in teams],
                       "Avg. rank": (ranks * pos).sum(1) / n_sim,
                       "Best": [int(np.nonzero(r)[0].min() + 1) for r in ranks],
                       "Worst": [int(np.nonzero(r)[0].max() + 1) for r in ranks]})
    if final:
        df.insert(2, "Actual final rank", [final.get(t) for t in teams])
    for b in brackets:
        s, e = int(b["start"]), min(int(b.get("end") or n), n)
        df[f"{b['name']} (%)"] = ranks[:, s - 1:e].sum(1) / n_sim * 100
    return df.sort_values("Avg. rank").reset_index(drop=True)


def count_walkovers(matches):
    """Series flagged as walkover/forfeit in the data (the `walkover` field is empty or '0' otherwise)."""
    return sum(1 for m in matches if str(m.get("walkover") or "").strip().lower() not in ("", "0", "none", "false"))


def stages_of(ms):
    """{stage name: priority} for a list of raw matches."""
    out = {}
    for m in ms:
        s, pr = parsing.get_stage_info(m.get("pagename"), m.get("section"))
        out[s] = pr
    return out


def default_stages(info):
    """Everything except playoff-type stages (priority 40); all stages if that leaves nothing."""
    return [s for s, pr in info.items() if pr < 40] or list(info)


def default_stage(ms, info):
    """One stage to simulate by default: the first regular stage that still has unplayed series, else the first regular stage.
    (Groups and brackets are read per stage, so a single stage is the sensible starting point.)"""
    regular = sorted(default_stages(info), key=lambda s: (info[s], s))
    for s in regular:
        if split_matches(filter_stages(ms, [s]))[2]:
            return [s]
    return regular[:1] or list(info)[:1]


def filter_stages(ms, stages):
    return [m for m in ms if parsing.get_stage_info(m.get("pagename"), m.get("section"))[0] in stages]


_GROUP = re.compile(r"^(?:.*\s)?group\s+\w+$", re.I)


def auto_groups(ms):
    """Groups from the match `section` field ("Group A"): {group: [teams]}. Empty unless every team sits in exactly one group."""
    where = {}
    for m in ms:
        sec = str(m.get("section") or "").strip()
        o = [parsing.normalize_team(x.get("name")) for x in m.get("match2opponents", [])]
        if _GROUP.match(sec) and len(o) >= 2:
            for t in o[:2]:
                where.setdefault(t, set()).add(sec.title())
    if len({g for v in where.values() for g in v}) < 2 or any(len(v) != 1 for v in where.values()):
        return {}
    out = {}
    for t, v in sorted(where.items()):
        out.setdefault(next(iter(v)), []).append(t)
    return dict(sorted(out.items()))


def ratings(teams, played):
    """Smoothed game win rate per team: the same strength model the simulator uses."""
    _, W, L, GW, GL, _ = _base(teams, played)
    return dict(zip(teams, ((GW + 3) / (GW + GL + 6)).tolist()))


def power_table(ms, tz="UTC", n_form=5):
    """Power ranking for one tournament's raw matches: smoothed game win rate (same strength model as the simulator),
    series and game records, and recent form. Not adjusted for schedule strength. Pure function (no UI)."""
    teams, played, _, _, _ = split_matches(ms)
    if not teams or not played:
        return pd.DataFrame(columns=["Rank", "Team", "Strength %", "Series (W-L)", "Games (W-L)", "Game win %", "Form", "Games"])
    teams = sorted(teams)
    _, W, L, GW, GL, _ = _base(teams, played)
    rt, form = ratings(teams, played), recent_form(ms, n_form, tz)
    rows = [{"Team": t, "Strength %": rt[t] * 100, "Series (W-L)": f"{W[i]}-{L[i]}", "Games (W-L)": f"{GW[i]}-{GL[i]}",
             "Game win %": GW[i] / (GW[i] + GL[i]) * 100 if GW[i] + GL[i] else float("nan"), "Form": form.get(t, ""),
             "Games": int(GW[i] + GL[i])} for i, t in enumerate(teams) if GW[i] + GL[i]]
    t = pd.DataFrame(rows).sort_values(["Strength %", "Games"], ascending=False).reset_index(drop=True)
    t.insert(0, "Rank", range(1, len(t) + 1))
    return t


def team_highlights(ms, tz="UTC", now=None, min_games=6, streak=3):
    """Plain-language team findings for one tournament's raw matches. Returns [(icon, text)], at most 5 lines.
    Streaks need >= `streak` series; strength and odds lines need >= `min_games` games for the teams involved."""
    out = []
    ser = _finished_series(ms, tz)
    run = {}
    for _, a, b, _, _, w, _ in ser:  # current streak per team: +n wins / -n losses
        for tm, won in ((a, w == 1), (b, w == 2)):
            v = run.get(tm, 0)
            run[tm] = (v + 1 if v > 0 else 1) if won else (v - 1 if v < 0 else -1)
    hot = sorted((t for t, v in run.items() if v >= streak), key=lambda t: -run[t])[:2]
    cold = sorted((t for t, v in run.items() if v <= -streak), key=lambda t: run[t])[:1]
    out += [("🔥", f"**{t}** has won {run[t]} series in a row.") for t in hot]
    out += [("🥶", f"**{t}** has lost {-run[t]} series in a row.") for t in cold]
    pt = power_table(ms, tz)
    if len(pt) >= 2 and pt.Games.iloc[0] >= min_games:
        a, b = pt.iloc[0], pt.iloc[1]
        out.append(("👑", f"**{a.Team}** leads the strength ranking at {a['Strength %']:.0f}% ({a.Games} games), ahead of {b.Team} ({b['Strength %']:.0f}%)."))
    up, _ = match_center(ms, n_up=50, now=now, tz=tz)
    up = up[up["Games (min)"] >= min_games] if len(up) else up
    if len(up):
        fav = up.assign(_p=up[["A wins %", "B wins %"]].max(axis=1)).sort_values("_p", ascending=False).iloc[0]
        if fav._p >= 65:
            w_, l_ = (fav["Team A"], fav["Team B"]) if fav["A wins %"] >= fav["B wins %"] else (fav["Team B"], fav["Team A"])
            out.append(("🎯", f"Biggest favourite coming up: **{w_}** over {l_} at {fav._p:.0f}% ({fav.When})."))
        gap = (up["A wins %"] - up["B wins %"]).abs()
        tos = up.loc[gap.idxmin()]
        if gap.min() <= 10:
            out.append(("⚖️", f"Closest call coming up: **{tos['Team A']}** vs **{tos['Team B']}**, {tos['A wins %']:.0f}% to {tos['B wins %']:.0f}% ({tos.When})."))
    return out


def series_odds(ra, rb, bo=3, mode="strength"):
    """{'A': P(A wins), 'draw': P(draw), 'B': P(B wins)} for one series from the two team ratings (log5)."""
    p = .5 if mode == "even" else ra * (1 - rb) / (ra * (1 - rb) + rb * (1 - ra))
    rows = outcome_table(bo if bo in (1, 2, 3, 5, 7) else 3, p)
    return {"A": sum(r[3] for r in rows if r[0][0] == "A"), "draw": sum(r[3] for r in rows if r[0] == "DRAW"),
            "B": sum(r[3] for r in rows if r[0][0] == "B")}


def simulate_groups(played, unplayed, full, forced, brackets, groups, n_sim, mode, show_final, rules=None):
    """Standings, final-position odds and rank heat-map data for every group. Pure function (no UI), cacheable."""
    cur_all, res_all, heat = [], [], []
    for g, ts in groups.items():
        T = sorted(ts)
        if len(T) < 2:
            continue
        inside = lambda m: m[0] in ts and m[1] in ts
        P, U = [m for m in played if inside(m)], [m for m in unplayed if inside(m)]
        cur = standings(T, P, rules)
        ranks = simulate_rule(T, P, U, forced, rules["crit"], rules.get("rule"), n_sim, mode) if rules else simulate(T, P, U, forced, n_sim, mode)
        fin = None
        if show_final:
            f = standings(T, [m for m in full if inside(m)], rules)
            fin = dict(zip(f.Team, f.Rank))
        res = result_table(T, ranks, n_sim, brackets, dict(zip(cur.Team, cur.Rank)), fin)
        h = pd.DataFrame(ranks / n_sim * 100, index=T, columns=range(1, len(T) + 1))
        heat.append(h.rename_axis(index="Team", columns="Rank").stack().rename("Probability %").reset_index().assign(Group=g))
        cur.insert(0, "Group", g)
        res.insert(0, "Group", g)
        cur_all.append(cur)
        res_all.append(res)
    return pd.concat(cur_all), pd.concat(res_all), pd.concat(heat)


def infer_brackets(ms_all, stage, groups=None):
    """Brackets inferred from who reached later stages: the top-N teams of `stage` (per group) = Advanced, the rest = Eliminated.
    None when unclear (no later stage yet, or the advancing teams are not a clean top-N)."""
    info = stages_of(ms_all)
    late = [s for s, pr in info.items() if pr > info.get(stage, 99)]
    if not late:
        return None
    reached = set()
    for m in filter_stages(ms_all, late):
        for x in m.get("match2opponents", []):
            nme = parsing.normalize_team(x.get("name"))
            if nme and nme.upper() != "TBD":
                reached.add(nme)
    if not reached:
        return None
    ms = filter_stages(ms_all, [stage])
    teams, played, _, _, _ = split_matches(ms)
    ns = set()
    for ts in (groups or {"All": teams}).values():
        T = sorted(ts)
        if len(T) < 2:
            continue
        order = standings(T, [m for m in played if m[0] in ts and m[1] in ts]).Team.tolist()
        adv = [i for i, t in enumerate(order) if t in reached]
        if not adv or adv != list(range(len(adv))) or len(adv) == len(T):
            return None
        ns.add(len(adv))
    if len(ns) != 1:
        return None
    n = ns.pop()
    return [{"start": 1, "end": n, "name": "Advanced"}, {"start": n + 1, "end": None, "name": "Eliminated"}]


def overview_tables(matches, tournament, n_sim=2000, mode="strength", tz="UTC", standings=None):
    """One entry per regular stage: {stage, groups, cur, res, brackets, source, finished}. No UI; [] if too little data.
    Groups: saved config, else detected from the match sections (so separate tables), else one table.
    Brackets: saved config (for its stages) > inferred from the teams that reached later stages > none (rank ranges only)."""
    ms_all = [m for m in matches if m.get("tournament", "Unknown") == tournament]
    info = stages_of(ms_all)
    saved, cfg, out = has_config(tournament), load_config(tournament), []
    for stage in sorted(default_stages(info), key=lambda s: (info[s], s)):
        ms = filter_stages(ms_all, [stage])
        teams, played, unplayed, _, full = split_matches(ms, None, tz)
        if len(teams) < 2:
            continue
        use_saved = saved and (not cfg.get("stages") or stage in cfg["stages"])
        sinfo = (standings or {}).get(stage)
        idle = set(teams) - {t for a, b, *_ in full for t in (a, b)}  # no finished series yet
        gs = (cfg.get("groups") or pick_groups(teams, (sinfo or {}).get("groups"), auto_groups(ms), may_miss=idle)) if (use_saved and cfg["format"] == "groups") else \
            ({} if use_saved else pick_groups(teams, (sinfo or {}).get("groups"), auto_groups(ms), may_miss=idle))
        groups = {g: [t for t in ts if t in teams] for g, ts in gs.items()} if gs else {"All": teams}
        if use_saved:
            brackets, source = cfg["brackets"], "saved configuration"
        elif sinfo and sinfo["brackets"]:
            brackets, source = sinfo["brackets"], "Liquipedia standings"
        else:
            inf = infer_brackets(ms_all, stage, groups if gs else None)
            brackets, source = (inf, "inferred from the teams that reached later stages") if inf else ([], "none")
        lr = league_rules(sinfo, full)
        rules = {"crit": lr["crit"], "rule": lr["rule"]} if lr and lr["ok"] else None
        cur, res, _ = simulate_groups(tuple(played), tuple(unplayed), tuple(full), {}, brackets, groups, n_sim, mode, False, rules)
        chk = check_order(cur, (sinfo or {}).get("orders")) if rules else None
        out.append({"stage": stage, "groups": gs, "cur": cur, "res": res, "brackets": brackets, "source": source, "finished": not unplayed,
                    "tiebreakers": (sinfo or {}).get("tiebreakers") or [], "consistent": (sinfo or {}).get("consistent", True),
                    "league_rules": lr, "order_check": chk, "left_out": ungrouped(teams, groups) if gs else []})
    return out


def has_config(tournament):
    """True if a saved bracket configuration exists for this tournament (otherwise the defaults are used)."""
    return os.path.exists(os.path.join("configs", f"{tournament.replace(' ', '_')}.json"))


def team_games(teams, played):
    """Total games played per team (how much evidence the rating is based on)."""
    _, W, L, GW, GL, _ = _base(teams, played)
    return dict(zip(teams, (GW + GL).tolist()))


def _finished_series(ms, tz="UTC"):
    """[(WIB time, team A, team B, games A, games B, winner 1/2, stage)] for finished series, oldest first."""
    out = []
    for m in ms:
        o = [parsing.normalize_team(x.get("name")) for x in m.get("match2opponents", [])]
        w = str(m.get("winner", ""))
        if len(o) < 2 or not o[0] or not o[1] or w not in ("1", "2"):
            continue
        s = [0, 0]
        for g in m.get("match2games", []):
            gw = str(g.get("winner"))
            if gw in ("1", "2"):
                s[int(gw) - 1] += 1
        stage = parsing.get_stage_info(m.get("pagename"), m.get("section"))[0]
        out.append((parsing.to_local(m.get("date"), tz), o[0], o[1], s[0], s[1], int(w), stage))
    out.sort(key=lambda r: r[0] if pd.notna(r[0]) else pd.Timestamp.min)
    return out


def recent_form(ms, n=5, tz="UTC"):
    """{team: '🟩🟥🟩…'} for the last n finished series, oldest on the left."""
    res = {}
    for _, a, b, _, _, w, _ in _finished_series(ms, tz):
        res.setdefault(a, []).append("🟩" if w == 1 else "🟥")
        res.setdefault(b, []).append("🟩" if w == 2 else "🟥")
    return {t: "".join(v[-n:]) for t, v in res.items()}


def recent_results(ms, n=8, tz="UTC"):
    rows = [{"When": "TBA" if pd.isna(t) else f"{t:%a %d %b %H:%M}", "Team A": a, "Score": f"{sa}–{sb}", "Team B": b, "Stage": stg}
            for t, a, b, sa, sb, w, stg in reversed(_finished_series(ms, tz))][:n]
    return pd.DataFrame(rows, columns=["When", "Team A", "Score", "Team B", "Stage"])


def match_center(ms, n_up=8, n_res=8, now=None, tz="UTC"):
    """(upcoming series with win odds, latest results) from one tournament's raw matches. Stale schedule entries are skipped."""
    teams, played, unplayed, _, _ = split_matches(ms)
    rt, gp, form = ratings(teams, played), team_games(teams, played), recent_form(ms, 5, tz)
    now = now if now is not None else parsing.to_local(pd.Timestamp.now("UTC"), tz)
    rows = []
    for a, b, dt, bo in unplayed:
        t = parsing.to_local(dt, tz)
        if pd.notna(t) and t < now - pd.Timedelta(days=1):
            continue
        o = series_odds(rt[a], rt[b], bo)
        rows.append({"_t": t, "When": "TBA" if pd.isna(t) else f"{t:%a %d %b %H:%M}", "Team A": a, "Team B": b, "BO": bo,
                     "A wins %": o["A"] * 100, "Draw %": o["draw"] * 100, "B wins %": o["B"] * 100,
                     "Form A": form.get(a, ""), "Form B": form.get(b, ""), "Games (min)": min(gp[a], gp[b])})
    rows.sort(key=lambda r: r["_t"] if pd.notna(r["_t"]) else pd.Timestamp.max)
    cols = ["When", "Team A", "Team B", "BO", "A wins %", "Draw %", "B wins %", "Form A", "Form B", "Games (min)"]
    return pd.DataFrame([{k: v for k, v in r.items() if k != "_t"} for r in rows[:n_up]], columns=cols), recent_results(ms, n_res, tz)


STATUS_NAMES = {"seedup": "Advance (seeded)", "up": "Advance", "stayup": "Stay up", "stay": "Stay", "down": "Drop down",
                "elim": "Eliminated", "elimination": "Eliminated", "dq": "Disqualified"}
_TB_METRIC = {"points": "points", "matchscore": "match score", "gamescore": "game score", "matchdiff": "match difference", "gamediff": "game difference"}
TIEBREAK_NAMES = {"full.disqualified": "disqualification", "full.manual": "manual decision"}
TIEBREAK_NAMES.update({f"{sc}.{m}": (name if sc == "full" else f"head-to-head {name}") for sc in _SCOPES for m, name in _TB_METRIC.items()})


def _runs(status):
    out, start = [], 0
    for i in range(1, len(status) + 1):
        if i == len(status) or status[i] != status[start]:
            out.append((start + 1, i, status[start]))
            start = i
    return out


_GENERIC = {"", "standings", "standing", "table", "group table", "league table", "results", "group stage"}


def _group_name(t):
    """Name of a standings table: an informative section/title if there is one, else 'Group A/B/...' from the table index."""
    for cand in (t.get("section"), t.get("title")):
        c = str(cand or "").strip()
        if c.lower() not in _GENERIC:
            return c
    return f"Group {chr(65 + int(t.get('standingsindex') or 0) % 26)}"


def pick_groups(teams, *candidates, may_miss=()):
    """First candidate grouping with 2+ groups that covers every team exactly once; {} if none does.
    Teams in `may_miss` (e.g. teams with no played series: placeholders, name variants) may be absent from the groups."""
    need = set(teams) - set(may_miss)
    for gs in candidates:
        if not gs or len(gs) < 2:
            continue
        seen = [x for ts in gs.values() for x in ts]
        if need <= set(seen) and len(seen) == len(set(seen)):
            return gs
    return {}


def ungrouped(teams, groups):
    """Teams of the stage that no group lists (only possible for teams that have not played)."""
    seen = {t for ts in (groups or {}).values() for t in ts}
    return sorted(set(teams) - seen) if groups else []


def standings_info(data):
    """Parse a trimmed Liquipedia standings snapshot into {stage: {groups, brackets, tiebreakers, consistent}}.
    groups: {title: [teams]} when the stage has 2+ tables; brackets: contiguous placement ranges that share an advancement
    status (from the final round); tiebreakers: the league's own tie-break order."""
    if not data or not data.get("tables"):
        return {}
    ents = data.get("entries") or []
    per = {}
    for t in data["tables"]:
        es = [e for e in ents if e.get("pagename") == t.get("pagename") and e.get("standingsindex") == t.get("standingsindex")]
        if not es:
            continue
        last = max(e.get("roundindex") or 0 for e in es)
        fin = sorted((e for e in es if (e.get("roundindex") or 0) == last), key=lambda e: e.get("placement") or 99)
        stage = parsing.get_stage_info(t.get("pagename"), t.get("section"))[0]
        per.setdefault(stage, []).append({
            "title": _group_name(t), "idx": t.get("standingsindex") or 0, "tb": [TIEBREAK_NAMES.get(x, x) for x in t.get("tiebreakers") or []],
            "teams": [parsing.normalize_team(e.get("opponentname")) for e in fin], "ids": list(t.get("tiebreakers") or []),
            "pts": {parsing.normalize_team(e.get("opponentname")): e.get("points") for e in fin},
            "wins": {parsing.normalize_team(e.get("opponentname")): e.get("w") for e in fin},
            "status": [str(e.get("currentstatus") or e.get("definitestatus") or "") for e in fin]})
    out = {}
    for stage, tabs in per.items():
        shapes = []
        for tb in tabs:
            runs = _runs(tb["status"]) if tb["status"] else []
            shapes.append(tuple(runs) if len(runs) > 1 or (runs and runs[0][2]) else ())
        common, cnt = collections.Counter(shapes).most_common(1)[0]
        brackets = [{"start": s, "end": (None if i == len(common) - 1 else e),
                     "name": STATUS_NAMES.get(st, st.replace("_", " ").title() or "Other")} for i, (s, e, st) in enumerate(common)] if common else []
        names = {}
        for tb in sorted(tabs, key=lambda x: x["idx"]):  # unique group names (never let two tables overwrite each other)
            nm = tb["title"] if tb["title"] not in names else f"{tb['title']} ({tb['idx'] + 1})"
            names[nm] = tb["teams"]
        allt = [x for v in names.values() for x in v]
        groups = names if len(tabs) > 1 and len(allt) == len(set(allt)) else {}  # overlapping tables are rounds, not groups
        pts, wins = {}, {}
        for tb in sorted(tabs, key=lambda x: x["idx"]):
            pts.update(tb["pts"])
            wins.update(tb["wins"])
        out[stage] = {"groups": groups, "brackets": brackets, "tiebreakers": tabs[0]["tb"], "consistent": cnt == len(shapes),
                      "tb_ids": tabs[0]["ids"], "points": pts, "wins": wins, "orders": [tb["teams"] for tb in tabs]}
    return out
