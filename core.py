"""Lapisan data & analitik (tanpa UI). Skema CSV: lihat COLS; daftar hero dipisah '|'."""
import itertools, math, random
import numpy as np, pandas as pd, streamlit as st
import parsing

def _dfkey(d):
    """Cheap cache key for a games table: avoids hashing the list columns on every call."""
    return (d.attrs.get("key"), len(d), str(d.date.min()), str(d.date.max()), int(d.match_id.sum()))


def _cache(f):
    return st.cache_data(show_spinner=False, hash_funcs={pd.DataFrame: _dfkey})(f)


SEP = "|"
LISTS = ["blue_picks", "red_picks", "blue_bans", "red_bans"]
COLS = ["date", "tournament", "stage", "blue", "red", "winner"] + LISTS  # winner: blue/red


def demo_data(n=600, seed=7):
    rng = random.Random(seed)
    heroes = [f"Hero {i:02d}" for i in range(1, 41)]
    power = {h: rng.gauss(0, .5) for h in heroes}
    pop = {h: rng.uniform(.3, 3) for h in heroes}
    teams = [f"Team {c}" for c in "ABCDEFGH"]
    rows = []
    for i in range(n):
        b, r = rng.sample(teams, 2)
        pool = sorted(heroes, key=lambda h: -rng.random() ** (1 / pop[h]))[:20]
        bp, rp, bb, rb = pool[:5], pool[5:10], pool[10:15], pool[15:]
        z = sum(power[h] for h in bp) - sum(power[h] for h in rp)
        win = "blue" if rng.random() < 1 / (1 + np.exp(-z)) else "red"
        rows.append(dict(date=pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 4),
                         tournament=rng.choice(["Season A", "Season B"]),
                         stage=rng.choice(["Group", "Playoffs"]), blue=b, red=r, winner=win,
                         blue_picks=SEP.join(bp), red_picks=SEP.join(rp),
                         blue_bans=SEP.join(bb), red_bans=SEP.join(rb)))
    return pd.DataFrame(rows)


def prepare(df):
    miss = set(COLS) - set(df.columns)
    if miss:
        raise ValueError("Kolom CSV hilang: " + ", ".join(sorted(miss)))
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in LISTS:
        df[c] = df[c].fillna("").map(lambda s: [x.strip() for x in str(s).split(SEP) if x.strip()])
    df["match_id"] = range(len(df))
    return df.reset_index(drop=True)


@_cache
def picks_long(df):
    """Satu baris per (pertandingan, sisi, hero) lengkap dengan hero lawan."""
    parts = []
    for s, o in (("blue", "red"), ("red", "blue")):
        parts.append(pd.DataFrame({
            "match_id": df.match_id, "date": df.date, "team": df[s], "opp_team": df[o],
            "side": s, "hero": df[f"{s}_picks"], "enemy": df[f"{o}_picks"],
            "win": (df.winner == s).astype(int)}).explode("hero"))
    return pd.concat(parts, ignore_index=True).dropna(subset=["hero"])


def localize(df, tz):
    """Games tables store UTC dates; return a copy whose dates are in the user's time zone (tz-naive)."""
    out = df.copy()
    out["date"] = out.date.dt.tz_localize("UTC").dt.tz_convert(tz).dt.tz_localize(None)
    return out


def reliability(n):
    """Sample-size label: Low < 10, Medium 10-29, High >= 30."""
    return "●●● High" if n >= 30 else "●● Medium" if n >= 10 else "● Low"


def wilson(w, n, z=1.96):
    """95% Wilson score interval (in %) for a win rate of w wins in n games."""
    if n <= 0:
        return float("nan"), float("nan")
    p, d = w / n, 1 + z * z / n
    c, m = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d * 100, (c + m) / d * 100


def ci_text(w, n):
    lo, hi = wilson(w, n)
    return "-" if n <= 0 else f"{lo:.0f}–{hi:.0f}"


def data_quality(df, known=None):
    """Completeness summary: games with fewer than 5 picks on a side, and picked heroes without a profile in hero_data.py."""
    n = len(df)
    bad = (df.blue_picks.str.len() != 5) | (df.red_picks.str.len() != 5)
    picked = {h for c in ("blue_picks", "red_picks") for l in df[c] for h in l}
    return {"games": n, "incomplete": int(bad.sum()), "pct": float(bad.mean() * 100) if n else 0.0,
            "by_tournament": df[bad].groupby("tournament").size().sort_values(ascending=False).head(5).to_dict(),
            "missing": sorted(h for h in picked if known is not None and h not in known)}


def agg(L, key):
    t = L.groupby(key).win.agg(Games="size", Wins="sum").reset_index()
    t["Win %"] = t.Wins / t.Games * 100
    t["Sample"] = t.Games.map(reliability)
    return t


@_cache
def bans_long(df):
    parts = [pd.DataFrame({"match_id": df.match_id, "team": df[s], "hero": df[f"{s}_bans"]}).explode("hero")
             for s in ("blue", "red")]
    return pd.concat(parts, ignore_index=True).dropna(subset=["hero"])


@_cache
def hero_stats(df, team=None):
    """Tanpa tim: seluruh game. Dengan tim: pick & ban milik tim itu, dibagi jumlah game tim itu."""
    L, B, n = picks_long(df), bans_long(df), len(df)
    if team:
        n = int(((df.blue == team) | (df.red == team)).sum())
        L, B = L[L.team == team], B[B.team == team]
    g = L.groupby("hero").win.agg(Picks="size", Wins="sum")
    bans = B.groupby("hero").match_id.nunique().rename("Bans")  # hero diban dua sisi dihitung sekali per game
    t = g.join(bans, how="outer").fillna(0).astype(int)
    t["Pick %"], t["Ban %"] = t.Picks / n * 100, t.Bans / n * 100
    t["Presence %"] = t["Pick %"] + t["Ban %"]
    t["Win %"] = (t.Wins / t.Picks.where(t.Picks > 0)) * 100
    side = L.pivot_table(index="hero", columns="side", values="win", aggfunc="mean") * 100
    t = t.join(side.rename(columns={"blue": "Blue Win %", "red": "Red Win %"}))
    t["Win % 95% CI"] = [ci_text(w, n) for w, n in zip(t.Wins, t.Picks)]
    t["Sample"] = t.Picks.map(reliability)
    return t.reset_index(names="Hero").sort_values("Presence %", ascending=False)


@_cache
def matchups(df, hero, team=None, opp=False):
    """Win rate `hero` melawan tiap hero lawan. team+opp=False: pick tim itu; opp=True: pick LAWAN tim itu."""
    L = picks_long(df)
    if team:
        L = L[(L.opp_team if opp else L.team) == team]
    return agg(L[L.hero == hero].explode("enemy"), "enemy").rename(columns={"enemy": "Opponent"})


@_cache
def counter_pairs(df, min_games, team=None, opp=False):
    L = picks_long(df)
    if team:
        L = L[(L.opp_team if opp else L.team) == team]
    t = agg(L.explode("enemy"), ["hero", "enemy"]).rename(columns={"hero": "Hero", "enemy": "Opponent"})
    return t[t.Games >= min_games]


@_cache
def pair_stats(df, min_games, team=None, focus=()):
    """Duo hero satu tim. focus: 1 hero = semua duo dengan hero itu; 2 hero = duo itu saja."""
    rows = []
    for s in ("blue", "red"):
        for picks, w, tm, d in zip(df[f"{s}_picks"], df.winner == s, df[s], df.date):
            if team and tm != team:
                continue
            rows += [(a, b, int(w), tm, d) for a, b in itertools.combinations(sorted(picks), 2)]
    p = pd.DataFrame(rows, columns=["Hero A", "Hero B", "win", "team", "date"])
    f = set(focus)
    if f:
        p = p[(p["Hero A"].isin(f) | p["Hero B"].isin(f)) if len(f) == 1 else (p["Hero A"].isin(f) & p["Hero B"].isin(f))]
    cols = ["Hero A", "Hero B", "Games", "Wins", "Win %", "Sample", "Most used by", "Last played"]
    if p.empty:
        return pd.DataFrame(columns=cols)
    g = p.groupby(["Hero A", "Hero B"])
    out = g.win.agg(Games="size", Wins="sum").reset_index()
    out["Win %"] = out.Wins / out.Games * 100
    out["Sample"] = out.Games.map(reliability)
    out["Most used by"] = g.team.agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts().iloc[0]}g)").values
    out["Last played"] = pd.to_datetime(g.date.max().values).strftime("%Y-%m-%d")
    return out[out.Games >= min_games][cols]


def from_liquipedia(matches):
    """Konversi JSON Liquipedia (match2opponents / match2games) ke skema datar: 1 baris per game."""
    rows = []
    for m in matches:
        opps = [parsing.normalize_team(o.get("name")) for o in m.get("match2opponents", [])]
        if len(opps) < 2:
            continue
        stype, sprio = parsing.get_stage_info(m.get("pagename"), m.get("section"))
        ts = m.get("timestamp")
        date = parsing.to_local(pd.to_datetime(ts, unit="s", utc=True, errors="coerce") if ts else m.get("date"), "UTC")  # stored in UTC; the app converts to the user's time zone
        for g in m.get("match2games", []):
            w, go, ex = str(g.get("winner", "")), g.get("opponents") or [], g.get("extradata") or {}
            if w not in ("1", "2") or len(go) < 2:
                continue
            b, r = (1, 0) if str(ex.get("team1side", "")).lower() == "red" else (0, 1)
            def picks(i):  # urutan peran EXP/Jungle/Mid/Gold/Roam dari extradata bila lengkap
                ch = [ex.get(f"team{i + 1}champion{k}") for k in range(1, 6)]
                return ch if all(ch) else [p["champion"] for p in go[i].get("players", []) if isinstance(p, dict) and p.get("champion")]
            bans = lambda i: [ex[f"team{i + 1}ban{k}"] for k in range(1, 6) if ex.get(f"team{i + 1}ban{k}")]
            rows.append(dict(
                date=date, tournament=m.get("tournament") or m.get("parent") or "Unknown",
                stage=stype, stage_priority=sprio, blue=opps[b], red=opps[r],
                winner="blue" if int(w) - 1 == b else "red",
                blue_picks=SEP.join(picks(b)), red_picks=SEP.join(picks(r)),
                blue_bans=SEP.join(bans(b)), red_bans=SEP.join(bans(r))))
    return pd.DataFrame(rows, columns=COLS + ["stage_priority"])


@_cache
def trending(df, min_games, up=True, team=None, n_days=7, hero_level=False):
    """Bandingkan N hari bermain terakhir dengan N hari bermain sebelumnya (hari tanpa pertandingan dilewati)."""
    d = df.date.dt.normalize()
    days = sorted(d.dropna().unique())
    cd, pd_ = days[-n_days:], days[-2 * n_days:-n_days]
    cur, prev = df[d.isin(cd)], df[d.isin(pd_)]
    fmt = lambda ds: f"{pd.Timestamp(ds[0]):%d %b} – {pd.Timestamp(ds[-1]):%d %b %Y}" if len(ds) else "-"
    info = (f"Latest: {len(cur)} games ({fmt(cd)}) · Previous: {len(prev)} games ({fmt(pd_)}). "
            "Rows only appear if they meet the minimum games in both periods.")
    has = lambda x: team is None or bool(((x.blue == team) | (x.red == team)).any())
    if cur.empty or prev.empty or not has(cur) or not has(prev):
        return pd.DataFrame(), info + " One of the periods has no games for this selection."
    if hero_level:
        keep = ["Hero", "Picks", "Pick %", "Win %"]
        a, b = hero_stats(cur, team)[keep], hero_stats(prev, team)[keep]
        t = a[a.Picks >= min_games].merge(b[b.Picks >= min_games], on="Hero", suffixes=(" now", " before"))
        t["Δ Pick %"] = t["Pick % now"] - t["Pick % before"]
    else:
        keep = ["Hero A", "Hero B", "Games", "Win %"]
        t = pair_stats(cur, min_games, team)[keep].merge(pair_stats(prev, min_games, team)[keep],
                                                         on=["Hero A", "Hero B"], suffixes=(" now", " before"))
    t["Δ Win %"] = t["Win % now"] - t["Win % before"]
    t = t[t["Δ Win %"] > 0] if up else t[t["Δ Win %"] < 0]
    return t.sort_values("Δ Win %", ascending=not up), info


@_cache
def meta_change(df, n_days=7):
    """Hero presence and win rate over the last n match days vs the n match days before. Returns (table, info)."""
    d = df.date.dt.normalize()
    days = sorted(d.dropna().unique())
    cd, pdays = days[-n_days:], days[-2 * n_days:-n_days]
    cur, prev = df[d.isin(cd)], df[d.isin(pdays)]
    fmt = lambda ds: f"{pd.Timestamp(ds[0]):%d %b} – {pd.Timestamp(ds[-1]):%d %b %Y}" if len(ds) else "-"
    info = {"cur_games": len(cur), "prev_games": len(prev), "range": fmt(cd), "prev_range": fmt(pdays)}
    if cur.empty:
        return pd.DataFrame(), info
    t = hero_stats(cur)[["Hero", "Picks", "Bans", "Presence %", "Win %"]]
    if prev.empty:
        return t.assign(**{"Presence % before": float("nan"), "Win % before": float("nan"), "Δ Presence": float("nan"),
                           "Δ Win %": float("nan"), "Sample": t.Picks.map(reliability)}), info
    b = hero_stats(prev)[["Hero", "Presence %", "Win %"]].rename(columns={"Presence %": "Presence % before", "Win %": "Win % before"})
    t = t.merge(b, on="Hero", how="outer")  # outer: heroes that disappeared are visible too
    for col in ("Picks", "Bans", "Presence %", "Presence % before"):
        t[col] = t[col].fillna(0)
    t["Picks"] = t["Picks"].astype(int)
    t["Sample"] = t.Picks.map(reliability)
    t["Δ Presence"] = t["Presence %"] - t["Presence % before"]
    t["Δ Win %"] = t["Win %"] - t["Win % before"]
    return t, info


def role_meta(df, roles, profiles, top=5, min_match=60.0):
    """Heroes per role slot (pick order = EXP/Jungle/Mid/Gold/Roam) from games with a complete 5-hero draft on a side.
    Also checks the slot order: the share of picks (heroes that have a profile) whose primary role matches their slot.
    Returns (tables {role: DataFrame}, check {"status": ok|low|unverified, "match": %, "per_role": {role: %}, "picks": n}).
    status 'low' = slot order does not look like roles: the tables are then empty."""
    parts = []
    for s in ("blue", "red"):
        lst = df[f"{s}_picks"]
        ok = lst.str.len() == 5
        for k, r in enumerate(roles):
            parts.append(pd.DataFrame({"role": r, "hero": lst[ok].str[k], "win": (df.winner[ok] == s).astype(int)}))
    L = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["role", "hero", "win"])
    check = {"status": "unverified", "match": float("nan"), "per_role": {}, "picks": len(L)}
    if profiles and len(L):
        known = L[L.hero.isin(profiles)]
        if len(known):
            fit = known.apply(lambda x: any(p.get("primary_role") == x.role for p in profiles[x.hero]), axis=1)
            per = fit.groupby(known.role).mean() * 100
            check.update(match=float(fit.mean() * 100), per_role={r: float(per.get(r, float("nan"))) for r in roles})
            check["status"] = "ok" if check["match"] >= min_match else "low"
    tabs = {}
    if check["status"] != "low":
        for r in roles:
            g = L[L.role == r].groupby("hero").win.agg(Picks="size", Wins="sum").reset_index()
            g["Win %"] = g.Wins / g.Picks * 100
            g["Share %"] = g.Picks / max(int((L.role == r).sum()), 1) * 100
            g["Sample"] = g.Picks.map(reliability)
            tabs[r] = g.sort_values(["Picks", "Win %"], ascending=False).head(top).rename(columns={"hero": "Hero"}).drop(columns="Wins").reset_index(drop=True)
    return tabs, check


def hero_highlights(t, info, min_picks=10, min_win_picks=10, rise=5.0, fall=5.0, win_hi=58.0):
    """Plain-language hero findings from a meta_change table (selected data). Returns [(icon, text)], at most 4 lines.
    Sample rules: presence rises need >= min_picks (10 = Medium sample) picks now; win-rate lines need >= min_win_picks picks; fallers need >= 8% presence before."""
    out = []
    if t is None or t.empty or not info.get("prev_games"):
        return out
    r = t[(t.Picks >= min_picks) & (t["Δ Presence"] >= rise)].nlargest(1, "Δ Presence")
    for _, x in r.iterrows():
        out.append(("🔥", f"**{x.Hero}** is on the rise: presence {x['Presence % before']:.0f}% → {x['Presence %']:.0f}% "
                          f"over the last {info['cur_games']} games ({x.Picks} picks, {x.Sample.split()[-1]} sample)."))
    f = t[(t["Presence % before"] >= 8) & (t["Δ Presence"] <= -fall)].nsmallest(1, "Δ Presence")
    for _, x in f.iterrows():
        out.append(("📉", f"**{x.Hero}** is fading: presence {x['Presence % before']:.0f}% → {x['Presence %']:.0f}%."))
    w = t[(t.Picks >= min_win_picks) & t["Win %"].notna()]
    if not w.empty:
        x = w.loc[w["Win %"].idxmax()]
        if x["Win %"] >= win_hi:
            out.append(("🏆", f"**{x.Hero}** is winning: {x['Win %']:.0f}% win rate in {x.Picks} picks ({x.Sample.split()[-1]} sample)."))
        y = w.loc[w["Win %"].idxmin()]
        if 100 - y["Win %"] >= win_hi:
            out.append(("⚠️", f"**{y.Hero}** is struggling: {y['Win %']:.0f}% win rate in {y.Picks} picks ({y.Sample.split()[-1]} sample)."))
    return out


def cached_games(data_dir="data"):
    """Every game in the cached tournament snapshots (data/*.json) as a games table; empty when there are none."""
    import hero_sync
    ms = hero_sync.load_matches(data_dir)
    if not ms:
        return pd.DataFrame(columns=COLS)
    df = from_liquipedia(ms)
    return prepare(df) if len(df) else pd.DataFrame(columns=COLS)
