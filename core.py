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
EXTRA = ["tier", "patch", "league", "length_s", "mapmode", "venue"]  # optional context from the Liquipedia records (absent in uploaded CSVs)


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
            tier = pd.to_numeric(m.get("liquipediatier"), errors="coerce")
            rows.append(dict(
                tier=tier, patch=str(g.get("patch") or m.get("patch") or "").strip(), league=str(m.get("series") or "").strip(),
                length_s=_length_s(g.get("length")), mapmode=str(ex.get("mapmode") or "").strip().lower(), venue=str(m.get("type") or "").strip(),
                date=date, tournament=m.get("tournament") or m.get("parent") or "Unknown",
                stage=stype, stage_priority=sprio, blue=opps[b], red=opps[r],
                winner="blue" if int(w) - 1 == b else "red",
                blue_picks=SEP.join(picks(b)), red_picks=SEP.join(picks(r)),
                blue_bans=SEP.join(bans(b)), red_bans=SEP.join(bans(r))))
    df = pd.DataFrame(rows, columns=COLS + ["stage_priority"] + EXTRA)
    if len(df):  # a few matches have no patch written yet: take it from the neighbouring games of the same tournament
        df["patch"] = df.groupby("tournament", sort=False)["patch"].transform(lambda s: s.replace("", np.nan).ffill().bfill()).fillna("")
    return df


def _length_s(x):
    """'14:00' or '1:02:03' -> seconds; NaN when missing."""
    try:
        parts = [int(p) for p in str(x).split(":")]
    except ValueError:
        return float("nan")
    return float(sum(p * 60 ** i for i, p in enumerate(reversed(parts)))) if 1 < len(parts) <= 3 else float("nan")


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


def by_tier(df, tier_max=None):
    """Games of tournaments up to tier `tier_max` (1 = top tier). Games without a tier are kept; no filter when tier_max is None or there is no tier column."""
    if tier_max is None or "tier" not in df.columns:
        return df
    return df[df["tier"].isna() | (df["tier"] <= tier_max)].reset_index(drop=True)


def cached_games(data_dir="data", tier_max=None):
    """Every game in the cached tournament snapshots (data/*.json) as a games table; empty when there are none."""
    import hero_sync
    ms = hero_sync.load_matches(data_dir)
    if not ms:
        return pd.DataFrame(columns=COLS)
    df = from_liquipedia(ms)
    return by_tier(prepare(df), tier_max) if len(df) else pd.DataFrame(columns=COLS)


def data_coverage(matches):
    """What the raw Liquipedia matches contain, as shares and counts (for the 'what the data contains' panel). Which fields exist decides which
    variables the model can use: e.g. per-game player names are needed for player features."""
    n = ng = 0
    c = dict(patch=0, tier=0, length=0, mapmode=0, picks5=0, lineup5=0, slot_players=0)
    tiers, patches, leagues, modes = {}, {}, {}, {}
    for m in matches:
        n += 1
        t = str(m.get("liquipediatier") or "")
        if t:
            tiers[t] = tiers.get(t, 0) + 1
        if m.get("series"):
            leagues[m["series"]] = leagues.get(m["series"], 0) + 1
        opps = m.get("match2opponents") or []
        if len(opps) >= 2 and all(len(o.get("match2players") or []) >= 5 for o in opps[:2]):
            c["lineup5"] += 1
        for g in m.get("match2games") or []:
            if str(g.get("winner", "")) not in ("1", "2"):
                continue
            ng += 1
            ex = g.get("extradata") or {}
            p = str(g.get("patch") or m.get("patch") or "")
            c["patch"] += bool(p)
            if p:
                patches[p] = patches.get(p, 0) + 1
            c["tier"] += bool(t)
            c["length"] += bool(g.get("length"))
            if ex.get("mapmode"):
                c["mapmode"] += 1
                modes[ex["mapmode"]] = modes.get(ex["mapmode"], 0) + 1
            c["picks5"] += all(ex.get(f"team{i}champion{k}") for i in (1, 2) for k in range(1, 6))
            part = g.get("participants")
            c["slot_players"] += bool(isinstance(part, dict) and any(isinstance(part.get(f"{i}_{k}"), dict) and part[f"{i}_{k}"].get("player") for i in (1, 2) for k in range(1, 6)))
    return {"matches": n, "games": ng, **c, "tiers": tiers, "patches": patches, "leagues": leagues, "mapmodes": modes}


# ---------- scouting report ----------
SLOTS = ["EXP", "Jungle", "Mid", "Gold", "Roam"]  # pick order in the match data (checked against hero roles: see role_meta)


def _hero_counts(lists):
    return lists.explode().dropna().value_counts()


def scout(df, team, last=None, league=None, min_sig=4):
    """Everything about how one team drafts, from the games it played (its last `last` games if given). `league` = games table used for league-wide
    pick rates (default df). Returns None when the team has no games. All hero tables carry a Sample label; the data has no pick order, so there
    is no first-pick/first-ban information."""
    league = df if league is None else league
    parts = []
    for s, o in (("blue", "red"), ("red", "blue")):
        m = df[df[s] == team]
        parts.append(pd.DataFrame({"date": m.date, "side": s, "opp": m[o], "win": (m.winner == s).astype(int),
                                   "picks": m[f"{s}_picks"], "bans": m[f"{s}_bans"], "against": m[f"{o}_bans"]}))
    g = pd.concat(parts).sort_values("date", kind="stable")
    if last:
        g = g.tail(int(last))
    n = len(g)
    if not n:
        return None
    out = {"team": team, "games": n, "wins": int(g.win.sum()), "win_rate": g.win.mean() * 100, "date_min": g.date.min(), "date_max": g.date.max(),
           "form": "".join("W" if w else "L" for w in g.win.tail(10))}
    for s in ("blue", "red"):
        x = g[g.side == s]
        out[f"{s}_games"], out[f"{s}_win_rate"] = len(x), (x.win.mean() * 100 if len(x) else float("nan"))
    full = g.picks.str.len() == len(SLOTS)  # slots are roles only when all five picks are listed
    parts = [pd.DataFrame({"Role": r, "Hero": g.picks[full].str[k], "win": g.win[full]}) for k, r in enumerate(SLOTS)]
    L = pd.concat(parts)
    roles = L.groupby(["Role", "Hero"]).win.agg(Picks="size", Wins="sum").reset_index()
    nf = max(int(full.sum()), 1)
    roles["Share %"], roles["Win %"] = roles.Picks / nf * 100, roles.Wins / roles.Picks * 100
    roles["Sample"] = roles.Picks.map(reliability)
    roles["Role"] = pd.Categorical(roles.Role, SLOTS, ordered=True)
    out["roles"] = roles.sort_values(["Role", "Picks", "Hero"], ascending=[True, False, True]).drop(columns="Wins").reset_index(drop=True)
    pool = []
    for r in SLOTS:
        x = roles[roles.Role == r].sort_values("Picks", ascending=False)
        if len(x):
            pool.append({"Role": r, "Heroes used": int((x.Picks >= 2).sum()), "Most played": x.Hero.iloc[0], "Top-3 share %": x.Picks.head(3).sum() / x.Picks.sum() * 100})
    out["pool"] = pd.DataFrame(pool, columns=["Role", "Heroes used", "Most played", "Top-3 share %"])
    # per hero (any role): signature picks vs the league, and the picks a ban would hurt most (win rate with vs without the hero)
    P = g.explode("picks").dropna(subset=["picks"]).rename(columns={"picks": "Hero"})
    h = P.groupby("Hero").win.agg(Picks="size", Wins="sum")
    h["Pick %"], h["Win %"] = h.Picks / n * 100, h.Wins / h.Picks * 100
    h["Sample"] = h.Picks.map(reliability)
    lg = pd.concat([league.blue_picks, league.red_picks]).explode().dropna().value_counts() / max(2 * len(league), 1)
    h["League pick %"] = h.index.map(lambda x: lg.get(x, 0.0) * 100)
    h["Lift ×"] = h["Pick %"] / h["League pick %"].clip(lower=100 / max(2 * len(league), 1))
    h = h.reset_index()
    out["heroes"] = h.drop(columns="Wins").sort_values("Picks", ascending=False).reset_index(drop=True)
    out["signature"] = h[h.Picks >= min_sig].sort_values(["Lift ×", "Picks"], ascending=False)[["Hero", "Picks", "Pick %", "League pick %", "Lift ×", "Win %", "Sample"]].reset_index(drop=True)
    bb, ba = _hero_counts(g.bans), _hero_counts(g.against)
    mk = lambda s, col: pd.DataFrame({"Hero": s.index, col: s.values, f"{col} %": s.values / n * 100}).reset_index(drop=True)
    out["bans_by"], out["bans_against"] = mk(bb, "Bans"), mk(ba, "Bans")
    t = h[h.Picks >= 3].copy()
    wn, tw = n - t.Picks, int(g.win.sum())  # games without the hero and the team's wins in them
    t["Win % with"], t["Win % without"] = t.Wins / t.Picks * 100, ((tw - t.Wins) / wn.where(wn >= 3)) * 100
    t["Edge (pts)"] = t["Win % with"] - t["Win % without"]
    t["Impact (pts)"] = t["Pick %"] / 100 * t["Edge (pts)"]  # win-rate points the team would lose if it had to play like it does without the hero
    t["Banned against them %"] = t.Hero.map(lambda x: ba.get(x, 0) / n * 100)
    out["ban_targets"] = t.sort_values(["Impact (pts)", "Picks"], ascending=False, na_position="last")[
        ["Hero", "Picks", "Pick %", "Win % with", "Win % without", "Edge (pts)", "Impact (pts)", "Banned against them %", "Sample"]].reset_index(drop=True)
    return out


def h2h(df, a, b):
    """Record between two teams: games, wins of each, and the games each won on blue side."""
    m = df[((df.blue == a) & (df.red == b)) | ((df.blue == b) & (df.red == a))]
    wa = int((((m.blue == a) & (m.winner == "blue")) | ((m.red == a) & (m.winner == "red"))).sum())
    return {"games": len(m), "a_wins": wa, "b_wins": len(m) - wa}


def contested(sa, sb, min_pct=10.0):
    """Heroes both teams pick often (pick % of each team's games >= min_pct): the likely battleground for bans."""
    t = sa["heroes"][["Hero", "Picks", "Pick %"]].merge(sb["heroes"][["Hero", "Picks", "Pick %"]], on="Hero", suffixes=(f" ({sa['team']})", f" ({sb['team']})"))
    ka, kb = f"Pick % ({sa['team']})", f"Pick % ({sb['team']})"
    t = t[(t[ka] >= min_pct) & (t[kb] >= min_pct)]
    return t.assign(_m=t[[ka, kb]].min(axis=1)).sort_values("_m", ascending=False).drop(columns="_m").reset_index(drop=True)


def scout_notes(s, min_games=15):
    """A few plain-language findings from a scout() result. Only states what the sample supports; returns a list of strings."""
    out = []
    if s["games"] < min_games:
        out.append(f"Only {s['games']} games: treat everything below as hints, not patterns.")
    sg = s["signature"]
    sg = sg[(sg.Picks >= 5) & (sg["Lift ×"] >= 1.5)]
    if len(sg):
        x = sg.iloc[0]
        out.append(f"Signature pick: **{x.Hero}**, played in {x['Pick %']:.0f}% of their games (league average {x['League pick %']:.0f}%)"
                   + (f", {x['Win %']:.0f}% win rate ({x.Sample.split()[-1]} sample)." if x.Picks >= 10 else f" ({x.Picks} games, too few to judge its results)."))
    bt = s["ban_targets"]
    bt = bt[(bt.Picks >= 5) & (bt["Impact (pts)"] >= 3)]
    if len(bt):
        x = bt.iloc[0]
        out.append(f"Biggest ban target: **{x.Hero}**. They win {x['Win % with']:.0f}% with it and {x['Win % without']:.0f}% without it ({x.Picks} games)"
                   + (", yet opponents never ban it." if x["Banned against them %"] == 0 else
                      f", yet opponents ban it in only {x['Banned against them %']:.0f}% of games." if x["Banned against them %"] < 15 else
                      f"; opponents already ban it in {x['Banned against them %']:.0f}% of games."))
    pool = s["pool"]
    nar = pool[(pool["Top-3 share %"] >= 90) & (pool["Heroes used"] <= 4)]
    if len(nar):
        x = nar.iloc[0]
        out.append(f"Narrow {x.Role} pool: three heroes cover {x['Top-3 share %']:.0f}% of their games there (most played: {x['Most played']}).")
    if min(s["blue_games"], s["red_games"]) >= 10 and abs(s["blue_win_rate"] - s["red_win_rate"]) >= 15:
        better = "blue" if s["blue_win_rate"] > s["red_win_rate"] else "red"
        out.append(f"Side matters for them: {s['blue_win_rate']:.0f}% on blue ({s['blue_games']} games) vs {s['red_win_rate']:.0f}% on red ({s['red_games']} games); stronger on {better}.")
    return out

