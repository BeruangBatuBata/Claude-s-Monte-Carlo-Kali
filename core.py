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
EXTRA = ["tier", "patch", "league", "length_s", "mapmode", "venue", "blue_lineup", "red_lineup"]  # optional context from the Liquipedia records (absent in uploaded CSVs)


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
        lu = [SEP.join(n for n in ((p.get("displayname") or p.get("name") or "").strip() for p in (o.get("match2players") or []) if isinstance(p, dict)) if n)
              for o in m.get("match2opponents", [])]  # the lineup listed for the match (names only, no roles); often missing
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
                blue_lineup=lu[b] if b < len(lu) else "", red_lineup=lu[r] if r < len(lu) else "",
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
    nar = pool[(pool["Top-3 share %"] >= 90) & (pool["Heroes used"] <= 4)] if s["games"] >= 10 else pool.head(0)  # with 3-4 games any team looks "narrow"
    if len(nar):
        x = nar.iloc[0]
        out.append(f"Narrow {x.Role} pool: three heroes cover {x['Top-3 share %']:.0f}% of their games there (most played: {x['Most played']}).")
    if min(s["blue_games"], s["red_games"]) >= 10 and abs(s["blue_win_rate"] - s["red_win_rate"]) >= 15:
        better = "blue" if s["blue_win_rate"] > s["red_win_rate"] else "red"
        out.append(f"Side matters for them: {s['blue_win_rate']:.0f}% on blue ({s['blue_games']} games) vs {s['red_win_rate']:.0f}% on red ({s['red_games']} games); stronger on {better}.")
    return out


# ---------- patches: overview, hero stats per patch, comparison, tier list ----------
def _two_prop_p(w1, n1, w2, n2):
    """Two-sided p-value that two win rates differ (normal approximation, pooled); 1.0 when it cannot be judged."""
    if min(n1, n2) < 1:
        return 1.0
    p = (w1 + w2) / (n1 + n2)
    se = math.sqrt(max(p * (1 - p), 1e-9) * (1 / n1 + 1 / n2))
    return math.erfc(abs(w1 / n1 - w2 / n2) / se / math.sqrt(2)) if se else 1.0


def patch_table(df):
    """One row per patch, oldest first: dates, games, tournaments, blue win rate and average game length (when recorded)."""
    if "patch" not in df.columns or not (df.patch != "").any():
        return pd.DataFrame(columns=["Patch", "From", "To", "Games", "Tournaments", "Blue win %", "Avg game (min)"])
    d = df[df.patch != ""]
    g = d.groupby("patch").agg(From=("date", "min"), To=("date", "max"), Games=("date", "size"), Tournaments=("tournament", "nunique"),
                               blue=("winner", lambda s: (s == "blue").mean() * 100))
    g["Avg game (min)"] = d.groupby("patch").length_s.mean() / 60 if "length_s" in d.columns else np.nan
    return g.rename(columns={"blue": "Blue win %"}).sort_values("From").reset_index().rename(columns={"patch": "Patch"})


def tier_list(stats, min_picks=8):
    """Adds a 'Tier' column (S/A/B/C/D) from two ranks that count equally: presence (how often the hero is picked or banned) and win rate (shrunk
    toward 50% so a small sample cannot rank high). Only heroes with at least `min_picks` picks are rated ('-' otherwise). S = top 10%, A = next 20%,
    B = next 30%, C = next 25%, D = the lowest 15% (of the rated heroes, by the rank of the combined score). A tier is a summary of these two numbers, not a measure of how strong a hero is in every game."""
    s = stats.copy()
    s["Tier"] = "-"
    ok = s.Picks >= min_picks
    if ok.sum() >= 2:
        shr = (s.Wins + 10) / (s.Picks + 20)
        sc = (s["Presence %"][ok].rank(pct=True) + shr[ok].rank(pct=True)) / 2
        q = sc.rank(pct=True)  # averaging two ranks pulls scores to the middle, so the tiers are cut by the rank of the combined score
        s.loc[ok, "Tier"] = np.select([q >= .9, q >= .7, q >= .4, q >= .15], ["S", "A", "B", "C"], "D")
    elif ok.sum() == 1:
        s.loc[ok, "Tier"] = "B"
    return s


def patch_compare(df, patch, prev=None, min_picks=8):
    """Hero stats for `patch` (with tiers) next to the previous patch: presence and win-rate changes, whether the win-rate change is clear (p < 0.05), and
    whether the hero is new or gone. prev=None means no comparison."""
    cur = hero_stats(df[df.patch == patch])
    cur = tier_list(cur, min_picks).set_index("Hero")
    cur["Games in patch"] = int((df.patch == patch).sum())
    if prev is None:
        return cur.reset_index()
    old = hero_stats(df[df.patch == prev]).set_index("Hero")
    cur["Prev presence %"], cur["Prev win %"], cur["Prev picks"] = old["Presence %"], old["Win %"], old["Picks"]
    cur["Presence Δ"] = cur["Presence %"] - cur["Prev presence %"].fillna(0)
    cur["Win Δ"] = cur["Win %"] - cur["Prev win %"]
    pw = old["Wins"].reindex(cur.index).fillna(0)
    pn = cur["Prev picks"].fillna(0)
    cur["Clear change?"] = [("yes" if _two_prop_p(w, n, a, b) < .05 else "no") if min(n, b) >= 5 else "too few" for w, n, a, b in zip(cur.Wins, cur.Picks, pw, pn)]
    cur["New"] = cur["Prev picks"].isna() & (cur["Presence %"] > 0)
    gone = old[~old.index.isin(cur.index) & (old["Presence %"] > 0)]
    return pd.concat([cur.reset_index(), gone.reset_index().assign(Gone=True)], ignore_index=True)


# ---------- team pages ----------
def team_history(df, team):
    """One row per game of a team (oldest first): date, tournament, stage, side, opponent, result."""
    parts = []
    for s, o in (("blue", "red"), ("red", "blue")):
        m = df[df[s] == team]
        parts.append(pd.DataFrame({"Date": m.date, "Tournament": m.tournament, "Stage": m.stage, "Side": s, "Opponent": m[o], "Result": np.where(m.winner == s, "W", "L")}))
    return pd.concat(parts).sort_values("Date", kind="stable").reset_index(drop=True)


def team_by_tournament(h):
    """Games, wins and win rate of a team_history() table per tournament."""
    g = h.groupby("Tournament").agg(Games=("Result", "size"), Wins=("Result", lambda s: (s == "W").sum()), From=("Date", "min"), To=("Date", "max")).reset_index()
    g["Win %"] = g.Wins / g.Games * 100
    return g.sort_values("To", ascending=False).reset_index(drop=True)


def team_lineups(df, team, recent=60):
    """Lineups Liquipedia lists for a team's games (names only, no roles; many matches have none). Returns None when the data has no lineup columns."""
    if "blue_lineup" not in df.columns:
        return None
    parts = []
    for s in ("blue", "red"):
        m = df[df[s] == team]
        parts.append(pd.DataFrame({"date": m.date, "lineup": m[f"{s}_lineup"].fillna("")}))
    g = pd.concat(parts).sort_values("date", kind="stable")
    total, g = len(g), g[g.lineup != ""]
    out = {"games": total, "listed": len(g), "coverage": len(g) / total * 100 if total else 0.0, "latest": [], "latest_date": None,
           "players": pd.DataFrame(columns=["Player", "Games", "Last seen"]), "lineups": pd.DataFrame(columns=["Lineup", "Games", "From", "To"])}
    if g.empty:
        return out
    names = g.lineup.str.split(SEP)
    out["latest"], out["latest_date"] = list(names.iloc[-1]), g.date.iloc[-1]
    r = g.assign(p=names).tail(recent).explode("p")
    out["players"] = r.groupby("p").agg(Games=("date", "size"), **{"Last seen": ("date", "max")}).reset_index().rename(columns={"p": "Player"}).sort_values(["Games", "Last seen"], ascending=False).reset_index(drop=True)
    k = names.map(lambda l: " · ".join(sorted(l)))
    out["lineups"] = g.assign(k=k).groupby("k").agg(Games=("date", "size"), From=("date", "min"), To=("date", "max")).reset_index().rename(columns={"k": "Lineup"}).sort_values("To", ascending=False).reset_index(drop=True)
    return out


# ---------- match prep: one briefing, rendered as Markdown or HTML ----------
def match_prep(df, a, b, last=None):
    """Everything about a coming match between teams a and b from the games in df. None when either team has no games."""
    sa, sb = scout(df, a, last, league=df), scout(df, b, last, league=df)
    if sa is None or sb is None:
        return None
    m = df[((df.blue == a) & (df.red == b)) | ((df.blue == b) & (df.red == a))].sort_values("date", ascending=False)
    meet = pd.DataFrame({"Date": m.date, "Tournament": m.tournament, "Stage": m.stage, "Blue": m.blue, "Red": m.red,
                         "Winner": np.where(m.winner == "blue", m.blue, m.red)}).reset_index(drop=True)
    return {"a": sa, "b": sb, "h2h": h2h(df, a, b), "meetings": meet, "contested": contested(sa, sb), "notes": {a: scout_notes(sa), b: scout_notes(sb)}}


def _fmt(df, **f):
    """A copy of df with every column turned into text; f maps a column to a format string (e.g. '{:.0f}%')."""
    out = df.copy()
    for c in out.columns:
        fm = f.get(c)
        out[c] = [("-" if (isinstance(v, float) and v != v) else (fm.format(v) if fm and v == v else (f"{v:%d %b %Y}" if isinstance(v, pd.Timestamp) else str(v)))) for v in out[c]]
    return out


def prep_sections(prep, odds=None, window="all games", when=None):
    """The briefing as a list of ('h1'|'h2'|'h3'|'p'|'ul'|'table', content) items, so one text can be shown as Markdown or HTML."""
    sa, sb = prep["a"], prep["b"]
    a, b = sa["team"], sb["team"]
    S = [("h1", f"Match prep: {a} vs {b}"),
         ("p", f"Prepared {when or pd.Timestamp.now():%d %b %Y} · games used: {a} {sa['games']}, {b} {sb['games']} (at most the {window}) · from the games selected in the app.")]
    few = [f"{s['team']} ({s['games']})" for s in (sa, sb) if s["games"] < 20]
    if few:
        S.append(("p", "⚠️ Few games for " + " and ".join(few) + " in the selected data: the habits below (heroes, bans) are rough. Select more tournaments to give them more to work with."))
    if odds:
        S.append(("h2", "Model odds before the draft"))
        S.append(("p", f"Team strength only (heroes unknown): **{a}** {odds['p_a'] * 100:.0f}% to win a game, **{b}** {100 - odds['p_a'] * 100:.0f}%. "
                       f"Team ratings (1500 = average): {a} {odds['rating_a']:.0f}, {b} {odds['rating_b']:.0f}"
                       + (f", built from {odds['games_a']} and {odds['games_b']} rated games in all saved tournaments" if "games_a" in odds else "") + "."
                       + (f" ⚠️ Few rated games for {' and '.join(t for t, g in ((a, odds['games_a']), (b, odds['games_b'])) if g < 20)}: that rating is uncertain."
                          if "games_a" in odds and min(odds["games_a"], odds["games_b"]) < 20 else "")
                       + (f" Raw model (including the blue-side advantage): {a} {odds['p_a_blue'] * 100:.0f}% on blue, {odds['p_a_red'] * 100:.0f}% on red." if "p_a_blue" in odds else "")
                       + (f" The model puts equal teams at {odds['side_level'] * 100:.0f}% on blue, while blue won {odds['blue_rate'] * 100:.0f}% of all games in its data; "
                          "that can be real (the team on blue is often the weaker one) or an over-estimate, so treat the side split as a rough guide."
                          if abs(odds.get("p_a_blue", .5) - odds.get("p_a_red", .5)) > .12 and "blue_rate" in odds else "")))
        S.append(("table", pd.DataFrame({"Format": [f"BO{n}" for n in odds["series"]], f"{a} wins": [f"{v * 100:.0f}%" for v in odds["series"].values()],
                                         f"{b} wins": [f"{(1 - v) * 100:.0f}%" for v in odds["series"].values()]})))
        if odds.get("unknown"):
            S.append(("p", f"Note: {', '.join(odds['unknown'])} is not in the model's training data and counts as an average team."))
    hh = prep["h2h"]
    S.append(("h2", "Head-to-head"))
    S.append(("p", f"{a} {hh['a_wins']} - {hh['b_wins']} {b} in {hh['games']} game{'s' if hh['games'] != 1 else ''}." if hh["games"] else "No games between the two teams in the selected data."))
    if len(prep["meetings"]):
        S.append(("table", _fmt(prep["meetings"].head(8))))
    for s in (sa, sb):
        t = s["team"]
        S.append(("h2", t))
        S.append(("p", f"{s['games']} games ({s['date_min']:%d %b %Y} - {s['date_max']:%d %b %Y}): win rate {s['win_rate']:.0f}% ({s['wins']}-{s['games'] - s['wins']}); "
                       f"blue {'-' if pd.isna(s['blue_win_rate']) else format(s['blue_win_rate'], '.0f') + '%'} ({s['blue_games']} games), "
                       f"red {'-' if pd.isna(s['red_win_rate']) else format(s['red_win_rate'], '.0f') + '%'} ({s['red_games']} games); last 10: {s['form']}."))
        if prep["notes"][t]:
            S.append(("ul", prep["notes"][t]))
        sg = s["signature"][s["signature"]["Lift ×"] >= 1.4].head(5)
        S.append(("h3", "Signature picks (played clearly more than teams in general)"))
        if len(sg):
            S.append(("table", _fmt(sg[["Hero", "Picks", "Pick %", "League pick %", "Lift ×", "Win %", "Sample"]].rename(columns={"League pick %": "All teams %"}),
                                    **{"Pick %": "{:.0f}%", "All teams %": "{:.0f}%", "Lift ×": "{:.1f}×", "Win %": "{:.0f}%"})))
        else:
            S.append(("p", "No hero is played clearly more than the average team plays it."))
        top = s["roles"].sort_values(["Role", "Picks"], ascending=[True, False]).groupby("Role", observed=True).head(1)
        S.append(("h3", "Most played hero per role"))
        S.append(("table", _fmt(top[["Role", "Hero", "Picks", "Share %", "Win %", "Sample"]], **{"Share %": "{:.0f}%", "Win %": "{:.0f}%"})))
        bt = s["ban_targets"].dropna(subset=["Impact (pts)"]).head(5)
        S.append(("h3", f"Ban targets against {t}"))
        if len(bt):
            S.append(("table", _fmt(bt[["Hero", "Picks", "Win % with", "Win % without", "Impact (pts)", "Banned against them %", "Sample"]],
                                    **{"Win % with": "{:.0f}%", "Win % without": "{:.0f}%", "Impact (pts)": "{:.1f}", "Banned against them %": "{:.0f}%"})))
        else:
            S.append(("p", "Not enough games to name ban targets."))
        S.append(("ul", [f"{t} bans most: " + (", ".join(f"{r.Hero} ({r['Bans %']:.0f}%)" for _, r in s["bans_by"].head(5).iterrows()) or "-"),
                         f"Opponents ban against {t} most: " + (", ".join(f"{r.Hero} ({r['Bans %']:.0f}%)" for _, r in s["bans_against"].head(5).iterrows()) or "-")]))
    S.append(("h2", "Heroes both teams play often (the likely battleground)"))
    ct = prep["contested"]
    S.append(("table", _fmt(ct.head(8), **{c_: "{:.0f}%" for c_ in ct.columns if c_.startswith(("Pick %", "Win %"))})) if len(ct) else ("p", "No hero is played by both teams in 10% or more of their games."))
    S.append(("h2", "How to read this"))
    S.append(("ul", ["Samples are small: a result with few games is a hint, not a pattern (the Sample column shows how many games stand behind each number).",
                     "Win rates with a hero show association, not cause: a hero can look strong because the team plays it in easy matchups.",
                     "The data has no pick or ban order, so first-pick and first-ban habits are not available.",
                     "Model odds use team strength only; once the draft is known, the Drafting Assistant gives a better read."]))
    return S


def render_md(sections):
    out = []
    for kind, x in sections:
        if kind in ("h1", "h2", "h3"):
            out.append("#" * int(kind[1]) + " " + x)
        elif kind == "p":
            out.append(x)
        elif kind == "ul":
            out.append("\n".join(f"- {i}" for i in x))
        elif kind == "table" and len(x.columns):
            esc = lambda v: str(v).replace("|", "/")
            out.append("| " + " | ".join(map(esc, x.columns)) + " |\n|" + "---|" * len(x.columns) + "\n" + "\n".join("| " + " | ".join(esc(v) for v in r) + " |" for r in x.itertuples(index=False)))
    return "\n\n".join(out) + "\n"


def render_html(sections, title="Match prep"):
    import html, re as _re
    inline = lambda t: _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(t)))
    body = []
    for kind, x in sections:
        if kind in ("h1", "h2", "h3"):
            body.append(f"<{kind}>{inline(x)}</{kind}>")
        elif kind == "p":
            body.append(f"<p>{inline(x)}</p>")
        elif kind == "ul":
            body.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in x) + "</ul>")
        elif kind == "table" and len(x.columns):
            body.append("<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in x.columns) + "</tr>"
                        + "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in x.itertuples(index=False)) + "</table>")
    css = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}h1{border-bottom:2px solid #444}h2{margin-top:1.6em;border-bottom:1px solid #ccc}"
           "table{border-collapse:collapse;margin:.6em 0;font-size:.9em}th,td{border:1px solid #bbb;padding:.25em .6em;text-align:left}th{background:#eee}@media print{h2{break-after:avoid}table{break-inside:avoid}}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
