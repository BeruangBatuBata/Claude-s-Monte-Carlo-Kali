"""Lapisan data & analitik (tanpa UI). Skema CSV: lihat COLS; daftar hero dipisah '|'."""
import itertools, random
import numpy as np, pandas as pd, streamlit as st
import parsing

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


@st.cache_data(show_spinner=False)
def picks_long(df):
    """Satu baris per (pertandingan, sisi, hero) lengkap dengan hero lawan."""
    parts = []
    for s, o in (("blue", "red"), ("red", "blue")):
        parts.append(pd.DataFrame({
            "match_id": df.match_id, "date": df.date, "team": df[s], "opp_team": df[o],
            "side": s, "hero": df[f"{s}_picks"], "enemy": df[f"{o}_picks"],
            "win": (df.winner == s).astype(int)}).explode("hero"))
    return pd.concat(parts, ignore_index=True).dropna(subset=["hero"])


def agg(L, key):
    t = L.groupby(key).win.agg(Games="size", Wins="sum").reset_index()
    t["Win %"] = t.Wins / t.Games * 100
    return t


@st.cache_data(show_spinner=False)
def bans_long(df):
    parts = [pd.DataFrame({"match_id": df.match_id, "team": df[s], "hero": df[f"{s}_bans"]}).explode("hero")
             for s in ("blue", "red")]
    return pd.concat(parts, ignore_index=True).dropna(subset=["hero"])


@st.cache_data(show_spinner=False)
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
    return t.reset_index(names="Hero").sort_values("Presence %", ascending=False)


@st.cache_data(show_spinner=False)
def matchups(df, hero, team=None, opp=False):
    """Win rate `hero` melawan tiap hero lawan. team+opp=False: pick tim itu; opp=True: pick LAWAN tim itu."""
    L = picks_long(df)
    if team:
        L = L[(L.opp_team if opp else L.team) == team]
    return agg(L[L.hero == hero].explode("enemy"), "enemy").rename(columns={"enemy": "Lawan"})


@st.cache_data(show_spinner=False)
def counter_pairs(df, min_games, team=None, opp=False):
    L = picks_long(df)
    if team:
        L = L[(L.opp_team if opp else L.team) == team]
    t = agg(L.explode("enemy"), ["hero", "enemy"]).rename(columns={"hero": "Hero", "enemy": "Lawan"})
    return t[t.Games >= min_games]


@st.cache_data(show_spinner=False)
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
    cols = ["Hero A", "Hero B", "Games", "Wins", "Win %", "Paling sering dipakai", "Terakhir main"]
    if p.empty:
        return pd.DataFrame(columns=cols)
    g = p.groupby(["Hero A", "Hero B"])
    out = g.win.agg(Games="size", Wins="sum").reset_index()
    out["Win %"] = out.Wins / out.Games * 100
    out["Paling sering dipakai"] = g.team.agg(lambda s: f"{s.value_counts().index[0]} ({s.value_counts().iloc[0]}g)").values
    out["Terakhir main"] = pd.to_datetime(g.date.max().values).strftime("%Y-%m-%d")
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
        date = pd.to_datetime(ts, unit="s", errors="coerce") if ts else pd.to_datetime(m.get("date"), errors="coerce")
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


@st.cache_data(show_spinner=False)
def trending(df, min_games, up=True, team=None, n_days=7, hero_level=False):
    """Bandingkan N hari bermain terakhir dengan N hari bermain sebelumnya (hari tanpa pertandingan dilewati)."""
    d = df.date.dt.normalize()
    days = sorted(d.dropna().unique())
    cd, pd_ = days[-n_days:], days[-2 * n_days:-n_days]
    cur, prev = df[d.isin(cd)], df[d.isin(pd_)]
    fmt = lambda ds: f"{pd.Timestamp(ds[0]):%d %b} – {pd.Timestamp(ds[-1]):%d %b %Y}" if len(ds) else "-"
    info = (f"Terbaru: {len(cur)} game ({fmt(cd)}) · Sebelumnya: {len(prev)} game ({fmt(pd_)}). "
            "Baris hanya muncul bila memenuhi minimal game di kedua periode.")
    has = lambda x: team is None or bool(((x.blue == team) | (x.red == team)).any())
    if cur.empty or prev.empty or not has(cur) or not has(prev):
        return pd.DataFrame(), info + " Salah satu periode tidak punya game untuk pilihan ini."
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
