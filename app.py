import hashlib, json, os, re, zoneinfo
import altair as alt, pandas as pd, streamlit as st
import core, hero_sync, loader, modelstore
import draft as dm
import parsing
import playoff as pm

try:
    from utils.tournaments import ALL_TOURNAMENTS
except ImportError:
    try:
        from tournaments import ALL_TOURNAMENTS
    except ImportError:
        ALL_TOURNAMENTS = {}

st.set_page_config(page_title="MLBB Analytics", page_icon="🎮", layout="wide")
if getattr(loader, "VERSION", 0) < 5:
    st.error("The loader.py file in the repository is outdated and does not match app.py. Replace it with loader.py from the latest package (barubaru-v2.zip), then reboot the app.")
    st.stop()
if os.path.exists("beruangbatubata.png"):
    st.logo("beruangbatubata.png")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1300px}"
            "footer{visibility:hidden}</style>", unsafe_allow_html=True)


def _browser_tz():
    """Browser time zone (IANA name); falls back to WIB if the browser does not report one."""
    try:
        return st.context.timezone or "Asia/Jakarta"
    except Exception:
        return "Asia/Jakarta"


@st.cache_data
def _demo():
    return core.prepare(core.demo_data())


def _h(obj):
    """Short stable hash: editors are keyed with it so they reset when their default content (e.g. API-derived) changes."""
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def pct(label):
    return st.column_config.NumberColumn(label, format="%.1f%%")


def team_pick(key, where=st):
    t = where.selectbox("Team", ["All teams"] + sorted(set(df.blue) | set(df.red)), key=key)
    return None if t == "All teams" else t


def bars(df, x, y, color="#6C8CFF", horizontal=True, h=320):
    enc = dict(y=alt.Y(f"{x}:N", sort="-x", title=None), x=alt.X(f"{y}:Q", title=None)) if horizontal \
        else dict(x=alt.X(f"{x}:N", sort="-y", title=None), y=alt.Y(f"{y}:Q", title=None))
    return alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=4).encode(**enc, tooltip=[x, y]).properties(height=h)


# ---------- Data state (every page) and the sidebar filters ----------
PERSIST = ("data_src", "since", "tier", "picked", "tz_choice")  # settings whose widgets live on the Data page


def _persist(key):
    """A widget's value is dropped while its page is not shown. Keep a copy, and put it back before the widget is built again."""
    ss, keep = st.session_state, "_keep_" + key
    if key in ss:
        ss[keep] = ss[key]
    elif keep in ss:
        ss[key] = ss[keep]


def _default_picks(reg):
    """What to load on a fresh visit: the tournaments running now (at most three), else the most recent one."""
    live = sorted(((v.get("start") or "", n) for n, v in reg.items() if v.get("live") and not v.get("upcoming")), reverse=True)
    if live:
        return [n for _, n in live[:3]]
    past = sorted((v.get("start") or "", n) for n, v in reg.items() if not v.get("upcoming"))
    return [past[-1][1]] if past else []


def _load_picked(reg, keys, since, tier, quick, progress=True):
    """Read (or download) the snapshots of the chosen tournaments into the session. quick = first fetch the newest matches of all tournaments."""
    if quick:
        try:
            loader.refresh_recent(reg, int(since), int(tier))
        except Exception as e:
            st.warning(f"Quick update failed, using the existing snapshots: {e}")
    bar = st.progress(0.0, text="Starting…") if progress else None
    st.session_state["raw"] = loader.load_many(
        keys, reg, (lambda i, n, name: bar.progress(i / n, text=f"{name} ({i + 1}/{n})" if name else "Done")) if bar else (lambda i, n, name: None), force=False)
    if bar:
        bar.empty()
    st.query_params["t"] = keys


def _data_state():
    """Which data is in use. Returns (sources available, chosen source, tournament registry, registry error, other error, raw games)."""
    ss = st.session_state
    for k in PERSIST:
        _persist(k)
    try:
        has_key = "LIQUIPEDIA_API_KEY" in st.secrets
    except Exception:
        has_key = False
    modes = (["Liquipedia"] if (ALL_TOURNAMENTS or has_key) else []) + ["Upload file", "Demo data"]
    bs = loader._read_json(loader.BULK_FILE) or {}  # defaults follow the sync parameters (data/_bulk.json)
    ss.setdefault("data_src", modes[0])
    if ss["data_src"] not in modes:
        ss["data_src"] = modes[0]
    ss.setdefault("since", int(bs.get("since", 2024)))
    ss.setdefault("tier", int(bs.get("tier", 3)))
    ss.setdefault("tz_choice", "Browser (auto)")
    src, reg, reg_err, err, raw = ss["data_src"], {}, None, None, _demo()
    try:
        if src == "Liquipedia":
            reg, reg_err = loader.get_registry(ALL_TOURNAMENTS, int(ss["since"]), int(ss["tier"]))
            if "init" not in ss:  # a fresh visit: restore the choice from the URL (?t=Name&t=Name2), else open the tournament running now
                ss["init"] = True
                first = [k for k in st.query_params.get_all("t") if k in reg]
                ss["auto_pick_note"] = not first and "raw" not in ss
                first = first or ([] if "raw" in ss else _default_picks(reg))
                if first:
                    ss["picked"], ss["auto_load"] = first, True
            if ss.pop("auto_load", False):
                keys = [k for k in ss.get("picked", []) if k in reg]
                if keys:
                    with st.spinner("Loading " + ", ".join(keys[:2]) + ("…" if len(keys) > 2 else "")):
                        _load_picked(reg, keys, ss["since"], ss["tier"], quick=False, progress=False)
            raw = ss.get("raw", raw)
        elif src == "Upload file":
            raw = ss.get("raw_upload", raw)
    except Exception as e:
        err = str(e)
    return modes, src, reg, reg_err, err, raw


def _sidebar(src, reg, raw, err):
    """The sidebar: what data is loaded (with refresh), then the filters used on every page. Returns (games, time zone, its label, slot for the Data page link)."""
    ss = st.session_state
    with st.sidebar:
        st.title("🎮 MLBB Analytics")
        top = st.container()
        if err:
            st.error(f"Failed to load data: {err}")
        tours = sorted(raw.tournament.unique())
        stages = (list(raw.groupby("stage").stage_priority.min().sort_values().index) if "stage_priority" in raw else sorted(raw.stage.unique()))
        st.divider()
        sel_t = st.multiselect("Tournaments", tours, default=tours)
        sel_s = st.pills("Stage", stages, selection_mode="multi", default=stages)
        tzc = ss.get("tz_choice", "Browser (auto)")
        tz = _browser_tz() if tzc == "Browser (auto)" else tzc
        tzl = parsing.tz_label(tz)
        raw_l = core.localize(raw, tz)
        rng = st.selectbox("Time range", ["All data", "Last 4 weeks", "Last 8 weeks", "Last 12 weeks", "Custom"],
                           help=f"Relative to the latest match in the selected data. Dates and weeks use {tzl}.")
        sub = raw_l[raw_l.tournament.isin(sel_t) & raw_l.stage.isin(sel_s or [])]
        if len(sub) and rng.startswith("Last"):
            sub = sub[sub.date > sub.date.max() - pd.Timedelta(weeks=int(rng.split()[1]))]
        elif len(sub) and rng == "Custom":
            lo, hi = sub.date.min().date(), sub.date.max().date()
            pick_d = st.date_input(f"Dates ({tz})", (lo, hi), min_value=lo, max_value=hi)
            if len(pick_d) == 2:
                sub = sub[(sub.date.dt.date >= pick_d[0]) & (sub.date.dt.date <= pick_d[1])]
        d = sub.reset_index(drop=True)
        d.attrs["key"] = f"{src}|{ss.get('loaded_at')}|{len(raw)}|{tz}"  # cheap cache key for the games table
        st.metric("Selected games", f"{len(d):,}")
        if len(d) and pd.notna(d.date.min()):
            st.caption(f"{d.date.min():%d %b %Y} – {d.date.max():%d %b %Y} ({tzl})")
        with top:  # status and refresh, filled last because it needs the numbers above
            link = st.container()
            if src == "Liquipedia" and "raw" in ss:
                ts, last = ss.get("loaded_at"), raw.date.max()
                st.markdown(f"**{len(tours)} tournament{'s' if len(tours) != 1 else ''} · {len(raw):,} games**")
                if ts is not None:
                    mins = int((pd.Timestamp.now("UTC") - ts).total_seconds() // 60)
                    st.caption(f"Fetched {mins} min ago" + ("" if pd.isna(last) else f" · latest match {last:%d %b %Y}"))
                    if mins > 60 and any(reg.get(k, {}).get("live") for k in ss.get("picked", [])):
                        st.caption("⚠️ A tournament is live: refresh to update.")
            elif src == "Liquipedia":
                st.caption("No tournament loaded yet: showing demo data.")
            elif src == "Upload file":
                st.caption("Using your uploaded file." if "raw_upload" in ss else "No file uploaded yet: showing demo data.")
            else:
                st.caption("Demo data (not real matches).")
            keys = [k for k in ss.get("picked", []) if k in reg]
            if src == "Liquipedia" and keys:
                if st.button("↻ Refresh data", help="Fetch the newest matches of the chosen tournaments", width="stretch"):
                    _load_picked(reg, keys, ss["since"], ss["tier"], quick=True)
                    st.rerun()
            if ss.get("auto_pick_note") and "raw" in ss:
                st.caption("Opened the latest tournament for you. Choose others on the Data page.")
    return d, tz, tzl, link


modes_avail, src, REG, reg_err, load_err, raw = _data_state()
df, TZ, TZL, _data_link = _sidebar(src, REG, raw, load_err)
# (with no games the analysis pages are not offered: only the Data page, so the data can still be fixed)


# ---------- Halaman ----------
GUIDE = """
**1. Data.** The app opens the tournament running now (or the latest one) by itself. To load other tournaments, or to upload a JSON/CSV file, open the *Data* page (sidebar link *Manage data*): pick tournaments with the League/Split/Region filters, then click *Load / refresh data*. The small *Refresh data* button in the sidebar updates what is already loaded. The tournament, stage and time-range filters in the sidebar apply to every page.

**2. Analysis pages.** *Hero Statistics* (pick, ban, presence, win rate with small-sample warnings, team filter, CSV download) · *Hero Detail* (per team and vs opposing heroes) · *Head-to-Head* (team vs team and hero vs hero) · *Synergy & Counter* (best/worst duos, counters, trending up/down).

**3. Playoff Odds.** Choose a tournament and stages, set the format (single table/groups) and the brackets, then run the simulation. Move the *Simulation time point* back to see mid-season odds, and change series results under *Scenarios* to test what-ifs.

**4. Drafting Assistant.** Pick the two teams, then follow the draft turn by turn (tournament or ranked order): the page knows whose turn it is, suggests the best pick or ban for that side (one click locks it in) and shows two win probabilities (with and without team history). A manual board is still available. The Analysis tab has series score odds, composition notes and what each pick was worth; the Model tab shows how the model was trained and how reliable it is. Each suggestion comes with a short "Why" from past games (how the hero did against the heroes already picked and with its own side's picks) and, once you choose a team, that team's own record with the hero. Team strength comes from a rating built from results, not only the team name. The model is trained automatically on all cached tournaments (recent games count more) or on your selection, and is tested on the newest games it has not seen. A copy of the model is saved daily and loaded instantly; when newer data exists, the page keeps using it and retrains in the background, then reloads by itself.

**5. Draft Replay.** Pick a finished game and see what each hero was worth compared with a typical pick in its role, where a different pick would have helped most, and how the win probability builds up as the draft fills.

**6. Scouting Report.** Choose a team to see its favourite heroes per role, signature picks, what opponents ban against it and which of its picks a ban would hurt most. Add an opponent to see the head-to-head record and the heroes both teams like.

**7. Match Prep.** Choose two teams and get one page for a coming match: the model's odds from team strength alone (a game and a BO3/BO5), head-to-head, how each team drafts, what to ban against each, and the heroes both play often. Download it as a Markdown file or a web page you can print to PDF. 

**8. Team Page.** One team: win rate, blue and red record, last ten games, rating over time, results by tournament, favourite heroes, and the lineup Liquipedia lists (many matches list none). Buttons open its scouting report, match prep, replay or draft. 

**9. Patch & Tier List.** Pick a patch to see a tier list (S to D from how often a hero is picked or banned and its win rate), and compare it with the previous patch: who became more or less present, which win-rate changes look real rather than chance, and which heroes are new or gone. The tiers need a minimum number of picks, so rare heroes are left unrated.

Dates and times use the time zone chosen on the Data page (your browser's by default).
"""


PAGES = {}


def _block(title, scope, fn, link=None):
    """One independent overview section: a failure inside it must not break the others."""
    st.subheader(title)
    st.caption(scope)
    try:
        fn()
    except Exception as e:
        st.warning(f"This section could not be built: {e}")
    if link and link[0] in PAGES:
        st.page_link(PAGES[link[0]], label=link[1])


def _focus_default(matches):
    """Tournament shown first: among those with upcoming series the most recently active one, else the most recent."""
    stat = {}
    for m in matches:
        s = stat.setdefault(m.get("tournament", "Unknown"), ["", 0])
        s[0] = max(s[0], str(m.get("date") or ""))
        s[1] += str(m.get("winner", "")) not in ("1", "2") and str(m.get("finished", "")).lower() not in ("1", "true")
    pool = [t for t, (d, up) in stat.items() if up] or list(stat)
    return max(pool, key=lambda t: stat[t][0]), sorted(stat)


@st.cache_data(show_spinner="Simulating odds…")
def _ov_odds(_matches, key, tournament, n_sim, tz, _std, std_key):
    return pm.overview_tables(_matches, tournament, n_sim=n_sim, tz=tz, standings=_std)


def _match_center(ms):
    up, res = pm.match_center(ms, tz=TZ)
    l, r = st.columns([3, 2])
    with l:
        st.markdown("**Upcoming series**")
        if up.empty:
            st.caption("No upcoming series are scheduled.")
        else:
            up = up.assign(Sample=up["Games (min)"].map(core.reliability)).drop(columns=["Games (min)"])
            if not (up["Draw %"] > 0).any():
                up = up.drop(columns="Draw %")
            cfg = {"A wins %": st.column_config.ProgressColumn("A wins %", format="%.0f%%", min_value=0, max_value=100),
                   "B wins %": st.column_config.NumberColumn("B wins %", format="%.0f%%"),
                   "Draw %": st.column_config.NumberColumn("Draw %", format="%.0f%%")}
            st.dataframe(up, hide_index=True, width="stretch", column_config=cfg)
            st.caption("Odds come from each team's smoothed game win rate in this tournament, so early in a season they sit near 50/50. "
                       "Sample = games played by the less-observed team. Form = last 5 series, newest on the right.")
    with r:
        st.markdown("**Latest results**")
        if len(res):
            st.dataframe(res, hide_index=True, width="stretch")
        else:
            st.caption("No finished series yet.")


def _left_out_caption(td):
    if td.get("left_out"):
        st.caption("Not in any Liquipedia group yet and left out (no series played): " + ", ".join(td["left_out"]) + ".")


def _rules_caption(td):
    """What ranking rules the odds are based on: the league's own (points rule + tie-break order) or the generic fallback."""
    lr, tb = td.get("league_rules"), td.get("tiebreakers") or []
    if lr and lr["ok"]:
        bits = ["Ranked by the league's own rules: " + " → ".join(tb) + ". Teams still tied after that are ordered at random."]
        if lr["text"]:
            bits.append(f"Points rule (worked out from the Liquipedia standings): {lr['text']}.")
        chk = td.get("order_check")
        if chk and chk[1]:
            bits.append(f"Our current order matches Liquipedia's table in {chk[0]} of {chk[1]} group{'s' if chk[1] > 1 else ''}"
                        + ("." if chk[0] == chk[1] else " (the Liquipedia snapshot can be a few hours old, so small differences are normal)."))
        st.caption(" ".join(bits))
    elif tb or lr:
        why = f" The league's own rules are not used because {lr['note']}." if lr else ""
        st.caption(("League tie-breakers: " + " → ".join(tb) + ". " if tb else "") +
                   "The simulator ranks by series wins → game difference → head-to-head → random." + why)
        if lr and lr.get("diag"):
            with st.expander("Points check: Liquipedia standings vs our data"):
                st.dataframe(pd.DataFrame(lr["diag"], columns=["Team", "Liquipedia points", "Liquipedia wins", "Our series wins"]),
                             hide_index=True, width="stretch")


def _standings(matches, focus, ms):
    key = f"{st.session_state.get('loaded_at')}|{len(matches)}|{matches[0].get('match2id')}|{matches[-1].get('match2id')}"
    sd, ri = None, (globals().get("REG") or {}).get(focus)  # REG exists only for the Liquipedia source
    if ri:
        try:
            sd = loader.load_standings(focus, ri)
        except Exception as e:
            st.caption(f"Liquipedia standings are unavailable ({e}); falling back to what the match data shows.")
    stages = _ov_odds(matches, key, focus, 2000, TZ, pm.standings_info(sd), (sd or {}).get("fetched_at"))
    if not stages:
        st.info("Not enough series for this tournament yet.")
        return

    def show(td):
        cur, res = td["cur"], td["res"]
        odds = [c for c in res if c.endswith("(%)")]
        extra = odds or ["Avg. rank", "Best", "Worst"]
        t = cur.merge(res[["Group", "Team"] + extra], on=["Group", "Team"])
        cfg = {c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=100) for c in odds}
        cfg["Avg. rank"] = st.column_config.NumberColumn("Avg. rank", format="%.1f")
        groups = list(dict.fromkeys(t.Group))
        for g in groups:  # one separate table per group
            if len(groups) > 1:
                st.markdown(f"**{g}**")
            st.dataframe(t[t.Group == g][["Rank", "Team"] + (["Pts"] if "Pts" in t else []) + ["Series (W-L)", "Games (W-L)", "Diff"] + extra], hide_index=True,
                         width="stretch", column_config=cfg)
        if td["source"] == "none":
            st.caption("Brackets are not set, so only rank ranges are shown. Set them on the Playoff Odds page to see bracket odds.")
        elif td["source"] == "Liquipedia standings":
            st.caption("Groups and brackets come from the Liquipedia standings tables.")
        elif td["source"] != "saved configuration":
            st.caption(f"Brackets {td['source']}. Verify them on the Playoff Odds page.")
        if not td.get("consistent", True):
            st.caption("The groups have different advancement rules; the most common one is used for the bracket odds.")
        _left_out_caption(td)
        _rules_caption(td)
        if td["finished"]:
            st.caption("All series in this stage are finished: the standings are final.")
    if len(stages) == 1:
        show(stages[0])
    else:  # several regular stages: one tab (and table) per stage
        for tab, td in zip(st.tabs([d["stage"] for d in stages]), stages):
            with tab:
                show(td)
    st.caption("2,000 simulations · same model as Playoff Odds (tie-breakers, assumptions and scenarios are explained there).")

def _series_blocks():
    matches = st.session_state.get("matches")
    if not matches:
        st.info("The match center and standings need series-level data (Liquipedia source or Liquipedia JSON). Only the meta sections are shown.")
        return
    default, options = _focus_default(matches)
    if st.session_state.get("focus_tournament") not in options:
        st.session_state.pop("focus_tournament", None)
    focus = st.selectbox("Focus tournament", options, index=options.index(default), key="focus_tournament",
                         help="The match center and standings follow this tournament and ignore the sidebar stage and time filters.")
    ms = [m for m in matches if m.get("tournament", "Unknown") == focus]
    _block("Match center", f"{focus} · all stages · times in {TZL}", lambda: _match_center(ms), ("playoff", "Open Playoff Odds →"))
    _block("Standings and odds", f"{focus} · regular stages", lambda: _standings(matches, focus, ms), ("playoff", "Run your own scenarios →"))
    _block("Team power ranking", f"{focus} · all stages · times in {TZL}", lambda: _power_ranking(ms), ("playoff", "Open Playoff Odds →"))


def _meta_changes():
    nd = st.segmented_control("Compare the last", [7, 14], default=7, format_func=lambda x: f"{x} match days", key="meta_days") or 7
    t, info = core.meta_change(df, nd)
    if t.empty or not info["prev_games"]:
        st.info("Not enough history for a comparison with the previous period.")
        return
    st.caption(f"Latest {info['cur_games']:,} games ({info['range']}) vs the previous {info['prev_games']:,} games ({info['prev_range']}). "
               "A change on a small sample is noise: check the Sample column.")
    cfg = {"Presence %": pct("Presence %"), "Win %": pct("Win %"), "Δ Presence": st.column_config.NumberColumn("Δ Presence", format="%+.1f"),
           "Δ Win %": st.column_config.NumberColumn("Δ Win %", format="%+.1f")}
    top = t.sort_values("Presence %", ascending=False).head(10)
    rise = t[t.Picks >= 5].nlargest(5, "Δ Presence")
    fall = t[t["Presence % before"] >= 3].nsmallest(5, "Δ Presence")
    c1, c2 = st.columns([3, 2])
    c1.markdown("**Most contested heroes**")
    c1.dataframe(top[["Hero", "Presence %", "Δ Presence", "Win %", "Δ Win %", "Picks", "Sample"]], hide_index=True, width="stretch", column_config=cfg)
    c2.markdown("**Rising**")
    c2.dataframe(rise[["Hero", "Presence %", "Δ Presence", "Sample"]], hide_index=True, width="stretch", column_config=cfg)
    c2.markdown("**Falling**")
    c2.dataframe(fall[["Hero", "Presence %", "Δ Presence", "Sample"]], hide_index=True, width="stretch", column_config=cfg)


def _power_ranking(ms):
    t = pm.power_table(ms, tz=TZ)
    if t.empty:
        st.info("No finished series yet for this tournament.")
        return
    t = t.assign(Sample=t.Games.map(core.reliability)).drop(columns=["Games"])
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Strength %": st.column_config.ProgressColumn("Strength %", format="%.1f%%", min_value=0, max_value=100,
                                                      help="Smoothed game win rate: the strength the simulator and the match odds use."),
        "Game win %": st.column_config.NumberColumn("Game win %", format="%.1f%%")})
    st.caption("Strength = game win rate pulled toward 50% (as if every team had 3 extra wins and 3 extra losses), so a team with few games stays near the middle. "
               "It does not adjust for who a team has played. Sample = games played. Form = last 5 series, newest on the right.")


def _hero_map():
    s = core.hero_stats(df)
    mn = st.slider("Minimum picks", 1, 30, 5, key="hm_min", help="Heroes with fewer picks are hidden: their win rate is mostly noise.")
    t = s[(s.Picks >= mn) & s["Win %"].notna()]
    if t.empty:
        st.info("No hero reaches the minimum picks in the selected data.")
        return
    top = t.nlargest(8, "Presence %")
    base = alt.Chart(t).encode(
        x=alt.X("Presence %:Q", title="Presence % (pick + ban, share of games)"),
        y=alt.Y("Win %:Q", title="Win %", scale=alt.Scale(zero=False)))
    pts = base.mark_circle(opacity=.75).encode(
        size=alt.Size("Picks:Q", legend=alt.Legend(orient="bottom"), scale=alt.Scale(range=[40, 600])),
        color=alt.Color("Sample:N", sort=["● Low", "●● Medium", "●●● High"],
                        scale=alt.Scale(domain=["● Low", "●● Medium", "●●● High"], range=["#9AA3B5", "#6C8CFF", "#2E5BFF"]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=["Hero", alt.Tooltip("Presence %:Q", format=".1f"), alt.Tooltip("Pick %:Q", format=".1f"), alt.Tooltip("Ban %:Q", format=".1f"),
                 alt.Tooltip("Win %:Q", format=".1f"), alt.Tooltip("Win % 95% CI:N", title="Win % 95% CI"), "Picks", "Sample"])
    labels = alt.Chart(top).mark_text(dy=-13, fontSize=11, color="#E6E9F0").encode(x="Presence %:Q", y="Win %:Q", text="Hero:N")
    rule = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[4, 4], color="#888").encode(y="y:Q")
    st.altair_chart((rule + pts + labels).properties(height=420), width="stretch")
    st.caption(f"{len(t)} heroes with at least {mn} picks. Top right: contested and winning. Top left: winning but rarely used. "
               "Bottom right: popular but losing. Bubble size = picks; colour = sample size (grey = low, treat with care). Labels mark the 8 most contested heroes.")


def _role_meta():
    tabs, chk = core.role_meta(df, dm.ROLES, dm.CURATED_PROFILES)
    if chk["status"] == "low":
        st.warning(f"Pick order does not look like roles in this data: only {chk['match']:.0f}% of picks match their hero's usual role, "
                   "so the role view is hidden rather than shown wrong.")
        return
    if not chk["picks"]:
        st.info("No games with a complete 5-hero draft in the selected data.")
        return
    cols = st.columns(len(dm.ROLES))
    for col, r in zip(cols, dm.ROLES):
        col.markdown(f"**{r}**")
        col.dataframe(tabs[r][["Hero", "Picks", "Win %"]], hide_index=True, width="stretch",
                      column_config={"Win %": st.column_config.NumberColumn("Win %", format="%.0f%%")})
    if chk["status"] == "ok":
        st.caption(f"Top 5 per role by picks, from {chk['picks'] // 2:,} complete drafts. Slot order checked: {chk['match']:.0f}% of picks match their hero's usual role. "
                   "Win % on fewer than 10 picks is a hint, not a fact.")
    else:
        st.caption("Top 5 per role by picks. Slot order could not be checked (no hero_data.py): this assumes picks are listed EXP, Jungle, Mid, Gold, Roam.")


def _highlights():
    matches, focus = st.session_state.get("matches"), st.session_state.get("focus_tournament")
    team = []
    if matches and focus:
        team = pm.team_highlights([m for m in matches if m.get("tournament", "Unknown") == focus], tz=TZ)
    t, info = core.meta_change(df, 7)
    hero = core.hero_highlights(t, info)
    if not team and not hero:
        st.info("Nothing stands out yet: highlights need enough games (streaks of 3+ series, heroes with 5-10+ picks).")
        return
    l, r = st.columns(2)
    for col, title, cap, items in ((l, "Teams", focus or "", team), (r, "Heroes", "last 7 match days vs the 7 before · selected data", hero)):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(cap)
            for icon, text in items:
                st.markdown(f"{icon} {text}")
            if not items:
                st.caption("Nothing stands out.")
    st.caption("Highlights are rule-based and only appear when the sample is big enough. Treat Low and Medium samples as hints, not facts.")


def overview():
    c1, c2 = st.columns([1, 5], vertical_alignment="center")
    if os.path.exists("beruangbatubata.png"):
        c1.image("beruangbatubata.png", width=100)
    c2.title("MLBB Pro-Scene Analytics Dashboard")
    c2.markdown("> *Every draft holds a lesson, and every stat is a piece of a puzzle.*")
    with st.expander("ℹ️ Quick guide and about this dashboard"):
        st.markdown(GUIDE)
        st.markdown("My name is **Beruang Batu Bata**, and as a passionate fan, I've always believed there's a deeper story "
                    "hidden within the numbers of every pro match. I created this platform to be a place where we could all "
                    "become data storytellers. Let's explore the real meta together.")
    _series_blocks()
    _block("Meta changes", "Selected data (sidebar filters apply)", _meta_changes, ("hero", "Open Hero Statistics →"))
    _block("Hero map", "Selected data (sidebar filters apply)", _hero_map, ("hero", "Open Hero Statistics →"))
    _block("Role meta", "Selected data (sidebar filters apply)", _role_meta, ("hero", "Open Hero Statistics →"))
    _block("Auto highlights", "What stands out right now", _highlights)
    _meta_snapshot()


def _meta_snapshot():
    st.subheader("Meta snapshot")
    st.caption(f"{len(df):,} games · {df.date.min():%d %b %Y} – {df.date.max():%d %b %Y}")
    s = core.hero_stats(df)
    ok = s[s.Picks >= 10]
    a, b, c, d = st.columns(4)
    a.metric("Games", f"{len(df):,}", border=True)
    t = s.loc[s.Picks.idxmax()]
    b.metric("Most picked", t.Hero, f"{t.Picks} game", border=True)
    t = s.loc[s.Bans.idxmax()]
    c.metric("Most banned", t.Hero, f"{t.Bans}×", border=True)
    if not ok.empty:
        t = ok.loc[ok["Win %"].idxmax()]
        d.metric("Highest win rate (≥10 games)", t.Hero, f"{t['Win %']:.1f}%", border=True)
    l, r = st.columns(2)
    with l.container(border=True):
        st.subheader("Top 10 presence")
        top = s.head(10).melt("Hero", ["Pick %", "Ban %"], "Type", "Percent")
        st.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Hero:N", sort=list(s.head(10).Hero), title=None), x=alt.X("Percent:Q", title=None),
            color=alt.Color("Type:N", scale=alt.Scale(range=["#6C8CFF", "#FF6B7A"]), legend=alt.Legend(orient="bottom")),
            tooltip=["Hero", "Type", alt.Tooltip("Percent:Q", format=".1f")]).properties(height=330), width="stretch")
    with r.container(border=True):
        top5 = core.picks_long(df)
        top5 = top5[top5.hero.isin(s.head(5).Hero)]
        unit = "W" if top5.date.dt.to_period("W").nunique() >= 4 else "D"  # not enough weeks of data -> per day
        st.subheader(f"{'Weekly' if unit == 'W' else 'Daily'} pick trend (top 5)")
        per = top5.date.dt.to_period("W").dt.start_time if unit == "W" else top5.date.dt.normalize()
        w = top5.assign(Period=per).groupby(["Period", "hero"]).size().reset_index(name="Pick")
        st.altair_chart(alt.Chart(w).mark_line(point=True).encode(
            x=alt.X("Period:T", title=None, axis=alt.Axis(format="%d %b", labelAngle=0)), y=alt.Y("Pick:Q", title=None),
            color=alt.Color("hero:N", legend=alt.Legend(orient="bottom", title=None))).properties(height=330), width="stretch")


def hero_table():
    st.title("Hero Statistics")
    team = team_pick("hs_team")
    if team:
        st.caption("Picks and bans belong to this team; percentages are computed from the games this team played.")
    st.caption("Sample: Low < 10 picks, Medium 10–29, High ≥ 30. 'Win % 95% CI' is the Wilson interval; a wide interval means the win rate is unreliable.")
    s = core.hero_stats(df, team)
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Search", placeholder="Search hero…", label_visibility="collapsed")
    mn = c2.slider("Minimum picks", 0, 50, 5)
    t = s[(s.Picks >= mn) & s.Hero.str.contains(q, case=False, regex=False)].drop(columns="Wins")
    st.dataframe(t, hide_index=True, width="stretch", height=560, column_config={
        "Pick %": st.column_config.ProgressColumn("Pick %", format="%.1f%%", min_value=0, max_value=float(max(t["Pick %"].max(), 1))),
        "Ban %": st.column_config.ProgressColumn("Ban %", format="%.1f%%", min_value=0, max_value=float(max(t["Ban %"].max(), 1))),
        "Presence %": pct("Presence %"),
        "Blue Win %": pct("Blue Win %"), "Red Win %": pct("Red Win %"),
        "Win %": st.column_config.ProgressColumn("Win %", format="%.1f%%", min_value=0, max_value=100)})
    st.download_button("⬇️ Download CSV", t.to_csv(index=False), "hero_stats.csv", "text/csv")


def hero_detail():
    st.title("Hero Detail")
    s = core.hero_stats(df)
    h = st.selectbox("Hero", s.Hero)
    r = s.set_index("Hero").loc[h]
    cols = st.columns(4)
    for c, (k, v) in zip(cols, [("Pick", f"{r.Picks}"), ("Ban", f"{r.Bans}"),
                                ("Presence", f"{r['Presence %']:.1f}%"),
                                ("Win rate", "-" if pd.isna(r["Win %"]) else f"{r['Win %']:.1f}%")]):
        c.metric(k, v, border=True)
    L = core.picks_long(df)
    t1, t2 = st.tabs(["Per team", "Vs opposing heroes"])
    with t1:
        by = core.agg(L[L.hero == h], "team").sort_values("Games", ascending=False)
        st.dataframe(by, hide_index=True, width="stretch", column_config={"Win %": pct("Win %")})
    with t2:
        mg = st.slider("Minimum games", 1, 30, 3)
        m = core.matchups(df, h)
        m = m[m.Games >= mg].sort_values("Win %", ascending=False)
        st.altair_chart(bars(m.head(15), "Opponent", "Win %", h=380), width="stretch")
        st.dataframe(m, hide_index=True, width="stretch", column_config={"Win %": pct("Win %")})


def head_to_head():
    st.title("Head-to-Head")
    tt, th = st.tabs(["Team vs Team", "Hero vs Hero"])
    with tt:
        teams = sorted(set(df.blue) | set(df.red))
        a, b = st.columns(2)
        A, B = a.selectbox("Team A", teams), b.selectbox("Team B", teams, index=min(1, len(teams) - 1))
        if A == B:
            st.info("Choose two different teams.")
        else:
            m = df[((df.blue == A) & (df.red == B)) | ((df.blue == B) & (df.red == A))]
            wa = int((((m.blue == A) & (m.winner == "blue")) | ((m.red == A) & (m.winner == "red"))).sum())
            x, y, z = st.columns(3)
            x.metric(A, wa, border=True); y.metric("Games", len(m), border=True); z.metric(B, len(m) - wa, border=True)
            L, Bn = core.picks_long(df), core.bans_long(df)
            Lm, Bm = L[L.match_id.isin(m.match_id)], Bn[Bn.match_id.isin(m.match_id)]
            for tab, (Lx, Bx) in zip(st.tabs(["Dalam pertemuan", "Keseluruhan"]), ((Lm, Bm), (L, Bn))):
                with tab:
                    for col, T in zip(st.columns(2), (A, B)):
                        col.subheader(T)
                        col.caption("Most picked heroes")
                        col.dataframe(Lx[Lx.team == T].hero.value_counts().head(8).rename("Pick"), width="stretch")
                        col.caption("Most banned heroes")
                        col.dataframe(Bx[Bx.team == T].hero.value_counts().head(8).rename("Ban"), width="stretch")
    with th:
        heroes = list(core.hero_stats(df).Hero)
        a, b = st.columns(2)
        A, B = a.selectbox("Hero A", heroes, key="ha"), b.selectbox("Hero B", heroes, index=min(1, len(heroes) - 1), key="hb")
        row = core.matchups(df, A).query("Opponent == @B")
        if A == B or row.empty:
            st.info("No games yet where these two heroes faced each other.")
        else:
            r = row.iloc[0]
            x, y, z = st.columns(3)
            x.metric(f"{A} wins", int(r.Wins), border=True)
            y.metric("Games head-to-head", int(r.Games), border=True)
            z.metric(f"{B} wins", int(r.Games - r.Wins), border=True)


def synergy():
    st.title("Synergy & Counter")
    modes = ["Synergy", "Anti-synergy", "Counter hero", "Counter all", "Trending ↑", "Trending ↓"]
    mode = st.segmented_control("Mode", modes, default="Synergy") or "Synergy"
    c1, c2 = st.columns(2)
    team = team_pick("syn_team", c1)
    mg = c2.slider("Minimum games", 1, 50, 3)
    heroes = list(core.hero_stats(df).Hero)
    cfg = {"Win %": pct("Win %")}
    if mode in ("Counter hero", "Counter all"):
        opp = st.toggle("Use the OPPONENTS' picks against this team (instead of this team's picks)", disabled=not team) and bool(team)
        if mode == "Counter hero":
            h = st.selectbox("Hero", heroes)
            m = core.matchups(df, h, team, opp)
            m = m[m.Games >= mg]
            l, r = st.columns(2)
            l.subheader("Strong against")
            l.dataframe(m.nlargest(10, "Win %"), hide_index=True, width="stretch", column_config=cfg)
            r.subheader("Weak against")
            r.dataframe(m.nsmallest(10, "Win %"), hide_index=True, width="stretch", column_config=cfg)
        else:
            m = core.counter_pairs(df, mg, team, opp).nlargest(25, "Win %")
            st.dataframe(m, hide_index=True, width="stretch", column_config=cfg)
    elif mode.startswith("Trending"):
        t1, t2 = st.columns(2)
        level = t1.segmented_control("Level", ["Duo hero", "Single hero"], default="Duo hero") or "Duo hero"
        nd = t2.slider("Window (match days)", 2, 14, 7)
        tab, info = core.trending(df, mg, mode.endswith("↑"), team, nd, level == "Single hero")
        st.caption(info)
        st.dataframe(tab.head(25), hide_index=True, width="stretch")
    else:
        f1, f2 = st.columns(2)
        a1 = f1.selectbox("Focus hero", heroes, index=None, placeholder="Optional")
        a2 = f2.selectbox("Second hero (duo only)", heroes, index=None, placeholder="Optional")
        p = core.pair_stats(df, mg, team, tuple(x for x in (a1, a2) if x))
        p = p.nlargest(25, "Win %") if mode == "Synergy" else p.nsmallest(25, "Win %")
        st.dataframe(p, hide_index=True, width="stretch", column_config=cfg)


def _saved_model():
    """The saved model (models/draft_model.pkl.gz) for the manager: (result, data version it was trained for, note), or None when there is none."""
    res, meta, why = modelstore.load(modelstore.PATH, profiles=dm.HERO_PROFILES)
    if res is not None:
        return res, meta["data_signature"], f"Loaded the model saved on {meta['saved_at']}."
    return None if why == "no saved model yet" else (None, None, f"The saved model was not used: {why}.")


if hasattr(st, "fragment"):
    @st.fragment(run_every=4)
    def _wait_for_model(group, version):
        """While a newer model trains in the background: check every few seconds and reload the page when it is ready."""
        if modelstore.MANAGER.is_done(group, version):
            st.rerun()
else:
    def _wait_for_model(group, version):
        pass


@st.cache_resource(show_spinner="Rebuilding the per-game ratings for the replay…", max_entries=1)
def _pre_tables(fingerprint, elo_k, elo_ramp, form_half_life):
    return dm.pre_game_tables(core.cached_games("data"), elo_k, elo_ramp, form_half_life)


def _pre_for(res):
    """Pre-game team ratings and hero form for the replay: kept in a freshly trained model, rebuilt from the games for a saved one."""
    if res.get("elo_pre") is not None:
        return res["elo_pre"], res.get("form_pre") or {}
    return _pre_tables(hero_sync.data_fingerprint("data"), res["elo_k"], res["elo_ramp"], res["form_half_life"])


@st.cache_resource(show_spinner="Training on your selection…", hash_funcs={pd.DataFrame: core._dfkey}, max_entries=2)
def _fit_sel(d, half_life, tier_max=None):
    return dm.fit(core.by_tier(d, tier_max), half_life)


@st.cache_data(show_spinner=False)
def _coverage(fingerprint):
    return core.data_coverage(hero_sync.load_matches("data"))


def _calib_chart(cal):
    pts = alt.Chart(cal).mark_circle(size=130, color="#2E5BFF").encode(
        x=alt.X("Predicted %:Q", scale=alt.Scale(domain=[0, 100])), y=alt.Y("Actual %:Q", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("Predicted %:Q", format=".0f"), alt.Tooltip("Actual %:Q", format=".0f"), "Games"])
    diag = alt.Chart(pd.DataFrame({"x": [0, 100], "y": [0, 100]})).mark_line(strokeDash=[4, 4], color="#888").encode(x="x:Q", y="y:Q")
    st.altair_chart((diag + pts).properties(height=260), width="stretch")


def _reliability(res):
    """Plain-language verdict + details on how well the model predicted the newest games it did not train on."""
    m = res["metrics"].set_index("Model")
    base, me = m.loc["Baseline (always blue win rate)"], m.loc[res["name"]]
    gain = base["Log loss"] - me["Log loss"]
    head = (f"Tested on the newest {res['n_test']:,} games (from {res['test_from']:%d %b %Y}), which it did not train on: "
            f"**{me['Accuracy']:.1%}** correct vs **{base['Accuracy']:.1%}** for always guessing the usual winner side.")
    do = [i for i in m.index if "draft only" in i]
    if do:
        head += f" From the draft alone, without knowing the teams: **{m.loc[do[0], 'Accuracy']:.1%}**."
    e = res.get("edge")
    if e:
        gain = e["logloss"]
        head += (f" Edge over that baseline: **{e['logloss']:+.4f}** log loss (95% range {e['logloss_lo']:+.4f} to {e['logloss_hi']:+.4f}) "
                 f"and **{e['acc'] * 100:+.1f}** points of accuracy (95% range {e['acc_lo'] * 100:+.1f} to {e['acc_hi'] * 100:+.1f}).")
    cl = res.get("close")
    if cl and cl["games"] >= 30 and cl["acc"] == cl["acc"]:
        head += (f" In **close games** (the model saw 40% to 60%: {cl['games']:,} of {res['n_test']:,}) it was right **{cl['acc']:.1%}** of the time vs {cl['base_acc']:.1%} for the baseline"
                 + (f" (gain {cl['gain'] * 100:+.1f} points, 95% range {cl['gain_lo'] * 100:+.1f} to {cl['gain_hi'] * 100:+.1f})." if cl["gain"] == cl["gain"] else "."))
    if gain <= 0.002 or (e and e["logloss_hi"] <= 0):
        st.warning(head + " The model is **no better than that baseline**, so treat the probabilities as a rough guide, not a prediction.")
    elif e and e["logloss_lo"] <= 0:
        st.info(head + " A slight edge, but the 95% range includes zero: it can't yet be told apart from luck.")
    elif gain < 0.01:
        st.info(head + " A small but real edge.")
    else:
        st.success(head)
    with st.expander("How reliable is this model?"):
        st.dataframe(res["metrics"], hide_index=True, width="stretch", column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.3f"), "Log loss": st.column_config.NumberColumn(format="%.3f", help="Lower is better; 0.693 = no information."),
            "Brier": st.column_config.NumberColumn(format="%.3f", help="Lower is better; 0.25 = no information.")})
        st.markdown("**Calibration.** Games are grouped by the probability the model gave blue. If it is well calibrated, each point lies on the dashed line "
                    "(when it says 70%, blue wins about 70% of the time).")
        _calib_chart(res["calibration"])
        st.caption(f"Trained on {res['n_train'] - res['n_valid']:,} older games, the next {res['n_valid']:,} were used to choose the settings, "
                   f"the newest {res['n_test']:,} only to test; the final model is refit on all {res['n_all']:,}. "
                   + (f"Games count half as much for every {res['half_life']:.0f} days older." if res["half_life"] else "All games count equally."))
        if len(res.get("slices", [])):
            st.markdown("**Does the edge hold as time passes?** The newest games, in four slices (a drop in the later slices means the meta moved away from what the model learned).")
            st.dataframe(res["slices"], hide_index=True, width="stretch", column_config={
                "From": st.column_config.DateColumn("From", format="DD MMM YYYY"), "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Baseline accuracy": st.column_config.NumberColumn(format="%.3f"), "Log loss": st.column_config.NumberColumn(format="%.3f"),
                "Baseline log loss": st.column_config.NumberColumn(format="%.3f")})
        if len(res["tried"]) > 1:
            st.markdown("**Settings compared** (on the games used to choose settings; lower log loss is better):")
            st.dataframe(res["tried"], hide_index=True, width="stretch",
                         column_config={"Valid log loss": st.column_config.NumberColumn(format="%.4f")})


# ---------- Drafting Assistant: turn-by-turn draft room ----------
def _dr_actions():
    return st.session_state.setdefault("dr_actions", [])


def _dr_steps():
    return dm.DRAFT_FORMATS[st.session_state.get("dr_format", dm.DEFAULT_FORMAT)]


def _dr_lock(hero, role=None):
    """Callback: the side whose turn it is takes `hero` (a ban, or a pick in `role`)."""
    acts, steps = _dr_actions(), _dr_steps()
    if hero and len(acts) < len(steps):
        side, kind = steps[len(acts)]
        if kind == "ban" or role:
            acts.append({"side": side, "kind": kind, "hero": hero, "role": role if kind == "pick" else None})


def _dr_undo():
    if _dr_actions():
        _dr_actions().pop()


def _dr_reset():
    _dr_actions().clear()


def _dr_swap_teams():
    ss = st.session_state
    ss["blue_team"], ss["red_team"] = ss.get("red_team"), ss.get("blue_team")


def _dr_next_game():
    """Next game of a series: sides swap, so the teams swap colours and the draft starts again."""
    _dr_reset()
    _dr_swap_teams()


def _get_model(hl, tmax, auto, force=False):
    """The trained model for the chosen settings. Returns (result, state, note, group, version); state is "fresh" or "stale" (an older model while a
    newer one trains in the background). Raises ValueError when there is too little data to train."""
    if not auto:
        return _fit_sel(df, hl, tmax), "fresh", "", None, None
    group, version = ("auto", hl, tmax), modelstore.data_signature("data")
    default = hl == "auto" and tmax is None and not force  # only the default setting has a saved model
    with st.spinner("Training on all cached tournaments… (once per data update; this can take a minute)"):
        res, state = modelstore.MANAGER.get(group, version, lambda: dm.fit(core.cached_games("data", tmax), hl), _saved_model if default else None)
    return res, state, modelstore.MANAGER.note(group), group, version


def _model_panel():
    """Model tab: what the model is trained on, how reliable it is. Returns (training result, side-neutral flag, notice) or None."""
    fp = hero_sync.data_fingerprint("data")
    c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
    modes = (["All cached tournaments"] if fp else []) + ["My current selection"]
    mode = c1.segmented_control("Train on", modes, default=modes[0], key="draft_train_on",
                                help="All cached tournaments: no need to choose anything, the model uses every game saved in the app's data folder and "
                                     "trusts recent games more. My current selection: only the games from your sidebar filters.") or modes[0]
    hl = c2.select_slider("Recent games count more", ["Auto", 30, 60, 120, 240, 0], value="Auto", key="draft_hl",
                          format_func=lambda x: x if x == "Auto" else ("Equal weight" if not x else f"Half-life {x} days"),
                          help="Auto tries several settings on older games and keeps the best one. A game this many days older counts half as much: "
                               "shorter follows the current meta more closely, but learns from fewer games.")
    hl = "auto" if hl == "Auto" else (hl or None)
    force = c3.button("Retrain", help="Forget the trained and the saved model and train again now")
    if force:
        modelstore.MANAGER.clear()
        _fit_sel.clear()
    tsel = st.segmented_control("Tournament tiers", ["All tiers", "Tier 1–2", "Tier 1"], default="All tiers", key="draft_tiers",
                                help="Which tournaments the model learns from and is tested on. Tier 1 = the biggest events. Fewer tiers means fewer games but games closer to the "
                                     "pro meta you care about; check the 'Does the edge hold' table after changing it.") or "All tiers"
    tmax = {"All tiers": None, "Tier 1–2": 2, "Tier 1": 1}[tsel]
    try:
        res, state, note, group, version = _get_model(hl, tmax, bool(mode == modes[0] and fp), force)
    except ValueError as e:
        st.warning(str(e))
        return None
    stale_msg = ""
    if state == "stale":
        err = modelstore.MANAGER.error(group, version)
        stale_msg = (f"Showing the model trained on {res.get('trained_at', 'an earlier day')} ({res['n_all']:,} games, up to {res['date_max']:%d %b %Y}). "
                     + (f"Retraining with the newer data failed ({err}); this model stays in use." if err
                        else "Newer data is being learned in the background; this page reloads by itself when it is ready."))
        if not err:
            _wait_for_model(group, version)
    f, best = res["f"], res["name"]
    if note:
        st.caption(note)
    rec = "equal weight" if not res["half_life"] else f"{res['half_life']:.0f}-day half-life"
    st.caption(f"{best} model · trained {res.get('trained_at', '')} on {res['n_all']:,} games ({res['date_min']:%b %Y} – {res['date_max']:%d %b %Y})"
               f" · recency: {rec}{' (chosen automatically)' if res.get('auto') else ''}"
               f" · team information: {res['team_mode']}" + (f" (rating K={res['elo_k']}, ramp {res['elo_ramp']})" if res["team_mode"] != "label" else "")
               + f" · hero pairs: {'on' if res['pairs'] else 'off'}"
               + (f" · hero form: {res['form_half_life']}-day memory" if res.get("form_half_life") else " · hero form: off")
               + (f" · older patches count x{res['patch_weight']} each" if res.get("patch_weight", 1) != 1 else "")
               + (" · all cached tournaments" if mode == modes[0] and fp else " · your current selection"))
    if res.get("tier_counts"):
        st.caption("Games by tournament tier: " + " · ".join(f"tier {int(t)}: {n:,}" for t, n in res["tier_counts"].items() if t == t)
                   + (f" · newest patch in the data: {max(res['patch_counts'])} ({res['patch_counts'][max(res['patch_counts'])]:,} games)" if res.get("patch_counts") else ""))
    if mode == modes[0] and fp:
        with st.expander("What the data contains"):
            cv = _coverage(fp)
            g = max(cv["games"], 1)
            st.dataframe(pd.DataFrame([
                ("Finished games", cv["games"], "all"), ("Complete 5-hero drafts", cv["picks5"], f"{cv['picks5'] / g:.0%}"), ("Patch recorded", cv["patch"], f"{cv['patch'] / g:.0%}"),
                ("Tournament tier recorded", cv["tier"], f"{cv['tier'] / g:.0%}"), ("Game length recorded", cv["length"], f"{cv['length'] / g:.0%}"),
                ("Map mode recorded", cv["mapmode"], f"{cv['mapmode'] / g:.0%}"),
                ("Player named for each hero", cv["slot_players"], f"{cv['slot_players'] / g:.0%}"),
                ("Matches with both lineups listed", cv["lineup5"], f"{cv['lineup5'] / max(cv['matches'], 1):.0%} of {cv['matches']:,} matches")],
                columns=["What", "Count", "Share"]), hide_index=True, width="stretch")
            st.caption("The model can only use what is recorded. Player-level features need a player named for each hero, which Liquipedia does not record here, "
                       "so they are not possible from this source. Map modes: " + (", ".join(f"{k} ({v})" for k, v in cv["mapmodes"].items()) or "none recorded") + ".")
    neutral = st.toggle("Side-neutral probabilities", value=True, key="draft_neutral",
                        help="On: the blue-side advantage is removed, so an empty draft is 50/50 and the numbers show how strong one draft is against the other. "
                             "Off: the model's raw probability, which includes the blue-side advantage seen in the data.")
    if neutral:
        st.caption(f"Blue side advantage in the model: {float(dm._sig(res['side_logit'])) * 100 - 50:+.1f} pts (blue won {res['blue_rate']:.1%} of all games, "
                   f"{res['blue_rate_test']:.1%} of the newest ones){'; re-estimated on the newest games' if res.get('side_corrected') else ''}. It is removed from the numbers.")
    _reliability(res)
    miss = [h for h in f.heroes if h not in dm.CURATED_PROFILES]
    if not dm.CURATED_PROFILES:
        st.warning("hero_data.py not found: tags, composition notes and role limits are disabled.")
    elif miss:
        n_new, n_var = sum(h in dm.AUTO_NEW for h in miss), sum(h in dm.AUTO_VARIANT for h in miss)
        st.caption(f"⚠️ {len(miss)} heroes have no curated profile in hero_data.py: {', '.join(miss[:10])}{'…' if len(miss) > 10 else ''}. "
                   + (f"{n_new} use an auto-generated draft (role only, no tags)" if n_new else "")
                   + (", " if n_new and n_var else "") + (f"{n_var} are spelling variants of a curated hero (profile copied)" if n_var else "")
                   + ("." if n_new or n_var else "Add them to hero_data.py."))
    return res, neutral, stale_msg


def _manual_board(f):
    """The free board: every pick and ban chosen by hand, in any order. Returns (state, heroes already used)."""
    keys = [f"{s}_{r}" for s in ("blue", "red") for r in dm.ROLES] + ["blue_bans", "red_bans"]
    flat = lambda v: v if isinstance(v, list) else ([v] if v else [])
    used = {h for k in keys for h in flat(st.session_state.get(k))}
    opts = lambda k: [h for h in f.heroes if h not in used or h in flat(st.session_state.get(k))]
    state = {}
    for col, s, icon in zip(st.columns(2), ("blue", "red"), ("🔵", "🔴")):
        with col.container(border=True):
            st.subheader(f"{icon} {s.title()}")
            pk = {r: st.selectbox(r, opts(f"{s}_{r}"), index=None, placeholder="Select hero", key=f"{s}_{r}") for r in dm.ROLES}
            bans = st.multiselect("Ban", opts(f"{s}_bans"), max_selections=5, key=f"{s}_bans")
            state[s] = {"picks": {r: h for r, h in pk.items() if h}, "bans": bans, "team": st.session_state.get(f"{s}_team") or ""}
    return state, used


def _board_view(state, acting=None):
    """Read-only board: picks by role and bans of both sides; the side whose turn it is is marked."""
    for col, s, icon in zip(st.columns(2), ("blue", "red"), ("🔵", "🔴")):
        with col.container(border=True):
            st.markdown(f"**{icon} {s.title()}{' · ' + state[s]['team'] if state[s]['team'] else ''}{'  ▶ to act' if acting == s else ''}**")
            st.markdown("  \n".join(f"{r}: **{state[s]['picks'].get(r, '—')}**" for r in dm.ROLES))
            st.caption("Bans: " + (", ".join(state[s]["bans"]) or "—"))


def _suggestion_panel(f, res, state, used, side, phase, s0, quick):
    """Suggestions for `side` doing `phase` (PICK or BAN). quick=True adds one-click buttons that lock the suggestion in."""
    filt, qbox, table = st.expander("Suggestion filters"), st.container(), st.container()
    tgt_team = state[side if phase == "PICK" else ("red" if side == "blue" else "blue")]["team"]
    with filt:
        strict = st.toggle("Limit to heroes' usual roles", value=True, key="sg_strict")
        mn = st.slider("Minimum history (picks in that role)", 0, 50, 10, key="sg_min",
                       help="Heroes with fewer picks in that role are not suggested: the model has little to learn from for them.")
        min_pool = 0
        if tgt_team:
            if st.toggle(f"Only heroes {tgt_team} has played recently (its last 60 games)", value=False, key="sg_pool",
                         help="Keeps suggestions realistic: heroes the team has never played in its recent games are hidden."):
                min_pool = st.slider("Minimum recent picks by that team", 1, 10, 2, key="sg_pool_min")
        else:
            st.caption("Choose that side's team to see its own record with each hero and to limit suggestions to heroes it plays.")
    sg = dm.suggest(f, res["model"], state, side, phase, [h for h in f.heroes if h not in used], strict_roles=strict, s0=s0, stats=res["hero_stats"],
                    min_picks=mn, evid={"syn": res["syn"], "ctr": res["ctr"]}, pools=res["team_pool"], min_pool=min_pool)
    if sg.empty:
        with table:
            st.info("No suggestion fits these filters. Lower the minimum history or untick the role limit.")
        return sg
    if quick:
        with qbox:
            st.caption("One click takes it:")
            for col, (i, r) in zip(st.columns(min(5, len(sg))), sg.head(5).iterrows()):
                warn = r.get("Matchup check", "")
                col.button(("⚠️ " if warn else "") + (f"{r.Hero} · {r.Role}" if phase == "PICK" else f"Ban {r.Hero}"), key=f"dr_q_{len(_dr_actions())}_{i}",
                           on_click=_dr_lock, args=(r.Hero, r.Role if phase == "PICK" else None), width="stretch", help=warn or None)
    pc = sg.columns[2]
    with table:
        st.dataframe(sg, hide_index=True, width="stretch", column_config={
            pc: pct(pc), "Win % in role": pct("Win % in role"), "Team win %": pct("Team win %"),
            "Team picks": st.column_config.NumberColumn("Team picks", help="Times the team that would play this hero (the opponent, for a ban) picked it in its last 60 games."),
            "Matchup check": st.column_config.TextColumn("Matchup check", width="medium",
                                                         help="⚠️ appears only for a clearly bad record (20+ games and even the optimistic end of the 95% range is below 50%) against a hero "
                                                              "already on the other side; for a ban: a clearly good record against one of your heroes. It never changes the ranking."),
            "Why": st.column_config.TextColumn("Why", width="large", help="From the games in the data: records of this hero against the heroes already picked on the other side, "
                                                                          "and together with the heroes already picked on its own side (wins-losses, at least 8 games)."),
            sg.columns[3]: st.column_config.NumberColumn(sg.columns[3], format="%+.1f",
                                                         help="Pick: how much the win probability of the acting side rises with this hero. Ban: how much it would drop if the opponent took it."),
            "Picks": st.column_config.NumberColumn("Picks", help="Times this hero was played in this role in the training data.")})
        st.caption("Ordered by the biggest gain" if phase == "PICK" else "Ordered by the biggest loss if the opponent gets the hero")
        st.caption("One step ahead: it does not predict what the opponent takes next · a hero with a low Picks count is a guess, not a pattern · "
                   "'Why' is evidence from past games (records of 8+ games), not a rule: the win probability comes from the model · "
                   "⚠️ marks a clearly losing matchup (or, for a ban, a clear threat to your heroes) and does not change the order.")
    return sg


def _analysis_tab(f, res, state, s0, p):
    """Analysis tab: team ratings, series odds, composition, what drives the draft, and a review once all ten picks are in."""
    if res["team_mode"] in ("rating", "both") and (state["blue"]["team"] or state["red"]["team"]):
        rt = lambda t: f"{res['ratings'].get(t, 1500):.0f}" if t else "-"
        st.caption(f"Team rating from results (1500 = average; a team counts fully after 10 games): "
                   f"{state['blue']['team'] or '—'} {rt(state['blue']['team'])} · {state['red']['team'] or '—'} {rt(state['red']['team'])}.")
    n = st.segmented_control("Series format", [1, 3, 5, 7], default=3, format_func=lambda x: f"BO{x}", key="dr_bo") or 3
    sp = dm.series_probs(p, n)
    st.altair_chart(bars(pd.DataFrame({"Skor (Blue-Red)": list(sp), "Probability %": [v * 100 for v in sp.values()]}),
                         "Skor (Blue-Red)", "Probability %", horizontal=False, h=220), width="stretch")
    st.markdown("**Composition notes**")
    for col, s in zip(st.columns(2), ("blue", "red")):
        col.markdown(f"**{s.title()}**\n\n" + "\n\n".join(dm.explain(state[s]["picks"])))
    if any(state[s]["picks"] or state[s]["bans"] for s in ("blue", "red")):
        st.markdown("**What each pick, ban and team is worth in this draft**")
        _, ct = dm.contributions(f, res["model"], state, s0, True, res["hero_stats"], 10)
        st.dataframe(ct, hide_index=True, width="stretch", column_config={"Effect (pts)": st.column_config.NumberColumn("Effect (pts)", format="%+.1f")})
        st.caption("Points of win probability for its own side, compared with a typical pick in that role (a ban or team: compared with not having it). "
                   "Association from past games, not proof of cause.")
    if all(len(state[s]["picks"]) == 5 for s in ("blue", "red")):
        st.markdown("**Where a different pick would have helped most**")
        rv = dm.review(f, res["model"], state, s0, res["hero_stats"], 10, True)
        st.dataframe(rv, hide_index=True, width="stretch")


def draft():
    st.title("Drafting Assistant")
    t_draft, t_an, t_model = st.tabs(["🎯 Draft", "📊 Analysis", "⚙️ Model"])
    with t_model:
        out = _model_panel()
    if out is None:
        with t_draft:
            st.warning("The model is not ready: see the Model tab.")
        return
    res, neutral, stale_msg = out
    f, model = res["f"], res["model"]
    s0 = res["side_logit"] if neutral else 0.0
    with t_draft:
        if stale_msg:
            st.info(stale_msg)
        top = st.columns([3, 3, 1, 4], vertical_alignment="bottom")
        top[0].selectbox("🔵 Blue team", f.teams, index=None, placeholder="Optional", key="blue_team")
        top[1].selectbox("🔴 Red team", f.teams, index=None, placeholder="Optional", key="red_team")
        top[2].button("⇄", help="Swap the two teams (blue becomes red and the other way round)", on_click=_dr_swap_teams, width="stretch")
        way = top[3].segmented_control("Input", ["Step by step", "Manual board"], default="Step by step", key="dr_input",
                                       help="Step by step follows the real draft order and knows whose turn it is. Manual board lets you fill any pick or ban in any order.") or "Step by step"
        bt, rt_ = st.session_state.get("blue_team") or "", st.session_state.get("red_team") or ""
        if way == "Manual board":
            state, used = _manual_board(f)
            acting, steps, acts = None, [], []
        else:
            fm = st.selectbox("Draft order", list(dm.DRAFT_FORMATS), key="dr_format", on_change=_dr_reset,
                              help="Tournament order as documented by public draft tools (bans 3+3, 6 picks, bans 2+2, 4 picks). Check it against your league's rulebook. "
                                   "Changing it restarts the draft.")
            steps, acts = dm.DRAFT_FORMATS[fm], _dr_actions()
            state, used = dm.board_state(acts, bt, rt_), {a["hero"] for a in acts}
            done = len(acts) >= len(steps)
            acting = None if done else steps[len(acts)][0]
            b1, b2, b3 = st.columns(3)
            b1.button("↩ Undo last", on_click=_dr_undo, disabled=not acts, width="stretch")
            b2.button("🗑 Reset draft", on_click=_dr_reset, disabled=not acts, width="stretch")
            b3.button("🔄 Next game (swap sides)", on_click=_dr_next_game, width="stretch",
                      help="New draft with the two teams on the opposite colours, as in a series.")
            if done:
                st.success("Draft complete. The Analysis tab shows what each pick was worth and where a different pick would have helped most.")
            else:
                st.progress(len(acts) / len(steps), text=f"Step {len(acts) + 1} of {len(steps)} · "
                                                         f"{'🔵' if acting == 'blue' else '🔴'} {dm.step_label(steps, len(acts))}")
        _board_view(state, acting)
        p, q = (float(dm.neutralize(dm.p_blue(f, model, state, ut), s0)) for ut in (True, False))
        for col, (lab, v) in zip(st.columns(2), [("Draft + team history", p), ("Draft only (team blanked)", q)]):
            col.progress(v, text=f"{lab}: 🔵 {v:.0%}  ·  🔴 {1 - v:.0%}")
        if neutral:
            st.caption("Side-neutral: the blue-side advantage is removed (switch in the Model tab).")
        if way == "Manual board":
            c1, c2 = st.columns(2)
            phase = c1.segmented_control("I want to", ["PICK", "BAN"], default="PICK", format_func=lambda x: "Pick a hero" if x == "PICK" else "Ban a hero", key="sg_phase") or "PICK"
            side = c2.segmented_control("I am playing", ["blue", "red"], default="blue", format_func=lambda x: "🔵 Blue" if x == "blue" else "🔴 Red", key="sg_side") or "blue"
            st.subheader("Suggestions")
            _suggestion_panel(f, res, state, used, side, phase, s0, quick=False)
        elif acting:
            kind = steps[len(acts)][1]
            icon = "🔵" if acting == "blue" else "🔴"
            st.subheader(f"{icon} {acting.title()} {'picks' if kind == 'pick' else 'bans'} now")
            avail = [h for h in f.heroes if h not in used]
            c1, c2, c3 = st.columns([3, 2, 2], vertical_alignment="bottom")
            hero = c1.selectbox("Hero", avail, index=None, placeholder="Search a hero", key=f"dr_hero_{len(acts)}")
            role = None
            if kind == "pick":
                open_r = [r for r in dm.ROLES if r not in state[acting]["picks"]]
                dflt = dm.best_role(hero, state[acting]["picks"], res["hero_stats"]) if hero else None
                role = c2.selectbox("Role", open_r, index=open_r.index(dflt) if dflt in open_r else 0, key=f"dr_role_{len(acts)}_{hero}")
            c3.button("🔒 Lock in", type="primary", on_click=_dr_lock, args=(hero, role), disabled=not hero, width="stretch")
            _suggestion_panel(f, res, state, used, acting, "PICK" if kind == "pick" else "BAN", s0, quick=True)
    with t_an:
        _analysis_tab(f, res, state, s0, p)


def _trained():
    """The draft model for the replay and scouting pages: same data source, recency and tier setting as the Drafting Assistant page (shared in memory)."""
    hl = st.session_state.get("draft_hl", "Auto")
    hl = "auto" if hl == "Auto" else (hl or None)
    tmax = {"All tiers": None, "Tier 1–2": 2, "Tier 1": 1}.get(st.session_state.get("draft_tiers"), None)
    res, *_ = _get_model(hl, tmax, bool(hero_sync.data_fingerprint("data")) and st.session_state.get("draft_train_on") in (None, "All cached tournaments"))
    return res


def _naive(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize(None) if ts.tzinfo else ts


def replay():
    st.title("Draft Replay")
    st.caption("Review the draft of a finished game: what every hero was worth, where another pick would have helped, and how the win probability moves "
               "as the draft fills up. Games come from your sidebar filters.")
    try:
        res = _trained()
    except ValueError as e:
        st.warning(str(e))
        return
    f = res["f"]
    c1, c2 = st.columns([1, 2])
    team = team_pick("rp_team", c1)
    d = df if not team else df[(df.blue == team) | (df.red == team)]
    d = d[(d.blue_picks.str.len() == 5) & (d.red_picks.str.len() == 5)].sort_values("date", ascending=False).head(300)
    if d.empty:
        st.info("No games with a complete draft (5 picks per side) in the selected data.")
        return
    games = list(d.itertuples())
    won = lambda g: g.blue if g.winner == "blue" else g.red
    i = c2.selectbox("Game (newest first)", range(len(games)), key="rp_game",
                     format_func=lambda k: f"{games[k].date:%d %b %Y} · {games[k].blue} 🔵 vs 🔴 {games[k].red} · {won(games[k])} won")
    row = games[i]
    state, names = dm.with_elo(dm._state(row), *_pre_for(res)), {"blue": row.blue, "red": row.red}  # pre-game team ratings, not today's
    c3, c4, c5 = st.columns(3)
    use_team = c3.toggle("Include team strength", value=True, key="rp_use_team", help="Off: judge the heroes and bans only, as if the teams were unknown.")
    neutral = c4.toggle("Side-neutral probabilities", value=True, key="rp_neutral", help="Removes the blue-side advantage, as on the Drafting Assistant page.")
    mn = c5.slider("Minimum history for alternatives", 0, 50, 10, key="rp_min", help="Heroes with fewer picks in that role are not offered as alternatives.")
    s0 = res["side_logit"] if neutral else 0.0
    held = _naive(row.date) >= _naive(res["test_from"]) + pd.Timedelta(days=1)  # 1-day margin: game dates and model dates may differ by a time-zone offset
    model = res["model_oos"] if held else res["model"]
    p_full, ct = dm.contributions(f, model, state, s0, use_team, res["hero_stats"], mn)
    pw = p_full if row.winner == "blue" else 1 - p_full
    msg = (f"**{won(row)}** won. Before the game the model gave {won(row)} **{pw:.0%}** ({row.blue} {p_full:.0%} · {row.red} {1 - p_full:.0%}). "
           + ("The model had the winner as the underdog." if pw < .5 else "The model had the winner ahead."))
    (st.success if pw >= .5 else st.warning)(msg)
    st.caption("This game is newer than the data the evaluation model trained on, so the probability is an honest forecast." if held else
               "The model has seen this game in training, so its probability is flattering. Games from the test period (see the Drafting Assistant page) are judged without that advantage.")
    for col, s, icon in zip(st.columns(2), ("blue", "red"), ("🔵", "🔴")):
        t = ct[ct.Side == s]
        with col.container(border=True):
            st.subheader(f"{icon} {names[s]}")
            st.dataframe(t[t.Type == "Pick"][["Role", "Hero", "Effect (pts)"]], hide_index=True, width="stretch",
                         column_config={"Effect (pts)": st.column_config.NumberColumn("Effect (pts)", format="%+.1f",
                                                                                      help="Win probability of this side with the hero minus with a typical pick in that role. Positive = it helped.")})
            bans = t[t.Type == "Ban"]
            if len(bans):
                st.caption("Bans: " + ", ".join(f"{h} ({e:+.1f})" for h, e in zip(bans.Hero, bans["Effect (pts)"])))
            tm = t[t.Type == "Team"]
            if len(tm):
                st.caption(f"Team history: {tm['Effect (pts)'].iloc[0]:+.1f} pts")
    pk = ct[ct.Type == "Pick"].assign(Label=lambda x: x.Hero + " (" + x.Role + ")", Team=lambda x: x.Side.map(names))
    st.altair_chart(alt.Chart(pk).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Label:N", sort="-x", title=None), x=alt.X("Effect (pts):Q", title="Effect on its side's win probability (pts)"),
        color=alt.Color("Side:N", scale=alt.Scale(domain=["blue", "red"], range=["#6C8CFF", "#FF6B7A"]), legend=None),
        tooltip=["Team", "Role", "Hero", alt.Tooltip("Effect (pts):Q", format="+.1f")]).properties(height=300), width="stretch")
    st.subheader("Where a different pick would have helped")
    rv = dm.review(f, model, state, s0, res["hero_stats"], mn, use_team)
    rv = rv.assign(Team=rv.Side.map(names))
    st.dataframe(rv[["Team", "Role", "Picked", "Win prob %", "Better pick", "Win prob % with it", "Gain (pts)"]], hide_index=True, width="stretch",
                 column_config={"Win prob %": pct("Win prob %"), "Win prob % with it": pct("Win prob % with it"),
                                "Gain (pts)": st.column_config.NumberColumn("Gain (pts)", format="%+.1f")})
    st.caption("One-step what-ifs from a model with a modest edge: they point to where the draft looked weakest on paper, not proof that the game would have been won. "
               "The better pick is the best other hero for that role with enough history, with everything else unchanged.")
    st.subheader("Step through the draft")
    steps = dm.replay_steps(state)
    cv = dm.replay_curve(f, model, steps, s0, use_team)
    k = st.slider("Step", 0, len(steps) - 1, len(steps) - 1, key=f"rp_step_{i}_{len(steps)}")
    v = float(cv["Blue win %"].iloc[k]) / 100
    st.progress(v, text=f"🔵 {v:.0%}  ·  🔴 {1 - v:.0%}")
    st.caption(f"Step {k}: {cv['Draft step'].iloc[k]}")
    line = alt.Chart(cv).mark_line(point=True, color="#6C8CFF").encode(
        x=alt.X("Step:Q", axis=alt.Axis(tickMinStep=1)), y=alt.Y("Blue win %:Q", scale=alt.Scale(domain=[0, 100])), tooltip=["Draft step", alt.Tooltip("Blue win %:Q", format=".1f")])
    now = alt.Chart(cv[cv.Step == k]).mark_circle(size=220, color="#FBBF24").encode(x="Step:Q", y="Blue win %:Q")
    mid = alt.Chart(pd.DataFrame({"y": [50]})).mark_rule(strokeDash=[4, 4], color="#888").encode(y="y:Q")
    st.altair_chart((mid + line + now).properties(height=240), width="stretch")
    st.caption("The match data records the final picks and bans but not the order they happened in, so the steps are an assumption: bans first "
               "(blue and red alternating), then picks by role (EXP, Jungle, Mid, Gold, Roam), blue before red. Read the curve as how the final draft builds up, "
               "not as what the teams saw in the draft room.")


def _scout_tables(s, c):
    """Draft habits of one team: top heroes per role, hero pool, signature picks."""
    r = s["roles"]
    cols = c.columns(len(dm.ROLES))
    for col, role in zip(cols, dm.ROLES):
        col.markdown(f"**{role}**")
        x = r[r.Role == role].head(3)
        col.dataframe(x[["Hero", "Picks", "Share %", "Win %"]], hide_index=True, width="stretch",
                      column_config={"Share %": st.column_config.NumberColumn("Share", format="%.0f%%"), "Win %": st.column_config.NumberColumn("Win %", format="%.0f%%")})
    c.markdown("**Hero pool**")
    c.dataframe(s["pool"], hide_index=True, width="stretch", column_config={"Top-3 share %": st.column_config.NumberColumn("Top-3 share %", format="%.0f%%",
                help="Share of their games in that role covered by their three most played heroes. High = easy to prepare against.")})
    c.markdown("**Signature picks** (played much more than the league average)")
    sg = s["signature"].head(8)
    c.dataframe(sg, hide_index=True, width="stretch", column_config={
        "Pick %": st.column_config.NumberColumn("Pick %", format="%.0f%%"), "League pick %": st.column_config.NumberColumn("League pick %", format="%.0f%%"),
        "Lift ×": st.column_config.NumberColumn("Lift ×", format="%.1f", help="Their pick rate divided by the league pick rate."), "Win %": pct("Win %")})


def scout_page():
    st.title("Scouting Report")
    teams = sorted(set(df.blue) | set(df.red))
    c1, c2, c3 = st.columns(3)
    team = c1.selectbox("Team", teams, index=None, placeholder="Choose a team", key="sc_team")
    opp = c2.selectbox("Opponent (optional)", [t for t in teams if t != team], index=None, placeholder="Compare with…", key="sc_opp")
    win = c3.segmented_control("Games to use", ["Last 20", "Last 50", "All"], default="Last 50", key="sc_win",
                               help="Newest games of that team within your sidebar filters. A shorter window follows their current form and meta.") or "Last 50"
    if not team:
        st.info("Choose a team to see how it drafts: favourite heroes per role, signature picks, what opponents ban against it and which of its picks hurt most to lose.")
        return
    last = None if win == "All" else int(win.split()[1])
    s = core.scout(df, team, last, league=df)
    if s is None:
        st.info("This team has no games in the selected data.")
        return
    st.caption(f"{s['games']} games ({s['date_min']:%d %b %Y} – {s['date_max']:%d %b %Y}) from your sidebar filters. The data has no pick order, so first-pick and first-ban habits are not available.")
    if st.button("Team page", key="sc_go_tp", help="Rating over time, results and lineup of this team"):
        _go("team", tp_team=team)
    m = st.columns(4)
    m[0].metric("Win rate", f"{s['win_rate']:.0f}%", f"{s['wins']}-{s['games'] - s['wins']}", border=True, delta_color="off")
    m[1].metric("As blue", "-" if pd.isna(s["blue_win_rate"]) else f"{s['blue_win_rate']:.0f}%", f"{s['blue_games']} games", border=True, delta_color="off")
    m[2].metric("As red", "-" if pd.isna(s["red_win_rate"]) else f"{s['red_win_rate']:.0f}%", f"{s['red_games']} games", border=True, delta_color="off")
    m[3].metric("Last 10", s["form"].replace("W", "🟩").replace("L", "🟥"), border=True)
    notes = core.scout_notes(s)
    if notes:
        with st.container(border=True):
            st.markdown("**Scouting notes**")
            for n in notes:
                st.markdown(f"- {n}")
    tabs = st.tabs(["Draft habits", "Bans", "What to ban against them"] + ([f"vs {opp}"] if opp else []))
    with tabs[0]:
        _scout_tables(s, st)
    with tabs[1]:
        l, r = st.columns(2)
        pc = lambda c: {f"{c} %": st.column_config.NumberColumn("Share of games", format="%.0f%%")}
        l.markdown(f"**Banned by {team}**")
        l.dataframe(s["bans_by"].head(10), hide_index=True, width="stretch", column_config=pc("Bans"))
        r.markdown(f"**Banned against {team}**")
        r.dataframe(s["bans_against"].head(10), hide_index=True, width="stretch", column_config=pc("Bans"))
    with tabs[2]:
        bt = s["ban_targets"]
        st.dataframe(bt.head(12), hide_index=True, width="stretch", column_config={
            "Pick %": st.column_config.NumberColumn("Pick %", format="%.0f%%"), "Win % with": st.column_config.NumberColumn("Win % with", format="%.0f%%"),
            "Win % without": st.column_config.NumberColumn("Win % without", format="%.0f%%"),
            "Edge (pts)": st.column_config.NumberColumn("Edge (pts)", format="%+.0f", help="Win rate with the hero minus win rate in the games without it."),
            "Impact (pts)": st.column_config.NumberColumn("Impact (pts)", format="%.1f", help="Pick rate × edge: the win-rate points they would lose if they played like they do without this hero."),
            "Banned against them %": st.column_config.NumberColumn("Banned against them", format="%.0f%%", help="How often opponents already ban it.")})
        st.caption("Heroes with at least 3 picks, ordered by impact. Win rates without a hero need at least 3 games without it. This shows association, not cause: "
                   "a hero can look strong because the team plays it in easy matchups. A high Impact with a low 'Banned against them' is the most interesting row.")
    if opp:
        so = core.scout(df, opp, last, league=df)
        with tabs[3]:
            if so is None:
                st.info(f"{opp} has no games in the selected data.")
            else:
                hh = core.h2h(df, team, opp)
                x = st.columns(3)
                x[0].metric(team, hh["a_wins"], border=True)
                x[1].metric("Games head-to-head", hh["games"], border=True)
                x[2].metric(opp, hh["b_wins"], border=True)
                st.markdown("**Heroes both teams play often** (at least 10% of each team's games): the likely battleground")
                ct = core.contested(s, so)
                if ct.empty:
                    st.caption("No hero is played by both teams in 10% or more of their games.")
                else:
                    st.dataframe(ct, hide_index=True, width="stretch")
                l, r = st.columns(2)
                for col, sc in ((l, s), (r, so)):
                    col.markdown(f"**{sc['team']}: biggest ban targets**")
                    col.dataframe(sc["ban_targets"][["Hero", "Picks", "Win % with", "Impact (pts)", "Banned against them %"]].head(5), hide_index=True, width="stretch")
                for line in core.scout_notes(so):
                    st.markdown(f"- {opp}: {line}")


_simulate = st.cache_data(show_spinner="Running simulation…")(pm.simulate_groups)


def playoff():
    st.title("Playoff Odds")
    matches = st.session_state.get("matches")
    if not matches:
        st.info("This page needs series-level data. Choose the **Liquipedia** source or upload **Liquipedia JSON** on the Data page.")
        return
    c1, c2 = st.columns(2)
    tour = c1.selectbox("Tournament", sorted({m.get("tournament", "Unknown") for m in matches}))
    ms = [m for m in matches if m.get("tournament", "Unknown") == tour]
    ms_t = ms
    info = pm.stages_of(ms)
    sel = c2.multiselect("Stage", sorted(info), default=pm.default_stage(ms, info))
    ms = pm.filter_stages(ms, sel)
    MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    dfmt = lambda d: f"{d.day} {MON[d.month - 1]}"
    gran = st.segmented_control("Time point unit", ["Auto", "Match days", "Weeks"], default="Auto", key="po_gran",
                                help="Auto uses weeks for long tournaments (4+ weeks) and match days for short ones.")
    _dts = [d for d in (parsing.to_local(m.get("date"), TZ) for m in ms) if pd.notna(d)]
    _nweeks = len({d.normalize() - pd.Timedelta(days=d.weekday()) for d in _dts})
    unit = {"Weeks": "W", "Match days": "D"}.get(gran) or ("W" if _nweeks >= 4 else "D")

    def pstart(s):  # start of the match day, or Monday of the week, that the series date falls in (user's time zone)
        d = parsing.to_local(s, TZ)
        if pd.isna(d):
            return None
        d = d.normalize()
        return d - pd.Timedelta(days=d.weekday()) if unit == "W" else d
    periods = sorted({p for p in (pstart(m.get("date")) for m in ms) if p is not None})
    pnum = {p: i + 1 for i, p in enumerate(periods)}
    plabel = ((lambda p: f"Week {pnum[p]} ({dfmt(p)} – {dfmt(p + pd.Timedelta(days=6))})") if unit == "W"
              else (lambda p: f"Day {pnum[p]} ({p:%a} {dfmt(p)})"))
    pend = pd.Timedelta(days=6, hours=23, minutes=59) if unit == "W" else pd.Timedelta(hours=23, minutes=59)
    cut, pick = None, None
    if len(periods) > 1:
        opts = ["Season start"] + [f"End of {plabel(p)}" for p in periods]
        pick = st.select_slider("Simulation time point", opts, value=opts[-1],
                                help=f"League state at the end of the selected {'week' if unit == 'W' else 'match day'} ({TZL}). "
                                     "Matches after this point are treated as unplayed, so you can change their results in the scenarios section.")
        if pick != opts[-1]:
            cut = pd.Timestamp("1970-01-01") if pick == "Season start" else periods[opts.index(pick) - 1] + pend
    teams, played, unplayed, actual, full = pm.split_matches(ms, cut, TZ)
    if len(teams) < 2:
        st.warning("No matches for this selection.")
        return
    if actual:
        st.caption(f"Time point: {pick}. {len(actual)} series that were actually played afterwards are treated as unplayed.")
    elif not unplayed:
        st.info("All series in this selection are finished, so the outcome is certain. Move the **Simulation time point** back to see mid-season odds or to change a series result.")
    nwo = pm.count_walkovers(ms)
    if nwo:
        st.caption(f"{nwo} series in this selection are walkovers/forfeits. Their result counts as a series win; game difference uses the games actually played (0 if none).")
    cfg = pm.load_config(tour)
    sinfo, _ri = {}, (globals().get("REG") or {}).get(tour)
    if _ri:
        try:
            sinfo = pm.standings_info(loader.load_standings(tour, _ri))
        except Exception as e:
            st.caption(f"Liquipedia standings are unavailable ({e}).")
    s_one = sinfo.get(sel[0]) if len(sel) == 1 else None
    fmts = {"single_table": "Single table", "groups": "Groups"}
    saved = pm.has_config(tour)
    _gs_std, _gs_sec = (s_one or {}).get("groups"), pm.auto_groups(ms)
    _idle = set(teams) - {t for _a, _b, *_r in full for t in (_a, _b)}  # teams without a finished series
    auto_g = pm.pick_groups(teams, _gs_std, _gs_sec, may_miss=_idle)  # a grouping is only used if it covers every team (teams with no played series may be missing)
    g_src = "the Liquipedia standings" if (auto_g and auto_g is _gs_std) else "the match data (section field)"
    fmt_default = cfg["format"] if saved and cfg["format"] in fmts else ("groups" if auto_g else "single_table")
    fmt = st.segmented_control("Format", list(fmts), format_func=fmts.get, default=fmt_default) or "single_table"
    if auto_g and not saved:
        st.caption(f"Groups were detected automatically from {g_src}.")
    elif _gs_std and not auto_g and not saved:
        st.warning("Liquipedia lists several standings tables for this stage, but they do not cover the teams in the match data, so they were not used. Assign groups manually.")
    groups = {"All": teams}
    if fmt == "groups":
        g0 = {t: g for g, ts in cfg["groups"].items() for t in ts} or {t: g for g, ts in auto_g.items() for t in ts}  # saved config, else groups from Liquipedia standings or match sections
        miss = [t for t in teams if t not in g0]
        ge = st.data_editor(pd.DataFrame({"Team": teams, "Group": [g0.get(t, "—" if g0 else "A") for t in teams]}), hide_index=True,
                            disabled=["Team"], key=f"grp_{tour}_{_h(g0)}", width="stretch")
        groups = {}
        for t, g in zip(ge.Team, ge.Group):
            if str(g).strip() not in ("—", "-", ""):
                groups.setdefault(str(g), []).append(t)
        if miss and g0:
            st.caption("Not in any Liquipedia group and left out of the simulation: " + ", ".join(miss)
                       + ". If they belong in a group, type its name in the Group column.")
    br0 = cfg["brackets"]
    if not saved and s_one and s_one["brackets"]:
        br0 = s_one["brackets"]
        st.caption("Groups and brackets were read from the Liquipedia standings. Edit them if needed.")
    elif not saved and len(sel) == 1:
        _inf = pm.infer_brackets(ms_t, sel[0], groups if fmt == "groups" else None)
        if _inf:
            br0 = _inf
            st.caption("Brackets were inferred from the teams that reached later stages. Edit them if the league rules differ.")
    if not saved and br0 is cfg["brackets"]:
        st.warning("These are generic default brackets, not read from Liquipedia"
                   + ("; select a single stage to load them automatically." if len(sel) != 1
                      else (" (no standings were found for this stage)." if _ri else " (Liquipedia standings need the Liquipedia source).")))
    lr = pm.league_rules(s_one, full) if s_one else None
    rules = None
    if s_one and s_one["tiebreakers"]:
        if lr and lr["ok"]:
            st.caption("Liquipedia tie-breakers for this stage: " + " → ".join(s_one["tiebreakers"])
                       + (f". Points rule worked out from the standings: {lr['text']}" if lr["text"] else "") + ".")
            if st.toggle("Rank by the league's own rules", value=True, key=f"po_lr_{tour}_{sel[0]}",
                         help="On: the league's points rule and tie-break order decide the ranking, tie-breakers between tied teams use only their "
                              "matches against each other, and teams still tied are ordered at random. Off: series wins → game difference → "
                              "head-to-head game difference → random."):
                rules = {"crit": lr["crit"], "rule": lr["rule"]}
        else:
            st.caption("Liquipedia tie-breakers for this stage: " + " → ".join(s_one["tiebreakers"]) +
                       ". This simulator ranks by series wins → game difference → head-to-head → random"
                       + (f" (the league's own rules are not used because {lr['note']})." if lr else "."))
    st.caption("Bracket: the rank (within the group if the format is Groups) decides each team's fate. Leave 'end' empty to run to the last rank.")
    be = st.data_editor(pd.DataFrame(br0), num_rows="dynamic", key=f"br_{tour}_{_h(br0)}", width="stretch",
                        column_config={"start": st.column_config.NumberColumn("start", min_value=1, step=1),
                                       "end": st.column_config.NumberColumn("end", min_value=1, step=1),
                                       "name": st.column_config.TextColumn("name")})
    brackets = [{"start": int(r["start"]), "end": None if pd.isna(r.get("end")) else int(r["end"]), "name": str(r["name"])}
                for r in be.to_dict("records") if pd.notna(r.get("start")) and pd.notna(r.get("name"))]
    fkey = lambda a, b, dt: f"fo_{tour}_{a}_{b}_{dt}_{int((a, b, dt) in actual)}"
    forced = {}

    def _use_actual(rows):
        for a, b, dt, bo in rows:
            if (a, b, dt) in actual:
                st.session_state[fkey(a, b, dt)] = pm.actual_label(a, b, actual[(a, b, dt)])
    if unplayed:
        byweek = {}
        for u in unplayed:
            byweek.setdefault(pstart(u[2]), []).append(u)
        st.subheader(f"Scenarios ({len(unplayed)} series not yet played)")
        with st.form(f"scenarios_{tour}", border=False):
            st.caption(f"Changes apply when you press **Apply scenarios**, so the page does not rerun on every selection. Times in {TZL}.")
            if actual:
                st.form_submit_button("Use actual results for all these series", on_click=_use_actual, args=(unplayed,),
                                      help="Then change only the series whose result you want to test differently.")
            for w in sorted(byweek, key=lambda x: (x is None, x)):
                rows = byweek[w]
                name = plabel(w) if w in pnum else "No date"
                vals = [st.session_state.get(fkey(a, b, dt), "Random") for a, b, dt, bo in rows]
                chg = sum(not (v == "Random" or v.startswith("Actual result")) for v in vals)
                with st.expander(f"{name} · {len(rows)} series" + (f" · ✏️ {chg} changed" if chg else "")):
                    if any((a, b, dt) in actual for a, b, dt, bo in rows):
                        st.form_submit_button(f"Use actual results · {name.split(' (')[0]}", on_click=_use_actual, args=(rows,))
                    cols = st.columns(3)  # series cards in 3 columns to save vertical space
                    for i, (a, b, dt, bo) in enumerate(rows):
                        lab = pm.outcome_labels(a, b, bo, actual.get((a, b, dt)))
                        d = parsing.to_local(dt, TZ)
                        with cols[i % 3]:
                            st.markdown(f"**{a}** vs **{b}**  \n:gray[{'' if pd.isna(d) else f'{dfmt(d)} {d:%H:%M}'} · BO{bo}]")
                            pk = st.selectbox("Result", [x for x, _ in lab], key=fkey(a, b, dt), label_visibility="collapsed")
                        if dict(lab)[pk] != "random":
                            forced[(a, b, dt)] = dict(lab)[pk]
            st.form_submit_button("Apply scenarios", type="primary")
    else:
        st.caption("No unplayed series at this time point, so there are no scenarios to set. Move the simulation time point back to test what-ifs.")
    c1, c2 = st.columns([2, 1])
    mode = {"Based on team strength": "strength", "50/50 game odds": "even"}[
        c1.segmented_control("Odds model", ["Based on team strength", "50/50 game odds"],
                             default="Based on team strength") or "Based on team strength"]
    n_sim = c2.select_slider("Number of simulations", [1000, 2000, 5000, 10000, 20000], value=5000)
    if st.button("Run simulation", type="primary"):
        st.session_state["po_ran"] = True
    if not st.session_state.get("po_ran"):
        return
    cur, res, heat = _simulate(tuple(played), tuple(unplayed), tuple(full), forced, brackets, groups, n_sim, mode, bool(actual), rules)
    cfgc = {c: st.column_config.ProgressColumn(c, format="%.1f%%", min_value=0, max_value=100) for c in res if c.endswith("(%)")}
    cfgc["Avg. rank"] = st.column_config.NumberColumn(format="%.2f")
    group_names = list(dict.fromkeys(cur.Group))
    names = [b["name"] for b in brackets]
    base_pal = ["#4ADE80", "#6C8CFF", "#FBBF24", "#A78BFA", "#38BDF8"]
    pal = base_pal[:len(names)] if len(names) < 2 else base_pal[:len(names) - 1] + ["#F87171"]

    def charts(res_g, heat_g):
        order, h = list(res_g.Team), max(200, 34 * len(res_g))
        bc = [c for c in res_g if c.endswith("(%)")]
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Odds per bracket**")
            if bc:
                long = res_g.melt(id_vars=["Team"], value_vars=bc, var_name="Bracket", value_name="Probability %")
                long["Bracket"] = long.Bracket.str.replace(" (%)", "", regex=False)
                st.altair_chart(alt.Chart(long).mark_bar().encode(
                    y=alt.Y("Team:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)),
                    x=alt.X("Probability %:Q", title=None, scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color("Bracket:N", sort=names, scale=alt.Scale(domain=names, range=pal),
                                    legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Team", "Bracket", alt.Tooltip("Probability %:Q", format=".1f")]).properties(height=h), width="stretch")
            else:
                st.caption("No brackets are set, so there are no bracket odds to chart.")
        with c2:
            st.markdown("**Rank distribution**")
            base = alt.Chart(heat_g).encode(x=alt.X("Rank:O", title="Rank", axis=alt.Axis(labelAngle=0)),
                                            y=alt.Y("Team:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)))
            rect = base.mark_rect(cornerRadius=3, stroke="#0E1117", strokeWidth=2).encode(
                color=alt.Color("Probability %:Q", scale=alt.Scale(type="sqrt", domain=[0, 100], range=["#1E2638", "#6C8CFF"]), legend=None),
                tooltip=["Team", "Rank", alt.Tooltip("Probability %:Q", format=".1f")])
            text = base.mark_text(fontSize=12).encode(
                text=alt.condition(alt.datum["Probability %"] >= 1, alt.Text("Probability %:Q", format=".0f"), alt.value("")),
                color=alt.condition(alt.datum["Probability %"] > 55, alt.value("#0E1117"), alt.value("#E6E9F0")))
            st.altair_chart((rect + text).properties(height=h), width="stretch")
            st.caption("Numbers = probability (%) that the team finishes at that rank. Blank = below 1%.")

    def show_group(g, head):  # one group: its own standings, odds and charts
        cur_g, res_g = cur[cur.Group == g].drop(columns="Group"), res[res.Group == g].drop(columns="Group")
        head("Standings at this time point")
        st.dataframe(cur_g, hide_index=True, width="stretch")
        head("Final odds")
        st.dataframe(res_g, hide_index=True, width="stretch", column_config=cfgc)
        charts(res_g, heat[heat.Group == g])
    if len(group_names) == 1:
        show_group(group_names[0], st.subheader)
    else:  # one tab per group, plus a combined table for comparing groups
        for tab, g in zip(st.tabs(group_names + ["All groups"]), group_names + [None]):
            with tab:
                if g is None:
                    st.markdown("**Standings at this time point**")
                    st.dataframe(cur, hide_index=True, width="stretch")
                    st.markdown("**Final odds**")
                    st.dataframe(res, hide_index=True, width="stretch", column_config=cfgc)
                else:
                    show_group(g, lambda t: st.markdown(f"**{t}**"))
    with st.expander("ℹ️ Assumptions and limitations"):
        st.markdown(("- **Ranking:** the league's own rules (points rule and tie-break order from the Liquipedia standings); teams still tied are ordered at random.\n"
                     if rules else "- **Tie-breakers:** series wins → game difference → head-to-head game difference among tied teams → random.\n") +
                    "- **BO2 draws (1-1)** give no series win. **Walkovers** count as series wins; game difference uses games actually played.\n"
                    "- **Team strength** = smoothed game win rate with the log5 formula; early in a season it is close to 50/50.\n"
                    "- Only **single-table and group** formats are supported (no Swiss or elimination brackets).\n"
                    f"- Dates, days and weeks use your selected time zone (**{TZL}**).\n"
                    "- Results are estimates, not predictions.")
    cfg_json = json.dumps({"format": fmt, "groups": {g: ts for g, ts in groups.items()} if fmt == "groups" else {},
                           "brackets": brackets, "stages": sel}, indent=2, ensure_ascii=False)
    fname = f"{tour.replace(' ', '_')}.json"
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download config", cfg_json, fname, "application/json", width="stretch")
    if d2.button("💾 Save to configs/ on the server", width="stretch"):
        try:
            os.makedirs("configs", exist_ok=True)
            with open(os.path.join("configs", fname), "w", encoding="utf-8") as f:
                f.write(cfg_json)
            st.success("Saved. On Streamlit Cloud this file is lost when the app restarts; download it and commit it to the repository (configs/ folder) to keep it permanently.")
        except OSError as e:
            st.warning(f"Failed to save: {e}")


def data_page():
    """Where the data comes from: source, tournaments to load, list settings, time zone, developer tools. The filters used on every page stay in the sidebar."""
    ss = st.session_state
    st.title("Data")
    st.caption("Where the matches come from and how times are shown. The filters you use on every page (tournaments, stage, time range) are in the sidebar.")
    st.segmented_control("Data source", modes_avail, key="data_src")
    if src == "Liquipedia":
        st.subheader("Tournaments")
        if reg_err:
            st.warning(f"Automatic list failed, using the manual list only: {reg_err}")
        keys = loader.tournament_picker(REG)
        if st.button("Load / refresh data", type="primary", disabled=not keys, help="Fetches the newest matches of all tournaments first, then loads the chosen ones."):
            _load_picked(REG, keys, ss["since"], ss["tier"], quick=True)
            st.rerun()
        if "raw" in ss:
            ts, last = ss.get("loaded_at"), ss["raw"].date.max()
            if ts is not None:
                mins = int((pd.Timestamp.now("UTC") - ts).total_seconds() // 60)
                st.caption(f"Data fetched {mins} min ago" + ("" if pd.isna(last) else f" · latest match {last:%d %b %Y}"))
                if mins > 60 and any(REG.get(k, {}).get("live") for k in ss.get("picked", [])):
                    st.caption("⚠️ Some tournaments are live; click Load to update.")
            with st.expander("Data details"):
                st.dataframe(ss.get("load_info"), hide_index=True, width="stretch")
        else:
            st.caption("Choose tournaments, then click Load. Demo data is shown until then.")
        with st.expander("Tournament list settings"):
            st.number_input("Since year", 2018, 2035, key="since", step=1)
            st.slider("Max tier", 1, 5, key="tier")
            bs = loader._read_json(loader.BULK_FILE) or {}
            if bs and (int(ss["since"]), int(ss["tier"])) != (bs.get("since"), bs.get("tier")):
                st.caption(f"⚠️ The data sync uses since {bs.get('since')} and tier ≤ {bs.get('tier')}. The list here may differ from the stored data.")
            if st.button("Refresh list"):
                loader.clear_registry_cache()
                st.rerun()
    elif src == "Upload file":
        up = st.file_uploader("CSV or Liquipedia JSON", type=["csv", "json"], help="CSV: columns " + ", ".join(core.COLS) + ", heroes separated by '|'.")
        if up and ss.get("_upload_id") != (up.name, up.size):
            read_ok = False
            try:
                if up.name.endswith(".json"):
                    data = json.load(up)
                    ss["matches"] = data
                    ss["raw_upload"] = core.prepare(core.from_liquipedia(data))
                else:
                    ss["raw_upload"] = core.prepare(pd.read_csv(up))
                ss["_upload_id"] = (up.name, up.size)
                read_ok = True
            except Exception as e:
                st.error(f"Could not read the file: {e}")
            if read_ok:
                st.rerun()
        st.caption("Using your uploaded file." if "raw_upload" in ss else "No file uploaded yet: demo data is shown.")
    else:
        st.caption("Using demo data (not real matches).")
    st.subheader("Time zone")
    st.selectbox("Time zone", ["Browser (auto)"] + sorted(zoneinfo.available_timezones()), key="tz_choice", label_visibility="collapsed",
                 help="All dates, days, weeks and match times are shown in this time zone. 'Browser (auto)' uses your browser's.")
    st.caption(f"Currently showing times in {TZL}.")
    if src == "Liquipedia":
        with st.expander("Developer tools"):
            st.caption("Checks of the Liquipedia API and the detected page addresses; you normally do not need these.")
            c1, c2 = st.columns(2)
            diag = c1.button("Test API", width="stretch", help="Show a sample response from the tournament endpoint")
            mpath = st.text_input("Path for match test", value="MSC/2026", help="Sample matches for one page")
            mdiag = c2.button("Test API (match)", width="stretch")
            sdiag = c1.button("Test API (standings)", width="stretch", help="Does the API expose standings and advancement status? (3 requests)")
            bdiag = c2.button("Test API (bulk)", width="stretch", help="Test fetching many tournaments at once (3 requests)")
            if diag:
                st.json(loader.diagnose(int(ss["since"]), int(ss["tier"])))
            if mdiag:
                st.json(loader.diagnose_matches(mpath))
            if sdiag:
                st.json(loader.diagnose_standings(mpath))
            if bdiag:
                st.json(loader.diagnose_bulk(int(ss["since"]), int(ss["tier"])))
            st.markdown("**Detected paths**")
            st.caption("Liquipedia page address of each event and its stage pages. Copy a path for the match API test.")
            st.dataframe(pd.DataFrame([{"Event": k, "League": v.get("league"), "Path": v["path"], "Other pages": ", ".join((v.get("paths") or [])[1:]),
                                        "Live": bool(v.get("live"))} for k, v in REG.items()]), hide_index=True, width="stretch")


# ---------- Match Prep, Team Page, Patch & Tier List ----------
def _go(page_key, **state):
    """Open another page with some of its widgets preset (e.g. the team chosen)."""
    for k, v in state.items():
        st.session_state[k] = v
    st.switch_page(P[page_key])


def _render_sections(items, where=st):
    """Show briefing items (see core.prep_sections) on the page."""
    for kind, x in items:
        if kind in ("h2", "h3"):
            where.markdown(("## " if kind == "h2" else "### ") + x)
        elif kind == "p":
            where.markdown(x)
        elif kind == "ul":
            where.markdown("\n".join(f"- {i}" for i in x))
        elif kind == "table" and len(x.columns):
            where.dataframe(x, hide_index=True, width="stretch")


def _safe_name(*parts):
    return "-".join(re.sub(r"[^A-Za-z0-9]+", "-", p).strip("-") for p in parts)


def prep_page():
    st.title("Match Prep")
    st.caption("One page to prepare for a match: model odds before the draft, head-to-head, how each team drafts and what to ban against them. Download it as a briefing.")
    teams = sorted(set(df.blue) | set(df.red))
    c1, c2, c3 = st.columns(3)
    a = c1.selectbox("Team A", teams, index=None, placeholder="Choose a team", key="mp_a")
    b = c2.selectbox("Team B", [t for t in teams if t != a], index=None, placeholder="Choose the opponent", key="mp_b")
    win = c3.segmented_control("Games per team", ["Last 20", "Last 50", "All"], default="Last 50", key="mp_win",
                               help="Newest games of each team within your sidebar filters. A shorter window follows current form and meta.") or "Last 50"
    if not (a and b):
        st.info("Choose the two teams to build the briefing.")
        return
    last = None if win == "All" else int(win.split()[1])
    prep = core.match_prep(df, a, b, last)
    if prep is None:
        st.info("One of the teams has no games in the selected data.")
        return
    odds, res = None, None
    try:
        res = _trained()
        odds = dm.prep_odds(res["f"], res["model"], a, b, res["side_logit"], blue_rate=res["blue_rate"], played=res.get("games_played"))
    except Exception as e:  # no model (too little data): the briefing works without odds
        st.caption(f"Model odds are not available: {e}")
    window = {"Last 20": "last 20 games of each team", "Last 50": "last 50 games of each team", "All": "all games of each team"}[win]
    sections = core.prep_sections(prep, odds, window, pd.Timestamp.now())
    name = _safe_name("match-prep", a, "vs", b)
    d1, d2, d3 = st.columns([2, 2, 3], vertical_alignment="center")
    d1.download_button("⬇️ Briefing (Markdown)", core.render_md(sections), file_name=name + ".md", mime="text/markdown", width="stretch")
    d2.download_button("⬇️ Briefing (web page)", core.render_html(sections, f"Match prep: {a} vs {b}"), file_name=name + ".html", mime="text/html", width="stretch",
                       help="Open the file in a browser and print it to PDF.")
    d3.caption(f"{prep['a']['games']} games of {a}, {prep['b']['games']} of {b} · from your sidebar filters")
    if odds:
        st.subheader("Odds before the draft")
        m = st.columns(4)
        m[0].metric(f"{a} wins a game", f"{odds['p_a'] * 100:.0f}%", border=True)
        for col, n in zip(m[1:], odds["series"]):
            col.metric(f"{a} wins a BO{n}", f"{odds['series'][n] * 100:.0f}%", border=True)
        st.caption(f"From team strength alone (ratings: {a} {odds['rating_a']:.0f}, {b} {odds['rating_b']:.0f}; 1500 = average), side-neutral. "
                   f"Raw model including the blue-side advantage: {a} {odds['p_a_blue'] * 100:.0f}% on blue, {odds['p_a_red'] * 100:.0f}% on red."
                   + (f" The model puts equal teams at {odds['side_level'] * 100:.0f}% on blue, while blue won {odds['blue_rate'] * 100:.0f}% of all games in its data; "
                      "treat the side split as a rough guide." if abs(odds["p_a_blue"] - odds["p_a_red"]) > .12 and "blue_rate" in odds else "")
                   + (f" {', '.join(odds['unknown'])} is not in the training data and counts as an average team." if odds["unknown"] else ""))
    blocks, cur = [], None
    for item in sections[2:]:  # (the title and the prepared-on line are in the header and the download)
        if item[0] == "h2":
            cur = [item]
            blocks.append(cur)
        elif cur is not None:
            cur.append(item)
    by = {b_[0][1]: b_ for b_ in blocks}
    if "Head-to-head" in by:
        _render_sections(by["Head-to-head"])
    cl, cr = st.columns(2)
    for col, t in zip((cl, cr), (a, b)):
        with col.container(border=True):
            _render_sections(by[t], st)
            if st.button(f"Open the scouting report for {t}", key=f"mp_sc_{t}"):
                _go("scout", sc_team=t, sc_opp=None)
    key = next((k for k in by if k.startswith("Heroes both teams")), None)
    if key:
        _render_sections(by[key])
    if "How to read this" in by:
        with st.expander("How to read this"):
            _render_sections(by["How to read this"][1:])


@st.cache_data(show_spinner="Building the team ratings…", max_entries=2)
def _rating_hist(fp, k, ramp):
    """Every team's rating after each game, from all saved tournaments (cached per data version)."""
    d = core.cached_games("data")
    return dm.rating_history(d.sort_values("date", kind="stable"), k, ramp) if len(d) else pd.DataFrame(columns=["date", "team", "rating", "games"])


def team_page():
    st.title("Team Page")
    teams = sorted(set(df.blue) | set(df.red))
    c1, c2 = st.columns([3, 2])
    team = c1.selectbox("Team", teams, index=None, placeholder="Choose a team", key="tp_team")
    win = c2.segmented_control("Games to use", ["Last 20", "Last 50", "All"], default="All", key="tp_win",
                               help="Newest games of the team within your sidebar filters, for the record, heroes and lineup. The rating chart always uses all saved tournaments.") or "All"
    if not team:
        st.info("Choose a team to see its rating over time, form, blue and red record, results, heroes and lineup.")
        return
    last = None if win == "All" else int(win.split()[1])
    s = core.scout(df, team, last, league=df)
    if s is None:
        st.info("This team has no games in the selected data.")
        return
    try:
        res = _trained()
        k, ramp = res["elo_k"], res["elo_ramp"]
    except Exception:
        k, ramp = dm.ELO_DEFAULT
    fp = hero_sync.data_fingerprint("data")
    rh = _rating_hist(fp, k, ramp) if fp else dm.rating_history(df.sort_values("date", kind="stable"), k, ramp)  # no saved data: the selected games (not cached)
    mine = rh[rh.team == team]
    last_r = rh.groupby("team").agg(r=("rating", "last"), n=("games", "max"))
    rated = last_r[last_r.n >= 10].r.rank(ascending=False)
    m = st.columns(5)
    m[0].metric("Win rate", f"{s['win_rate']:.0f}%", f"{s['wins']}-{s['games'] - s['wins']}", border=True, delta_color="off")
    m[1].metric("As blue", "-" if pd.isna(s["blue_win_rate"]) else f"{s['blue_win_rate']:.0f}%", f"{s['blue_games']} games", border=True, delta_color="off")
    m[2].metric("As red", "-" if pd.isna(s["red_win_rate"]) else f"{s['red_win_rate']:.0f}%", f"{s['red_games']} games", border=True, delta_color="off")
    m[3].metric("Last 10", s["form"].replace("W", "🟩").replace("L", "🟥"), border=True)
    if len(mine):
        m[4].metric("Rating", f"{mine.rating.iloc[-1]:.0f}", f"#{int(rated[team])} of {len(rated)}" if team in rated.index else "fewer than 10 games", border=True, delta_color="off")
    st.caption(f"{s['games']} games ({s['date_min']:%d %b %Y} – {s['date_max']:%d %b %Y}) from your sidebar filters.")
    if len(mine):
        st.markdown("**Rating over time**")
        ch = alt.Chart(mine).mark_line(color="#6C8CFF", interpolate="step-after").encode(
            x=alt.X("date:T", title=None), y=alt.Y("rating:Q", title="Rating", scale=alt.Scale(zero=False)), tooltip=[alt.Tooltip("date:T", format="%d %b %Y"), alt.Tooltip("rating:Q", format=".0f"), "games"])
        rule = alt.Chart(pd.DataFrame({"y": [1500]})).mark_rule(strokeDash=[4, 4], color="#888").encode(y="y:Q")
        st.altair_chart((rule + ch).properties(height=240), width="stretch")
        st.caption(f"Elo-style rating from results (a win against a stronger team moves it more; K={k}, a team counts fully after {ramp} games; dashed line = average team). "
                   "It is the same rating the Drafting Assistant uses, but ratings of teams from different leagues are only comparable where those teams have met.")
    h = core.team_history(df, team)
    if last:
        h = h.tail(last)
    t_res, t_heroes, t_lineup = st.tabs(["Results", "Heroes", "Lineup"])
    with t_res:
        l, r = st.columns([2, 3])
        l.markdown("**By tournament**")
        l.dataframe(core.team_by_tournament(h)[["Tournament", "Games", "Wins", "Win %"]], hide_index=True, width="stretch", column_config={"Win %": pct("Win %")})
        r.markdown("**Latest games**")
        r.dataframe(h.tail(15).iloc[::-1].assign(Date=lambda x: x.Date.dt.strftime("%d %b %Y"))[["Date", "Tournament", "Side", "Opponent", "Result"]], hide_index=True, width="stretch")
    with t_heroes:
        _scout_tables(s, st)
        st.caption("More (bans, what to ban against them, matchups) in the Scouting Report.")
    with t_lineup:
        allg = core.cached_games("data") if hero_sync.data_fingerprint("data") else df
        tl = core.team_lineups(allg, team)
        if tl is None or not tl["listed"]:
            st.info("Liquipedia lists no lineup for this team's games in the saved data. Lineups are often missing; the data never says who played which hero or role.")
        else:
            st.markdown(f"**Latest listed lineup** ({tl['latest_date']:%d %b %Y}): " + ", ".join(tl["latest"]))
            st.caption(f"A lineup is listed for {tl['listed']:,} of {tl['games']:,} games ({tl['coverage']:.0f}%). Names only: roles are not recorded.")
            a1, a2 = st.columns(2)
            a1.markdown("**Players in the recent listed games**")
            a1.dataframe(tl["players"].head(10).assign(**{"Last seen": lambda x: x["Last seen"].dt.strftime("%d %b %Y")}), hide_index=True, width="stretch")
            a2.markdown("**Lineups used**")
            a2.dataframe(tl["lineups"].head(8).assign(From=lambda x: x.From.dt.strftime("%d %b %Y"), To=lambda x: x.To.dt.strftime("%d %b %Y")), hide_index=True, width="stretch")
    st.markdown("**Go to**")
    g = st.columns(4)
    if g[0].button("Scouting report", width="stretch", key="tp_go_sc"):
        _go("scout", sc_team=team, sc_opp=None)
    if g[1].button("Match prep…", width="stretch", key="tp_go_mp", help="Opens Match Prep with this team as Team A; choose the opponent there."):
        _go("prep", mp_a=team, mp_b=None)
    if g[2].button("Replay its games", width="stretch", key="tp_go_rp"):
        _go("replay", rp_team=team)
    if g[3].button("Draft with this team", width="stretch", key="tp_go_dr", help="Opens the Drafting Assistant with this team as blue."):
        _go("draft", blue_team=team)


def patch_page():
    st.title("Patch & Tier List")
    pt = core.patch_table(df)
    if pt.empty:
        st.info("The selected games carry no patch information (uploaded CSV files usually do not).")
        return
    st.caption("A patch is the period between two game updates; heroes get buffed and nerfed, so the meta changes at patch boundaries. "
               "Uses the games selected in the sidebar: set the time range to 'All data' to see whole patches.")
    pts = list(pt.Patch)
    c1, c2, c3 = st.columns(3)
    cur = c1.selectbox("Patch", pts[::-1], key="pt_cur")
    older = pts[:pts.index(cur)][::-1]
    prev = c2.selectbox("Compare with", ["No comparison"] + older, index=1 if older else 0, key="pt_prev")
    prev = None if prev == "No comparison" else prev
    mn = c3.slider("Minimum picks to rate a hero", 1, 30, 8, key="pt_min", help="Heroes picked less often are not given a tier and are left out of the changes: their numbers are mostly noise.")
    st.dataframe(pt, hide_index=True, width="stretch", column_config={
        "From": st.column_config.DateColumn("From", format="DD MMM YYYY"), "To": st.column_config.DateColumn("To", format="DD MMM YYYY"),
        "Blue win %": st.column_config.NumberColumn("Blue win %", format="%.1f%%"), "Avg game (min)": st.column_config.NumberColumn("Avg game (min)", format="%.1f")})
    cmp = core.patch_compare(df, cur, prev, mn)
    live = cmp[~cmp.get("Gone", pd.Series(False, index=cmp.index)).fillna(False).astype(bool)] if "Gone" in cmp else cmp
    st.subheader(f"Tier list · patch {cur}")
    n_games = int(live["Games in patch"].iloc[0]) if len(live) else 0
    st.caption(f"{n_games:,} games. A hero's tier combines how often it is picked or banned (presence) and its win rate (pulled toward 50% for small samples): "
               "top 10% = S, next 20% = A, next 30% = B, next 25% = C, the rest = D, among heroes with enough picks. It summarises these two numbers; it is not a verdict on how strong a hero is.")
    cols = st.columns(5)
    for col, tier in zip(cols, ["S", "A", "B", "C", "D"]):
        x = live[live.Tier == tier].sort_values("Presence %", ascending=False)
        with col.container(border=True):
            st.markdown(f"**{tier}** · {len(x)}")
            st.markdown("  \n".join(f"{r.Hero} · {r['Presence %']:.0f}% · {r['Win %']:.0f}%" for _, r in x.iterrows()) or "-")
    st.caption("Each line: hero · presence · win rate.  Unrated (fewer picks than the minimum): " + (", ".join(live[live.Tier == "-"].sort_values("Picks", ascending=False).Hero.head(25)) or "none") + ".")
    if prev:
        st.subheader(f"What changed from {prev} to {cur}")
        ok = live[(live.Picks >= mn) | (live["Prev picks"].fillna(0) >= mn)]
        cfg = {"Presence %": st.column_config.NumberColumn("Presence %", format="%.0f%%"), "Prev presence %": st.column_config.NumberColumn("Before", format="%.0f%%"),
               "Presence Δ": st.column_config.NumberColumn("Change (pts)", format="%+.0f"), "Win %": pct("Win %"), "Prev win %": st.column_config.NumberColumn("Win before", format="%.0f%%"),
               "Win Δ": st.column_config.NumberColumn("Win change (pts)", format="%+.1f")}
        l, r = st.columns(2)
        l.markdown("**More present**")
        l.dataframe(ok.sort_values("Presence Δ", ascending=False).head(8)[["Hero", "Prev presence %", "Presence %", "Presence Δ", "Tier"]], hide_index=True, width="stretch", column_config=cfg)
        r.markdown("**Less present**")
        r.dataframe(ok.sort_values("Presence Δ").head(8)[["Hero", "Prev presence %", "Presence %", "Presence Δ", "Tier"]], hide_index=True, width="stretch", column_config=cfg)
        wins = live[(live["Clear change?"] == "yes") & (live.Picks >= mn)].assign(_a=lambda x: x["Win Δ"].abs()).sort_values("_a", ascending=False)
        st.markdown("**Win rate changes that look real** (the difference is larger than chance would explain; with few games almost nothing qualifies)")
        if len(wins):
            st.dataframe(wins.head(10)[["Hero", "Prev picks", "Picks", "Prev win %", "Win %", "Win Δ"]], hide_index=True, width="stretch", column_config=cfg)
        else:
            st.caption("No hero has a clearly different win rate between these two patches at this minimum number of picks.")
        n1, n2 = st.columns(2)
        new = live[live.New.fillna(False).astype(bool)].sort_values("Presence %", ascending=False)
        gone = cmp[cmp["Gone"].fillna(False).astype(bool)].sort_values("Presence %", ascending=False) if "Gone" in cmp else cmp.head(0)
        n1.markdown("**New in this patch** (not seen in the other)")
        n1.dataframe(new.head(8)[["Hero", "Picks", "Presence %", "Win %"]], hide_index=True, width="stretch", column_config=cfg)
        n2.markdown("**Gone from this patch** (seen only in the other)")
        n2.dataframe(gone.head(8)[["Hero", "Picks", "Presence %", "Win %"]].rename(columns={"Picks": "Picks before", "Presence %": "Presence before", "Win %": "Win before"}), hide_index=True, width="stretch")
    with st.expander("All heroes"):
        show = live.drop(columns=[c for c in ("Gone", "Games in patch", "Wins") if c in live.columns]).sort_values("Presence %", ascending=False)
        st.dataframe(show, hide_index=True, width="stretch")


P = {"overview": st.Page(overview, title="Overview", icon="📈", default=True),
     "hero": st.Page(hero_table, title="Hero Statistics", icon="📊"),
     "detail": st.Page(hero_detail, title="Hero Detail", icon="🔎"),
     "h2h": st.Page(head_to_head, title="Head-to-Head", icon="⚔️"),
     "synergy": st.Page(synergy, title="Synergy & Counter", icon="🤝"),
     "playoff": st.Page(playoff, title="Playoff Odds", icon="🏆"),
     "draft": st.Page(draft, title="Drafting Assistant", icon="🎯"),
     "replay": st.Page(replay, title="Draft Replay", icon="⏪"),
     "scout": st.Page(scout_page, title="Scouting Report", icon="🕵️"),
     "data": st.Page(data_page, title="Data", icon="🗂️"),
     "team": st.Page(team_page, title="Team Page", icon="🏟️"),
     "prep": st.Page(prep_page, title="Match Prep", icon="📋"),
     "patch": st.Page(patch_page, title="Patch & Tier List", icon="🧬")}
PAGES.update(P)
pg = st.navigation({"Summary": [P["overview"]],
                    "Teams": [P[k] for k in ("team", "prep", "scout", "h2h", "playoff")],
                    "Heroes": [P[k] for k in ("hero", "detail", "synergy", "patch")],
                    "Draft": [P["draft"], P["replay"]],
                    "Settings": [P["data"]]}) if len(df) else st.navigation([P["data"]])
with _data_link:
    st.page_link(P["data"], label="Manage data", icon="🗂️")
if df.empty:
    st.warning("No games match the filters in the sidebar. Change the tournaments, stage or time range there, or load data on the Data page.")
_dq = core.data_quality(df, set(dm.CURATED_PROFILES) or None) if len(df) else {"incomplete": 0, "missing": []}
if _dq["incomplete"] or _dq["missing"]:
    _bits = []
    if _dq["incomplete"]:
        _bits.append(f"{_dq['incomplete']} of {_dq['games']} games ({_dq['pct']:.1f}%) have fewer than 5 picks on a side")
    if _dq["missing"]:
        _bits.append(f"{len(_dq['missing'])} picked heroes have no curated profile in hero_data.py")
    st.warning("⚠️ Incomplete hero data: " + "; ".join(_bits))
    with st.expander("Data quality details"):
        st.markdown("Hero statistics under-count the affected games, and the draft model skips games without 5 picks per side. "
                    "Heroes without a profile get no tags, role limits or composition notes.")
        if _dq["by_tournament"]:
            st.caption("Most affected tournaments: " + ", ".join(f"{k} ({v})" for k, v in _dq["by_tournament"].items()))
        if _dq["missing"]:
            st.caption("Heroes without a profile: " + ", ".join(_dq["missing"]))
pg.run()
st.divider()
if os.path.exists("Liquipedia_logo.png"):
    st.image("Liquipedia_logo.png", width=150)
st.caption("Data from [Liquipedia](https://liquipedia.net/mobilelegends), licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).")
