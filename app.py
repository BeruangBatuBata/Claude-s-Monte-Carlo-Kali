import json, os
import altair as alt, pandas as pd, streamlit as st
import core, loader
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
    st.error("File loader.py di repositori masih versi lama dan tidak cocok dengan app.py. Ganti dengan loader.py dari "
             "paket terbaru (barubaru-v2.zip), lalu Reboot app.")
    st.stop()
if os.path.exists("beruangbatubata.png"):
    st.logo("beruangbatubata.png")
st.markdown("<style>.block-container{padding-top:2rem;max-width:1300px}"
            "footer{visibility:hidden}</style>", unsafe_allow_html=True)


@st.cache_data
def _demo():
    return core.prepare(core.demo_data())


def pct(label):
    return st.column_config.NumberColumn(label, format="%.1f%%")


def team_pick(key, where=st):
    t = where.selectbox("Tim", ["Semua tim"] + sorted(set(df.blue) | set(df.red)), key=key)
    return None if t == "Semua tim" else t


def bars(df, x, y, color="#6C8CFF", horizontal=True, h=320):
    enc = dict(y=alt.Y(f"{x}:N", sort="-x", title=None), x=alt.X(f"{y}:Q", title=None)) if horizontal \
        else dict(x=alt.X(f"{x}:N", sort="-y", title=None), y=alt.Y(f"{y}:Q", title=None))
    return alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=4).encode(**enc, tooltip=[x, y]).properties(height=h)


# ---------- Sidebar: sumber data + filter global ----------
with st.sidebar:
    st.title("🎮 MLBB Analytics")
    try:
        has_key = "LIQUIPEDIA_API_KEY" in st.secrets
    except Exception:
        has_key = False
    modes = (["Liquipedia"] if (ALL_TOURNAMENTS or has_key) else []) + ["Upload file", "Data demo"]
    src = st.segmented_control("Sumber data", modes, default=modes[0]) or modes[0]
    raw = _demo()
    try:
        if src == "Liquipedia":
            with st.expander("Daftar turnamen"):
                since = st.number_input("Sejak tahun", 2018, 2035, 2024, key="since")
                tier = st.slider("Tier maksimum", 1, 5, 3, key="tier")
                b1, b2 = st.columns(2)
                if b1.button("Perbarui daftar", width="stretch"):
                    loader.clear_registry_cache()
                diag = b2.button("Tes API", width="stretch", help="Tampilkan contoh respons endpoint turnamen")
                mpath = st.text_input("Path untuk tes match", value="MSC/2026", help="Contoh pertandingan satu halaman")
                mdiag = st.button("Tes API (match)", width="stretch")
                bdiag = st.button("Tes API (bulk)", width="stretch", help="Uji pengambilan banyak turnamen sekaligus (3 permintaan)")
            REG, reg_err = loader.get_registry(ALL_TOURNAMENTS, int(since), int(tier))
            if reg_err:
                st.warning(f"Daftar otomatis gagal, memakai daftar manual saja: {reg_err}")
            if diag:
                st.json(loader.diagnose(int(since), int(tier)))
            if mdiag:
                st.json(loader.diagnose_matches(mpath))
            if bdiag:
                st.json(loader.diagnose_bulk(int(since), int(tier)))
            with st.expander("Path terdeteksi"):
                st.caption("Alamat halaman Liquipedia tiap event dan halaman babaknya. Salin path untuk Tes API (match).")
                st.dataframe(pd.DataFrame([{"Event": k, "Liga": v.get("league"), "Path": v["path"],
                                            "Halaman lain": ", ".join((v.get("paths") or [])[1:]),
                                            "Live": bool(v.get("live"))} for k, v in REG.items()]),
                             hide_index=True, width="stretch")
            if "init" not in st.session_state:  # pulihkan pilihan dari URL (?t=Nama&t=Nama2) dan muat otomatis
                st.session_state["init"] = True
                qs = [k for k in st.query_params.get_all("t") if k in REG]
                if qs:
                    st.session_state["picked"] = qs
                    st.session_state["auto_load"] = True
            keys = loader.tournament_picker(REG)
            go = st.button("Muat / segarkan data", type="primary", disabled=not keys)
            if go or st.session_state.pop("auto_load", False):
                if go:  # pembaruan cepat: pertandingan terbaru semua turnamen dalam 1-2 permintaan
                    try:
                        loader.refresh_recent(REG, int(since), int(tier))
                    except Exception as e:
                        st.warning(f"Pembaruan cepat gagal, memakai snapshot yang ada: {e}")
                bar = st.progress(0.0, text="Memulai…")
                st.session_state["raw"] = loader.load_many(
                    keys, REG, lambda i, n, name: bar.progress(i / n, text=f"{name} ({i + 1}/{n})" if name else "Selesai"),
                    force=False)
                bar.empty()
                st.query_params["t"] = keys
            if "raw" in st.session_state:
                raw = st.session_state["raw"]
                ts, last = st.session_state.get("loaded_at"), raw.date.max()
                if ts is not None:
                    mins = int((pd.Timestamp.now("UTC") - ts).total_seconds() // 60)
                    st.caption(f"Data diambil {mins} menit lalu"
                               + ("" if pd.isna(last) else f" · match terakhir {last:%d %b %Y}"))
                    if mins > 60 and any(REG.get(k, {}).get("live") for k in st.session_state.get("picked", [])):
                        st.caption("⚠️ Ada turnamen live; klik Muat untuk memperbarui.")
                with st.expander("Rincian data"):
                    st.dataframe(st.session_state.get("load_info"), hide_index=True, width="stretch")
            else:
                st.caption("Pilih turnamen lalu klik Muat. Sementara memakai data demo.")
        elif src == "Upload file":
            up = st.file_uploader("CSV atau JSON Liquipedia", type=["csv", "json"],
                                  help="CSV: kolom " + ", ".join(core.COLS) + ", hero dipisah '|'.")
            if up:
                if up.name.endswith(".json"):
                    data = json.load(up)
                    st.session_state["matches"] = data
                    raw = core.prepare(core.from_liquipedia(data))
                else:
                    raw = core.prepare(pd.read_csv(up))
        else:
            st.caption("Memakai data demo.")
    except Exception as e:
        st.error(f"Gagal memuat data: {e}")
    tours = sorted(raw.tournament.unique())
    stages = (list(raw.groupby("stage").stage_priority.min().sort_values().index)
              if "stage_priority" in raw else sorted(raw.stage.unique()))
    sel_t = st.multiselect("Turnamen", tours, default=tours)
    sel_s = st.pills("Stage", stages, selection_mode="multi", default=stages)
    df = raw[raw.tournament.isin(sel_t) & raw.stage.isin(sel_s or [])].reset_index(drop=True)
    st.metric("Pertandingan terpilih", f"{len(df):,}")
if df.empty:
    st.warning("Tidak ada data untuk filter ini. Ubah turnamen/stage di sidebar.")
    st.stop()


# ---------- Halaman ----------
GUIDE = """
**1. Muat data.** Di sidebar pilih sumber *Liquipedia*, tentukan turnamen lewat filter Region/Split/League, lalu klik *Muat / segarkan data*. Atau unggah file JSON/CSV. Filter turnamen dan stage berlaku di semua halaman.

**2. Halaman analisis.** *Statistik Hero* (pick, ban, presence, win rate, filter tim, unduh CSV) · *Detail Hero* (per tim dan vs hero lawan) · *Head-to-Head* (tim vs tim dan hero vs hero) · *Synergy & Counter* (duo terbaik/terburuk, counter, tren naik/turun).

**3. Peluang Playoff.** Pilih turnamen dan stage, atur format (satu tabel/grup) dan bracket, lalu jalankan simulasi. Geser *Titik waktu simulasi* ke belakang untuk melihat peluang di tengah musim, dan ubah hasil seri lewat *Atur skenario* untuk menguji skenario berbeda.

**4. Drafting Assistant.** Isi pick per peran dan ban kedua sisi. Dua peluang menang ditampilkan (dengan dan tanpa riwayat tim), plus peluang skor seri dan saran pick/ban. Model dilatih otomatis dari data yang sedang dipilih, jadi Panel Admin tidak diperlukan lagi.
"""


def overview():
    c1, c2 = st.columns([1, 5], vertical_alignment="center")
    if os.path.exists("beruangbatubata.png"):
        c1.image("beruangbatubata.png", width=100)
    c2.title("MLBB Pro-Scene Analytics Dashboard")
    c2.markdown("> *Every draft holds a lesson, and every stat is a piece of a puzzle.*")
    with st.expander("ℹ️ Panduan singkat dan tentang dashboard ini"):
        st.markdown(GUIDE)
        st.markdown("My name is **Beruang Batu Bata**, and as a passionate fan, I've always believed there's a deeper story "
                    "hidden within the numbers of every pro match. I created this platform to be a place where we could all "
                    "become data storytellers. Let's explore the real meta together.")
    st.subheader("Meta Snapshot")
    st.caption(f"{len(df):,} pertandingan · {df.date.min():%d %b %Y} – {df.date.max():%d %b %Y}")
    s = core.hero_stats(df)
    ok = s[s.Picks >= 10]
    a, b, c, d = st.columns(4)
    a.metric("Pertandingan", f"{len(df):,}", border=True)
    t = s.loc[s.Picks.idxmax()]
    b.metric("Paling sering dipick", t.Hero, f"{t.Picks} game", border=True)
    t = s.loc[s.Bans.idxmax()]
    c.metric("Paling sering diban", t.Hero, f"{t.Bans}×", border=True)
    if not ok.empty:
        t = ok.loc[ok["Win %"].idxmax()]
        d.metric("Win rate tertinggi (≥10 game)", t.Hero, f"{t['Win %']:.1f}%", border=True)
    l, r = st.columns(2)
    with l.container(border=True):
        st.subheader("Top 10 presence")
        top = s.head(10).melt("Hero", ["Pick %", "Ban %"], "Jenis", "Persen")
        st.altair_chart(alt.Chart(top).mark_bar(cornerRadiusEnd=3).encode(
            y=alt.Y("Hero:N", sort=list(s.head(10).Hero), title=None), x=alt.X("Persen:Q", title=None),
            color=alt.Color("Jenis:N", scale=alt.Scale(range=["#6C8CFF", "#FF6B7A"]), legend=alt.Legend(orient="bottom")),
            tooltip=["Hero", "Jenis", alt.Tooltip("Persen:Q", format=".1f")]).properties(height=330), width="stretch")
    with r.container(border=True):
        st.subheader("Tren pick mingguan (top 5)")
        L = core.picks_long(df)
        w = L[L.hero.isin(s.head(5).Hero)].assign(Minggu=lambda x: x.date.dt.to_period("W").dt.start_time) \
            .groupby(["Minggu", "hero"]).size().reset_index(name="Pick")
        st.altair_chart(alt.Chart(w).mark_line(point=True).encode(
            x=alt.X("Minggu:T", title=None), y=alt.Y("Pick:Q", title=None),
            color=alt.Color("hero:N", legend=alt.Legend(orient="bottom", title=None))).properties(height=330), width="stretch")


def hero_table():
    st.title("Statistik Hero")
    team = team_pick("hs_team")
    if team:
        st.caption("Pick dan ban milik tim ini; persentase dihitung dari game yang dimainkan tim ini.")
    s = core.hero_stats(df, team)
    c1, c2 = st.columns([2, 1])
    q = c1.text_input("Cari", placeholder="Cari hero…", label_visibility="collapsed")
    mn = c2.slider("Minimal pick", 0, 50, 5)
    t = s[(s.Picks >= mn) & s.Hero.str.contains(q, case=False, regex=False)].drop(columns="Wins")
    st.dataframe(t, hide_index=True, width="stretch", height=560, column_config={
        "Pick %": st.column_config.ProgressColumn("Pick %", format="%.1f%%", min_value=0, max_value=float(max(t["Pick %"].max(), 1))),
        "Ban %": st.column_config.ProgressColumn("Ban %", format="%.1f%%", min_value=0, max_value=float(max(t["Ban %"].max(), 1))),
        "Presence %": pct("Presence %"),
        "Blue Win %": pct("Blue Win %"), "Red Win %": pct("Red Win %"),
        "Win %": st.column_config.ProgressColumn("Win %", format="%.1f%%", min_value=0, max_value=100)})
    st.download_button("⬇️ Unduh CSV", t.to_csv(index=False), "hero_stats.csv", "text/csv")


def hero_detail():
    st.title("Detail Hero")
    s = core.hero_stats(df)
    h = st.selectbox("Hero", s.Hero)
    r = s.set_index("Hero").loc[h]
    cols = st.columns(4)
    for c, (k, v) in zip(cols, [("Pick", f"{r.Picks}"), ("Ban", f"{r.Bans}"),
                                ("Presence", f"{r['Presence %']:.1f}%"),
                                ("Win rate", "-" if pd.isna(r["Win %"]) else f"{r['Win %']:.1f}%")]):
        c.metric(k, v, border=True)
    L = core.picks_long(df)
    t1, t2 = st.tabs(["Per tim", "Vs hero lawan"])
    with t1:
        by = core.agg(L[L.hero == h], "team").sort_values("Games", ascending=False)
        st.dataframe(by, hide_index=True, width="stretch", column_config={"Win %": pct("Win %")})
    with t2:
        mg = st.slider("Minimal game", 1, 30, 3)
        m = core.matchups(df, h)
        m = m[m.Games >= mg].sort_values("Win %", ascending=False)
        st.altair_chart(bars(m.head(15), "Lawan", "Win %", h=380), width="stretch")
        st.dataframe(m, hide_index=True, width="stretch", column_config={"Win %": pct("Win %")})


def head_to_head():
    st.title("Head-to-Head")
    tt, th = st.tabs(["Tim vs Tim", "Hero vs Hero"])
    with tt:
        teams = sorted(set(df.blue) | set(df.red))
        a, b = st.columns(2)
        A, B = a.selectbox("Tim A", teams), b.selectbox("Tim B", teams, index=min(1, len(teams) - 1))
        if A == B:
            st.info("Pilih dua tim berbeda.")
        else:
            m = df[((df.blue == A) & (df.red == B)) | ((df.blue == B) & (df.red == A))]
            wa = int((((m.blue == A) & (m.winner == "blue")) | ((m.red == A) & (m.winner == "red"))).sum())
            x, y, z = st.columns(3)
            x.metric(A, wa, border=True); y.metric("Pertandingan", len(m), border=True); z.metric(B, len(m) - wa, border=True)
            L, Bn = core.picks_long(df), core.bans_long(df)
            Lm, Bm = L[L.match_id.isin(m.match_id)], Bn[Bn.match_id.isin(m.match_id)]
            for tab, (Lx, Bx) in zip(st.tabs(["Dalam pertemuan", "Keseluruhan"]), ((Lm, Bm), (L, Bn))):
                with tab:
                    for col, T in zip(st.columns(2), (A, B)):
                        col.subheader(T)
                        col.caption("Hero paling sering dipick")
                        col.dataframe(Lx[Lx.team == T].hero.value_counts().head(8).rename("Pick"), width="stretch")
                        col.caption("Hero paling sering diban")
                        col.dataframe(Bx[Bx.team == T].hero.value_counts().head(8).rename("Ban"), width="stretch")
    with th:
        heroes = list(core.hero_stats(df).Hero)
        a, b = st.columns(2)
        A, B = a.selectbox("Hero A", heroes, key="ha"), b.selectbox("Hero B", heroes, index=min(1, len(heroes) - 1), key="hb")
        row = core.matchups(df, A).query("Lawan == @B")
        if A == B or row.empty:
            st.info("Belum ada pertandingan di mana kedua hero ini berhadapan.")
        else:
            r = row.iloc[0]
            x, y, z = st.columns(3)
            x.metric(f"{A} menang", int(r.Wins), border=True)
            y.metric("Game saling berhadapan", int(r.Games), border=True)
            z.metric(f"{B} menang", int(r.Games - r.Wins), border=True)


def synergy():
    st.title("Synergy & Counter")
    modes = ["Synergy", "Anti-synergy", "Counter hero", "Counter semua", "Trending ↑", "Trending ↓"]
    mode = st.segmented_control("Mode", modes, default="Synergy") or "Synergy"
    c1, c2 = st.columns(2)
    team = team_pick("syn_team", c1)
    mg = c2.slider("Minimal game", 1, 50, 3)
    heroes = list(core.hero_stats(df).Hero)
    cfg = {"Win %": pct("Win %")}
    if mode in ("Counter hero", "Counter semua"):
        opp = st.toggle("Pakai pick LAWAN tim ini (bukan pick tim ini)", disabled=not team) and bool(team)
        if mode == "Counter hero":
            h = st.selectbox("Hero", heroes)
            m = core.matchups(df, h, team, opp)
            m = m[m.Games >= mg]
            l, r = st.columns(2)
            l.subheader("Kuat melawan")
            l.dataframe(m.nlargest(10, "Win %"), hide_index=True, width="stretch", column_config=cfg)
            r.subheader("Lemah melawan")
            r.dataframe(m.nsmallest(10, "Win %"), hide_index=True, width="stretch", column_config=cfg)
        else:
            m = core.counter_pairs(df, mg, team, opp).nlargest(25, "Win %")
            st.dataframe(m, hide_index=True, width="stretch", column_config=cfg)
    elif mode.startswith("Trending"):
        t1, t2 = st.columns(2)
        level = t1.segmented_control("Tingkat", ["Duo hero", "Hero tunggal"], default="Duo hero") or "Duo hero"
        nd = t2.slider("Jendela (hari bermain)", 2, 14, 7)
        tab, info = core.trending(df, mg, mode.endswith("↑"), team, nd, level == "Hero tunggal")
        st.caption(info)
        st.dataframe(tab.head(25), hide_index=True, width="stretch")
    else:
        f1, f2 = st.columns(2)
        a1 = f1.selectbox("Hero fokus", heroes, index=None, placeholder="Opsional")
        a2 = f2.selectbox("Hero kedua (khusus duo)", heroes, index=None, placeholder="Opsional")
        p = core.pair_stats(df, mg, team, tuple(x for x in (a1, a2) if x))
        p = p.nlargest(25, "Win %") if mode == "Synergy" else p.nsmallest(25, "Win %")
        st.dataframe(p, hide_index=True, width="stretch", column_config=cfg)


@st.cache_resource(show_spinner="Melatih model draft…")
def _train(d):
    return dm.train(d)


def draft():
    st.title("Drafting Assistant")
    try:
        f, model, acc, best = _train(df)
    except ValueError as e:
        st.warning(str(e))
        return
    st.caption(" · ".join(f"{k}: {v:.1%}" for k, v in acc.items()) +
               f" (validasi silang; dipakai **{best}**; 50% = tebakan acak)")
    miss = [h for h in f.heroes if h not in dm.HERO_PROFILES]
    if not dm.HERO_PROFILES:
        st.warning("hero_data.py tidak ditemukan: fitur tag, catatan komposisi, dan batas peran nonaktif.")
    elif miss:
        st.caption(f"⚠️ {len(miss)} hero belum punya profil di hero_data.py: {', '.join(miss[:10])}{'…' if len(miss) > 10 else ''}")
    keys = [f"{s}_{r}" for s in ("blue", "red") for r in dm.ROLES] + ["blue_bans", "red_bans"]
    flat = lambda v: v if isinstance(v, list) else ([v] if v else [])
    used = {h for k in keys for h in flat(st.session_state.get(k))}
    opts = lambda k: [h for h in f.heroes if h not in used or h in flat(st.session_state.get(k))]
    state = {}
    for col, s, icon in zip(st.columns(2), ("blue", "red"), ("🔵", "🔴")):
        with col.container(border=True):
            st.subheader(f"{icon} {s.title()}")
            team = st.selectbox("Tim", f.teams, index=None, placeholder="Opsional", key=f"{s}_team")
            pk = {r: st.selectbox(r, opts(f"{s}_{r}"), index=None, placeholder="Pilih hero", key=f"{s}_{r}")
                  for r in dm.ROLES}
            bans = st.multiselect("Ban", opts(f"{s}_bans"), max_selections=5, key=f"{s}_bans")
            state[s] = {"picks": {r: h for r, h in pk.items() if h}, "bans": bans, "team": team or ""}
    p, q = dm.p_blue(f, model, state), dm.p_blue(f, model, state, use_team=False)
    for col, (lab, v) in zip(st.columns(2), [("Draft + riwayat tim", p), ("Draft saja (tim dikosongkan)", q)]):
        with col.container(border=True):
            st.caption(lab)
            st.progress(v, text=f"🔵 {v:.0%}  ·  🔴 {1 - v:.0%}")
    n = st.segmented_control("Format seri", [1, 3, 5, 7], default=3, format_func=lambda x: f"BO{x}") or 3
    sp = dm.series_probs(p, n)
    st.altair_chart(bars(pd.DataFrame({"Skor (Blue-Red)": list(sp), "Peluang %": [v * 100 for v in sp.values()]}),
                         "Skor (Blue-Red)", "Peluang %", horizontal=False, h=220), width="stretch")
    with st.expander("Catatan komposisi"):
        for col, s in zip(st.columns(2), ("blue", "red")):
            col.markdown(f"**{s.title()}**\n\n" + "\n\n".join(dm.explain(state[s]["picks"])))
    c1, c2, c3 = st.columns(3)
    strict = c3.toggle("Batasi ke peran umum hero", value=True)
    phase = c1.segmented_control("Fase", ["PICK", "BAN"], default="PICK") or "PICK"
    side = c2.segmented_control("Saran untuk sisi", ["blue", "red"], default="blue") or "blue"
    sg = dm.suggest(f, model, state, side, phase, [h for h in f.heroes if h not in used], strict_roles=strict)
    if not sg.empty:
        st.dataframe(sg, hide_index=True, width="stretch", column_config={sg.columns[-1]: pct(sg.columns[-1])})


@st.cache_data(show_spinner="Menjalankan simulasi…")
def _simulate(played, unplayed, full, forced, brackets, groups, n_sim, mode, show_final):
    cur_all, res_all, heat = [], [], []
    for g, ts in groups.items():
        T = sorted(ts)
        if len(T) < 2:
            continue
        inside = lambda m: m[0] in ts and m[1] in ts
        P, U = [m for m in played if inside(m)], [m for m in unplayed if inside(m)]
        cur = pm.standings(T, P)
        ranks = pm.simulate(T, P, U, forced, n_sim, mode)
        fin = None
        if show_final:
            f = pm.standings(T, [m for m in full if inside(m)])
            fin = dict(zip(f.Team, f.Rank))
        res = pm.result_table(T, ranks, n_sim, brackets, dict(zip(cur.Team, cur.Rank)), fin)
        h = pd.DataFrame(ranks / n_sim * 100, index=T, columns=range(1, len(T) + 1))
        heat.append(h.rename_axis(index="Team", columns="Rank").stack().rename("Peluang %").reset_index().assign(Grup=g))
        cur.insert(0, "Grup", g); res.insert(0, "Grup", g)
        cur_all.append(cur); res_all.append(res)
    return pd.concat(cur_all), pd.concat(res_all), pd.concat(heat)


def playoff():
    st.title("Peluang Playoff")
    matches = st.session_state.get("matches")
    if not matches:
        st.info("Halaman ini butuh data per seri. Pilih sumber **Liquipedia** atau unggah **JSON Liquipedia** di sidebar.")
        return
    c1, c2 = st.columns(2)
    tour = c1.selectbox("Turnamen", sorted({m.get("tournament", "Unknown") for m in matches}))
    ms = [m for m in matches if m.get("tournament", "Unknown") == tour]
    info = {}
    for m in ms:
        s, p = parsing.get_stage_info(m.get("pagename"), m.get("section"))
        info[s] = p
    sel = c2.multiselect("Stage", sorted(info), default=[s for s, p in info.items() if p < 40] or list(info))
    ms = [m for m in ms if parsing.get_stage_info(m.get("pagename"), m.get("section"))[0] in sel]
    MON = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    dfmt = lambda d: f"{d.day} {MON[d.month - 1]}"

    def wstart(s):  # Senin pada minggu tanggal tsb (tanggal dari Liquipedia, UTC)
        d = pd.to_datetime(str(s or "")[:10], errors="coerce")
        return None if pd.isna(d) else d - pd.Timedelta(days=d.weekday())
    weeks = sorted({w for w in (wstart(m.get("date")) for m in ms) if w is not None})
    wnum = {w: i + 1 for i, w in enumerate(weeks)}
    wlabel = lambda w: f"Minggu {wnum[w]} ({dfmt(w)} – {dfmt(w + pd.Timedelta(days=6))})"
    cut, pick = None, None
    if len(weeks) > 1:
        opts = ["Awal musim"] + [f"Akhir {wlabel(w)}" for w in weeks]
        pick = st.select_slider("Titik waktu simulasi", opts, value=opts[-1],
                                help="Kondisi liga pada akhir minggu terpilih. Seri setelah titik ini dianggap belum "
                                     "dimainkan, sehingga hasilnya bisa Anda ubah di bagian skenario.")
        if pick != opts[-1]:
            cut = (pd.Timestamp("1970-01-01") if pick == "Awal musim"
                   else weeks[opts.index(pick) - 1] + pd.Timedelta(days=6, hours=23, minutes=59))
    teams, played, unplayed, actual, full = pm.split_matches(ms, cut)
    if len(teams) < 2:
        st.warning("Tidak ada pertandingan untuk pilihan ini.")
        return
    if actual:
        st.caption(f"Titik waktu: {pick}. {len(actual)} seri yang sebenarnya sudah dimainkan setelahnya diperlakukan belum dimainkan.")
    elif not unplayed:
        st.info("Semua seri pada pilihan ini sudah selesai, jadi hasilnya pasti. Geser **Titik waktu simulasi** ke belakang "
                "untuk melihat peluang di tengah musim atau mengubah hasil sebuah seri.")
    cfg = pm.load_config(tour)
    fmts = {"single_table": "Satu tabel", "groups": "Grup"}
    fmt = st.segmented_control("Format", list(fmts), format_func=fmts.get,
                               default=cfg["format"] if cfg["format"] in fmts else "single_table") or "single_table"
    groups = {"Semua": teams}
    if fmt == "groups":
        g0 = {t: g for g, ts in cfg["groups"].items() for t in ts}
        ge = st.data_editor(pd.DataFrame({"Team": teams, "Grup": [g0.get(t, "A") for t in teams]}), hide_index=True,
                            disabled=["Team"], key=f"grp_{tour}", width="stretch")
        groups = {}
        for t, g in zip(ge.Team, ge.Grup):
            groups.setdefault(str(g), []).append(t)
    st.caption("Bracket: peringkat (dalam grup bila format Grup) menentukan nasib tim. Kosongkan 'end' untuk sampai peringkat terakhir.")
    be = st.data_editor(pd.DataFrame(cfg["brackets"]), num_rows="dynamic", key=f"br_{tour}", width="stretch",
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
    byweek = {}
    for u in unplayed:
        byweek.setdefault(wstart(u[2]), []).append(u)
    st.subheader(f"Atur skenario ({len(unplayed)} seri belum dimainkan)")
    if actual:
        st.button("Pakai hasil nyata untuk semua seri ini", on_click=_use_actual, args=(unplayed,),
                  help="Lalu ubah hanya seri yang ingin Anda uji hasil berbeda.")
    for w in sorted(byweek, key=lambda x: (x is None, x)):
        rows = byweek[w]
        name = wlabel(w) if w in wnum else "Tanpa tanggal"
        vals = [st.session_state.get(fkey(a, b, dt), "Acak") for a, b, dt, bo in rows]
        chg = sum(not (v == "Acak" or v.startswith("Sesuai hasil nyata")) for v in vals)
        with st.expander(f"{name} · {len(rows)} seri" + (f" · ✏️ {chg} diatur" if chg else "")):
            if any((a, b, dt) in actual for a, b, dt, bo in rows):
                st.button("Pakai hasil nyata minggu ini", key=f"ua_{tour}_{name}", on_click=_use_actual, args=(rows,))
            cols = st.columns(3)  # kartu seri disusun 3 kolom agar tidak memanjang ke bawah
            for i, (a, b, dt, bo) in enumerate(rows):
                lab = pm.outcome_labels(a, b, bo, actual.get((a, b, dt)))
                d = pd.to_datetime(dt[:10], errors="coerce")
                with cols[i % 3]:
                    st.markdown(f"**{a}** vs **{b}**  \n:gray[{'' if pd.isna(d) else dfmt(d)} · BO{bo}]")
                    pk = st.selectbox("Hasil", [x for x, _ in lab], key=fkey(a, b, dt), label_visibility="collapsed")
                if dict(lab)[pk] != "random":
                    forced[(a, b, dt)] = dict(lab)[pk]
    c1, c2 = st.columns([2, 1])
    mode = {"Berdasarkan kekuatan tim": "strength", "Peluang game 50/50": "even"}[
        c1.segmented_control("Model peluang", ["Berdasarkan kekuatan tim", "Peluang game 50/50"],
                             default="Berdasarkan kekuatan tim") or "Berdasarkan kekuatan tim"]
    n_sim = c2.select_slider("Jumlah simulasi", [1000, 2000, 5000, 10000, 20000], value=5000)
    if st.button("Jalankan simulasi", type="primary"):
        st.session_state["po_ran"] = True
    if not st.session_state.get("po_ran"):
        return
    cur, res, heat = _simulate(tuple(played), tuple(unplayed), tuple(full), forced, brackets, groups, n_sim, mode, bool(actual))
    multi = len(groups) > 1
    st.subheader("Klasemen pada titik waktu ini")
    st.dataframe(cur if multi else cur.drop(columns="Grup"), hide_index=True, width="stretch")
    st.subheader("Peluang akhir")
    cfgc = {c: st.column_config.ProgressColumn(c, format="%.1f%%", min_value=0, max_value=100) for c in res if c.endswith("(%)")}
    cfgc["Rata-rata rank"] = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(res if multi else res.drop(columns="Grup"), hide_index=True, width="stretch", column_config=cfgc)
    t1, t2 = st.tabs(["Peluang per bracket", "Sebaran peringkat"])
    order = list(res.Team)
    with t1:
        bc = [c for c in res if c.endswith("(%)")]
        long = res.melt(id_vars=["Team"], value_vars=bc, var_name="Bracket", value_name="Peluang %")
        long["Bracket"] = long.Bracket.str.replace(" (%)", "", regex=False)
        names = [b["name"] for b in brackets]
        base_pal = ["#4ADE80", "#6C8CFF", "#FBBF24", "#A78BFA", "#38BDF8"]
        pal = base_pal[:len(names)] if len(names) < 2 else base_pal[:len(names) - 1] + ["#F87171"]
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            y=alt.Y("Team:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)), x=alt.X("Peluang %:Q", title=None, scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Bracket:N", sort=names, scale=alt.Scale(domain=names, range=pal),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Team", "Bracket", alt.Tooltip("Peluang %:Q", format=".1f")]).properties(height=max(240, 34 * len(order))),
            width="stretch")
    with t2:
        base = alt.Chart(heat).encode(x=alt.X("Rank:O", title="Peringkat", axis=alt.Axis(labelAngle=0)),
                                      y=alt.Y("Team:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=260)))
        rect = base.mark_rect(cornerRadius=3, stroke="#0E1117", strokeWidth=2).encode(
            color=alt.Color("Peluang %:Q", scale=alt.Scale(type="sqrt", domain=[0, 100], range=["#1E2638", "#6C8CFF"]), legend=None),
            tooltip=["Team", "Rank", alt.Tooltip("Peluang %:Q", format=".1f")])
        text = base.mark_text(fontSize=12).encode(
            text=alt.condition(alt.datum["Peluang %"] >= 1, alt.Text("Peluang %:Q", format=".0f"), alt.value("")),
            color=alt.condition(alt.datum["Peluang %"] > 55, alt.value("#0E1117"), alt.value("#E6E9F0")))
        st.altair_chart((rect + text).properties(height=max(200, 32 * len(order))), width="stretch")
        st.caption("Angka = peluang (%) tim itu finis di peringkat tersebut. Kosong = di bawah 1%.")
    cfg_json = json.dumps({"format": fmt, "groups": {g: ts for g, ts in groups.items()} if fmt == "groups" else {},
                           "brackets": brackets}, indent=2, ensure_ascii=False)
    fname = f"{tour.replace(' ', '_')}.json"
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Unduh config", cfg_json, fname, "application/json", width="stretch")
    if d2.button("💾 Simpan ke configs/ di server", width="stretch"):
        try:
            os.makedirs("configs", exist_ok=True)
            with open(os.path.join("configs", fname), "w", encoding="utf-8") as f:
                f.write(cfg_json)
            st.success("Tersimpan. Di Streamlit Cloud file ini hilang saat aplikasi restart; unduh lalu commit ke "
                       "repositori (folder configs/) agar permanen.")
        except OSError as e:
            st.warning(f"Gagal menyimpan: {e}")


pg = st.navigation({
    "Ringkasan": [st.Page(overview, title="Overview", icon="📈", default=True)],
    "Analisis": [st.Page(hero_table, title="Statistik Hero", icon="📊"),
                 st.Page(hero_detail, title="Detail Hero", icon="🔎"),
                 st.Page(head_to_head, title="Head-to-Head", icon="⚔️"),
                 st.Page(synergy, title="Synergy & Counter", icon="🤝"),
                 st.Page(playoff, title="Peluang Playoff", icon="🏆")],
    "AI": [st.Page(draft, title="Drafting Assistant", icon="🎯")],
})
pg.run()
st.divider()
if os.path.exists("Liquipedia_logo.png"):
    st.image("Liquipedia_logo.png", width=150)
st.caption("Data dari [Liquipedia](https://liquipedia.net/mobilelegends), berlisensi "
           "[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).")
