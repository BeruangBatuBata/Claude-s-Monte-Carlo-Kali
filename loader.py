"""Pengambilan data Liquipedia: pagination, timeout, cache disk untuk turnamen selesai."""
import json, os, requests, pandas as pd, streamlit as st
import core

URL, PAGE, DATA_DIR = "https://api.liquipedia.net/api/v3/match", 500, "data"


def _fetch(path):
    try:
        key = st.secrets["LIQUIPEDIA_API_KEY"]
    except Exception:
        raise RuntimeError("LIQUIPEDIA_API_KEY belum diisi di .streamlit/secrets.toml")
    headers = {"Authorization": f"Apikey {key}", "User-Agent": "HeroStatsCollector/1.0"}
    out, offset = [], 0
    while True:  # limit 500 per request → ambil halaman berikutnya sampai habis
        r = requests.get(URL, headers=headers, timeout=30, params={
            "wiki": "mobilelegends", "limit": PAGE, "offset": offset,
            "conditions": f"[[parent::{path}]]"})
        r.raise_for_status()
        batch = r.json().get("result", [])
        out += batch
        if len(batch) < PAGE:
            return out
        offset += PAGE


@st.cache_data(ttl=3600, show_spinner=False)
def _live(path):  # error tidak ikut di-cache (exception tidak pernah disimpan)
    return _fetch(path)


def clear_live_cache():
    _live.clear()


def load_one(key, info):
    if info.get("live", False):
        return _live(info["path"])
    f = os.path.join(DATA_DIR, f"{key.replace(' ', '_').replace('/', '_')}.json")  # nama sama dengan versi lama
    if os.path.exists(f):
        try:
            with open(f, encoding="utf-8") as fh:
                return json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    data = _fetch(info["path"])
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
    except OSError:
        pass
    return data


def load_many(keys, registry):
    frames, allm = [], []
    for k in keys:
        try:
            ms = load_one(k, registry[k])
            for m in ms:
                m["tournament"] = k
            allm += ms
            frames.append(core.from_liquipedia(ms))
        except Exception as e:
            st.error(f"{k}: {e}")
    st.session_state["matches"] = allm  # data per seri, dipakai simulator playoff
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        raise RuntimeError("Tidak ada game selesai yang berhasil dimuat.")
    return core.prepare(df)


def _add(names):
    st.session_state["picked"] = sorted(set(st.session_state.get("picked", [])) | set(names))


def _clear():
    st.session_state["picked"] = []


def tournament_picker(registry):
    """Pengganti 3 tab × checkbox (banyak widget + sinkronisasi manual): 3 filter + 1 daftar pilihan."""
    g = lambda v, k: v.get(k) or "Uncategorized"
    regions = sorted({g(v, "region") for v in registry.values()}, key=lambda r: (r != "International", r))
    splits = sorted({g(v, "split") for v in registry.values()}, reverse=True)
    leagues = sorted({g(v, "league") for v in registry.values()})
    with st.expander("Filter turnamen", expanded=True):
        reg = st.multiselect("Region", regions)
        spl = st.multiselect("Split", splits)
        lg = st.multiselect("League", leagues)
    names = [n for n, v in registry.items()
             if (not reg or g(v, "region") in reg) and (not spl or g(v, "split") in spl)
             and (not lg or g(v, "league") in lg)]
    c1, c2 = st.columns(2)
    c1.button(f"＋ Tambah {len(names)} hasil", on_click=_add, args=(names,), disabled=not names, width="stretch")
    c2.button("Kosongkan", on_click=_clear, width="stretch")
    return st.multiselect("Turnamen dipilih", list(registry), key="picked",
                          format_func=lambda n: n + (" 🔴 live" if registry[n].get("live") else ""))
