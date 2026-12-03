"""Pengambilan data Liquipedia: penemuan turnamen otomatis, pagination, cache, progres."""
import json, os, re, time, requests, pandas as pd, streamlit as st
import core

BASE, PAGE, DATA_DIR, WIKI = "https://api.liquipedia.net/api/v3", 500, "data", "mobilelegends"


def _headers():
    key = os.environ.get("LIQUIPEDIA_API_KEY")  # dipakai oleh sync.py di GitHub Actions
    if not key:
        try:
            key = st.secrets["LIQUIPEDIA_API_KEY"]
        except Exception:
            raise RuntimeError("LIQUIPEDIA_API_KEY belum diisi (Secrets Streamlit atau variabel lingkungan)")
    return {"Authorization": f"Apikey {key}", "User-Agent": "HeroStatsCollector/1.0"}

def _get(endpoint, params):
    out, offset = [], 0
    while True:  # limit 500 per request → ambil halaman berikutnya sampai habis
        r = requests.get(f"{BASE}/{endpoint}", headers=_headers(), timeout=30,
                         params={"wiki": WIKI, "limit": PAGE, "offset": offset, **params})
        r.raise_for_status()
        batch = r.json().get("result", [])
        out += batch
        if len(batch) < PAGE:
            return out
        offset += PAGE


def _fetch(path):
    return _get("match", {"conditions": f"[[parent::{path}]]"})


# ---------- penemuan turnamen otomatis ----------
def _cond(since_year, max_tier):
    return f"[[startdate::>{since_year}-01-01]] AND [[liquipediatier::<{max_tier + 1}]]"


REG_FILE, REG_TTL_H = os.path.join(DATA_DIR, "registry.json"), 24


def _tournaments(since_year, max_tier, refresh=False, quiet=False):
    """Daftar turnamen dari API, disimpan di data/registry.json (cache 24 jam). Ini pengganti mengedit kode."""
    old = _read_json(REG_FILE) or {}
    ok = old.get("params") == [since_year, max_tier] and "records" in old
    if ok and not refresh:
        age_h = (pd.Timestamp.now("UTC") - pd.Timestamp(old.get("fetched_at") or "1970-01-01T00:00:00Z")).total_seconds() / 3600
        if age_h < REG_TTL_H:
            return old["records"]
    try:
        recs = _get("tournament", {"conditions": _cond(since_year, max_tier), "order": "startdate desc"})
    except Exception:
        if ok:
            return old["records"]  # API gagal: pakai daftar tersimpan walau sudah lama
        raise
    if not (quiet and ok and old["records"] == recs):  # quiet: tulis hanya bila berubah (commit sinkronisasi tidak berisik)
        _write_json(REG_FILE, {"fetched_at": _now(), "params": [since_year, max_tier], "records": recs})
    return recs


def clear_registry_cache():
    try:
        os.remove(REG_FILE)
    except OSError:
        pass


def diagnose(since_year, max_tier):
    """Contoh respons endpoint turnamen (3 baris) untuk memeriksa nama field. Kunci API tidak ikut ditampilkan."""
    params = {"wiki": WIKI, "limit": 3, "conditions": _cond(since_year, max_tier), "order": "startdate desc"}
    try:
        r = requests.get(f"{BASE}/tournament", headers=_headers(), timeout=30, params=params)
        try:
            body = r.json()
        except ValueError:
            body = r.text[:500]
        return {"status": r.status_code, "params": params, "response": body}
    except Exception as e:
        return {"error": str(e), "params": params}


_SEASONISH = re.compile(r"^(season|spring|summer|autumn|fall|winter|split|stage|qualifier|s)[_ ]?\d*$|^\d{4}$", re.I)


def _entry(r):
    """Ubah catatan turnamen API ke format registry. Region diturunkan dari nama halaman (heuristik),
    league dari `seriespage`, split dari tanggal mulai (Jan-Jun = Split 1, Jul-Des = Split 2)."""
    p = (r.get("pagename") or "").replace(" ", "_")
    parts = [x for x in p.split("/") if x]
    unk = lambda s: "" if s.startswith("0000") else s  # "0000-01-01" = tanggal belum diketahui
    sd, ed = unk(str(r.get("startdate") or "")[:10]), unk(str(r.get("enddate") or "")[:10])
    d, e = pd.to_datetime(sd, errors="coerce"), pd.to_datetime(ed, errors="coerce")
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    fin = str(r.get("status") or "").lower() == "finished"
    if pd.notna(e):
        final = fin or e < today - pd.Timedelta(days=3)
    else:  # tanggal selesai tidak diketahui: anggap selesai bila sudah mulai > 120 hari lalu
        final = fin or (pd.notna(d) and d < today - pd.Timedelta(days=120))
    nm = lambda s: s.replace("_", " ").replace("/", " ").strip()
    rest = [x for x in parts[1:] if not _SEASONISH.match(x)]
    region = nm(rest[0]) if rest else "International"
    series = (r.get("seriespage") or "").strip()
    league = nm(series) if series else (nm(" ".join([parts[0]] + rest[:1])) if parts else "Uncategorized")
    year = int(d.year) if pd.notna(d) else None
    return {"path": p, "name": r.get("name") or r.get("tickername") or nm(p), "region": region, "league": league,
            "year": year, "split": f"{year} Split {1 if d.month <= 6 else 2}" if year else "Uncategorized",
            "live": not final, "final": final, "upcoming": bool(pd.notna(d) and d > today), "patch": r.get("patch") or "",
            "start": sd, "end": "" if pd.isna(e) else ed, "auto": True}

def get_registry(manual, since_year=2024, max_tier=3, refresh=False, quiet=False):
    """Daftar turnamen = hasil penemuan API + daftar manual. Label/region manual menang; status SELESAI dari API
    menang atas flag live manual yang usang. Bila API gagal, hanya daftar manual dipakai. Return (registry, error)."""
    n = lambda p: p.replace(" ", "_").lower()
    auto, err = {}, None
    try:
        for r in _tournaments(since_year, max_tier, refresh, quiet):
            e = _entry(r)
            if e["path"]:
                auto[n(e["path"])] = e
    except Exception as ex:
        err = str(ex)
    reg = {}
    for name, m in manual.items():
        e = dict(auto.pop(n(m["path"]), {"auto": False, "final": not m.get("live", False)}))
        e.update({k: v for k, v in m.items() if k in ("path", "region", "league", "split", "year")})
        e["live"] = bool(m.get("live", True)) and not e.get("final", False)
        e["final"] = not e["live"]
        reg[name] = e
    for _, e in auto.items():
        reg[e["name"] if e["name"] not in reg else f'{e["name"]} ({e["path"]})'] = e
    key = lambda kv: kv[1].get("start") or str(kv[1].get("year") or "")
    return dict(sorted(reg.items(), key=key, reverse=True)), err


# ---------- pemuatan data ----------
LIVE_TTL_MIN = 60
_now = lambda: pd.Timestamp.now("UTC").isoformat()


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path, obj):
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh)
    except OSError:
        pass


def load_one(key, info, force=False, quiet=False):
    """Return (data, sumber). Turnamen selesai: snapshot di disk dipakai selamanya. Turnamen live: snapshot dipakai
    bila umurnya < 60 menit, selain itu ambil dari API (force=True memaksa). quiet: tulis hanya bila data berubah."""
    final = info.get("final", not info.get("live", False))
    f = os.path.join(DATA_DIR, f"{key.replace(' ', '_').replace('/', '_')}.json")  # nama sama dengan versi lama
    d = _read_json(f)
    data, at = (d, None) if isinstance(d, list) else ((d or {}).get("matches"), (d or {}).get("fetched_at"))
    age = None if at is None else (pd.Timestamp.now("UTC") - pd.Timestamp(at)).total_seconds() / 60
    if data is not None and (final or (not force and age is not None and age < LIVE_TTL_MIN)):
        return data, "disk" + ("" if age is None else f" · {int(age)} mnt")
    new = _fetch(info["path"])
    if not (quiet and data == new and at is not None):
        _write_json(f, {"fetched_at": _now(), "matches": new})
    return new, "API"


def load_many(keys, registry, progress=None, force=False):
    frames, allm, rows = [], [], []
    for i, k in enumerate(keys):
        if progress:
            progress(i, len(keys), k)
        try:
            ms, src = load_one(k, registry[k], force)
            for m in ms:
                m["tournament"] = k
            fr = core.from_liquipedia(ms)
            allm += ms
            frames.append(fr)
            last = fr.date.max() if len(fr) else pd.NaT
            rows.append({"Turnamen": k, "Sumber": src, "Seri": len(ms), "Game": len(fr),
                         "Match terakhir": "-" if pd.isna(last) else f"{last:%Y-%m-%d}"})
        except Exception as e:
            st.error(f"{k}: {e}")
    if progress:
        progress(len(keys), len(keys), "")
    st.session_state["matches"] = allm  # data per seri, dipakai simulator playoff
    st.session_state["load_info"] = pd.DataFrame(rows)
    st.session_state["loaded_at"] = pd.Timestamp.now("UTC")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if df.empty:
        raise RuntimeError("Tidak ada game selesai yang berhasil dimuat.")
    return core.prepare(df)


def sync_all(manual, since_year=2024, max_tier=3, pause=1.5):
    """Dipakai sync.py (GitHub Actions): perbarui daftar turnamen dan snapshot data; lewati yang belum mulai."""
    reg, err = get_registry(manual, since_year, max_tier, refresh=True, quiet=True)
    if err:
        print("PERINGATAN daftar turnamen:", err)
    for name, info in reg.items():
        if info.get("upcoming"):
            continue
        try:
            ms, src = load_one(name, info, force=True, quiet=True)
            print(f"{name}: {len(ms)} seri ({src})")
            if src == "API":
                time.sleep(pause)  # jeda antar permintaan API
        except Exception as e:
            print(f"GAGAL {name}: {e}")
    return reg


def _add(names):
    st.session_state["picked"] = sorted(set(st.session_state.get("picked", [])) | set(names))


def _clear():
    st.session_state["picked"] = []


def tournament_picker(registry):
    """3 filter + 1 daftar pilihan (state tunggal, tanpa sinkronisasi manual)."""
    g = lambda v, k: v.get(k) or "Uncategorized"
    regions = sorted({g(v, "region") for v in registry.values()}, key=lambda r: (r != "International", r))
    splits = sorted({g(v, "split") for v in registry.values()}, reverse=True)
    leagues = sorted({g(v, "league") for v in registry.values()})
    with st.expander("Filter turnamen", expanded=True):
        reg = st.multiselect("Region", regions)
        spl = st.multiselect("Split", splits)
        lg = st.multiselect("League", leagues)
        hide_up = st.checkbox("Sembunyikan yang belum mulai", value=True)
    names = [n for n, v in registry.items()
             if (not reg or g(v, "region") in reg) and (not spl or g(v, "split") in spl)
             and (not lg or g(v, "league") in lg) and not (hide_up and v.get("upcoming"))]
    c1, c2 = st.columns(2)
    c1.button(f"＋ Tambah {len(names)} hasil", on_click=_add, args=(names,), disabled=not names, width="stretch")
    c2.button("Kosongkan", on_click=_clear, width="stretch")
    return st.multiselect("Turnamen dipilih", list(registry), key="picked",
                          format_func=lambda n: n + (" ⏳ belum mulai" if registry[n].get("upcoming") else " 🔴 live" if registry[n].get("live") else ""))
