"""Pengambilan data Liquipedia: penemuan turnamen otomatis, pagination, cache, progres."""
import json, os, re, time, requests, pandas as pd, streamlit as st
import core

BASE, PAGE, DATA_DIR, WIKI = "https://api.liquipedia.net/api/v3", 500, "data", "mobilelegends"
VERSION = 4  # dinaikkan tiap perubahan antarmuka; app.py memeriksanya agar file yang tidak cocok langsung ketahuan


def _headers():
    key = os.environ.get("LIQUIPEDIA_API_KEY")  # dipakai oleh sync.py di GitHub Actions
    if not key:
        try:
            key = st.secrets["LIQUIPEDIA_API_KEY"]
        except Exception:
            raise RuntimeError("LIQUIPEDIA_API_KEY belum diisi (Secrets Streamlit atau variabel lingkungan)")
    return {"Authorization": f"Apikey {key}", "User-Agent": "HeroStatsCollector/1.0"}

class RateLimited(RuntimeError):
    """API membatasi permintaan (batas sekitar 60 per jam) atau tidak merespons."""


_budget = {"limit": None, "used": 0}


def set_budget(limit):
    _budget.update(limit=limit, used=0)


def budget_left():
    return 10 ** 9 if _budget["limit"] is None else _budget["limit"] - _budget["used"]


def _request(endpoint, params):
    """Satu permintaan dengan retry. Timeout berulang atau HTTP 429 dianggap batas laju (RateLimited)."""
    for attempt in range(3):
        if budget_left() < 1:
            raise RateLimited("jatah permintaan untuk proses ini habis")
        _budget["used"] += 1
        try:
            r = requests.get(f"{BASE}/{endpoint}", headers=_headers(), timeout=30, params=params)
        except requests.RequestException as e:
            if attempt == 2:
                raise RateLimited(f"API tidak merespons (timeout berulang), kemungkinan batas ±60 permintaan/jam: {e}")
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            try:
                wait = int(r.headers.get("Retry-After", 30))
            except (TypeError, ValueError):
                wait = 30
            if attempt == 2 or wait > 90:
                raise RateLimited("API menolak permintaan (429): batas ±60 per jam tercapai")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json().get("result", [])


def _get(endpoint, params):
    out, offset = [], 0
    while True:  # limit 500 per request → ambil halaman berikutnya sampai habis
        batch = _request(endpoint, {"wiki": WIKI, "limit": PAGE, "offset": offset, **params})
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


INTL = ("msc", "world_championship", "esports_nations", "esports_world_cup", "asian_games", "sea_games", "iesf")


def _region(r):
    """International untuk seri global yang dikenal; selain itu region lokasi dari API; selain itu Lainnya."""
    key = f'{r.get("seriespage") or ""} {r.get("pagename") or ""}'.lower()
    if any(k in key for k in INTL):
        return "International"
    loc = r.get("locations")
    if isinstance(loc, str):
        try:
            loc = json.loads(loc)
        except ValueError:
            loc = {}
    reg = ((loc or {}).get("region1") or "").strip()
    return reg.title() if reg else "Lainnya"


def _probe(params):
    """Satu permintaan uji kecil; kembalikan ringkasan (status, waktu, ukuran, jumlah, parent)."""
    t0 = time.time()
    try:
        r = requests.get(f"{BASE}/match", headers=_headers(), timeout=60, params={"wiki": WIKI, **params})
        try:
            body = r.json()
        except ValueError:
            return {"status": r.status_code, "teks": r.text[:200]}
        res = body.get("result", []) if isinstance(body, dict) else []
        out = {"status": r.status_code, "detik": round(time.time() - t0, 2), "jumlah": len(res),
               "ukuran_KB": round(len(r.content) / 1024)}
        if res:
            out["KB_per_match"] = round(len(r.content) / 1024 / len(res), 1)
            out["parent"] = sorted({str(m.get("parent")) for m in res})[:6]
        elif isinstance(body, dict):
            out["respons"] = {k: v for k, v in body.items() if k != "result"}
        return out
    except Exception as e:
        return {"error": str(e), "detik": round(time.time() - t0, 2)}


def diagnose_bulk(since_year, max_tier):
    """3 permintaan uji untuk rencana pengambilan banyak turnamen sekaligus: (1) filter global tanggal+tier tanpa
    `parent`, (2) offset dalam (halaman ke-3 dst.), (3) beberapa `parent` sekaligus dengan OR."""
    recent = (pd.Timestamp.now("UTC") - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    c1 = f"[[date::>{recent}]] AND [[liquipediatier::<{max_tier + 1}]]"
    c2 = f"[[date::>{since_year}-01-01]] AND [[liquipediatier::<{max_tier + 1}]]"
    return {"1_global_tanggal_tier": _probe({"limit": 20, "conditions": c1, "order": "date desc"}),
            "2_offset_dalam": _probe({"limit": 5, "offset": 1000, "conditions": c2, "order": "date desc"}),
            "3_OR_dua_parent": _probe({"limit": 20, "conditions": "[[parent::MSC/2026]] OR [[parent::MPL/Indonesia/Season_17]]",
                                      "order": "date desc"})}


def diagnose_matches(path):
    """Contoh pertandingan untuk satu halaman: untuk memeriksa field `parent` dan struktur babak."""
    params = {"wiki": WIKI, "limit": 3, "conditions": f"[[parent::{path}]]"}
    try:
        r = requests.get(f"{BASE}/match", headers=_headers(), timeout=30, params=params)
        res = (r.json() or {}).get("result", [])
        keys = ["match2id", "parent", "parentname", "tournament", "pagename", "section", "stage", "date", "finished", "bestof", "winner"]
        return {"status": r.status_code, "params": params, "jumlah_contoh": len(res),
                "semua_field": sorted(res[0]) if res else [], "contoh": [{k: m[k] for k in keys if k in m} for m in res]}
    except Exception as e:
        return {"error": str(e), "params": params}


def _entry(r):
    """Ubah catatan turnamen API ke format registry. League dari `seriespage` (kosong = Lainnya), region dari data,
    split dari tanggal mulai (Jan-Jun = Split 1, Jul-Des = Split 2)."""
    p = (r.get("pagename") or "").replace(" ", "_")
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
    series = (r.get("seriespage") or "").strip()
    year = int(d.year) if pd.notna(d) else None
    return {"path": p, "name": r.get("name") or r.get("tickername") or nm(p), "region": _region(r),
            "league": nm(series) if series else "Lainnya", "year": year,
            "split": f"{year} Split {1 if d.month <= 6 else 2}" if year else "Uncategorized",
            "live": not final, "final": final, "upcoming": bool(pd.notna(d) and d > today), "patch": r.get("patch") or "",
            "start": sd, "end": "" if pd.isna(e) else ed, "auto": True}


def get_registry(manual, since_year=2024, max_tier=3, refresh=False, quiet=False):
    """Daftar event = hasil penemuan API + daftar manual. Halaman yang alamatnya di bawah halaman event lain (babak,
    kualifikasi, last chance, dst.) digabung ke event induknya, jadi satu event dimuat lengkap dengan semua babaknya.
    Label manual menang; status SELESAI dari API menang atas flag live manual yang usang. Return (registry, error)."""
    n = lambda p: p.replace(" ", "_").lower()
    auto, err = {}, None
    try:
        for r in _tournaments(since_year, max_tier, refresh, quiet):
            e = _entry(r)
            if e["path"]:
                auto[n(e["path"])] = e
    except Exception as ex:
        err = str(ex)
    man = {n(m["path"]): (name, m) for name, m in manual.items()}
    cands = set(auto) | set(man)
    orig = lambda p: auto[p]["path"] if p in auto else man[p][1]["path"]

    def root_of(p):  # awalan alamat terpendek yang juga merupakan event
        s = p.split("/")
        return next(("/".join(s[:i]) for i in range(1, len(s)) if "/".join(s[:i]) in cands), p)
    groups = {}
    for p in cands:
        groups.setdefault(root_of(p), []).append(p)
    events, lmap = [], {}
    for root, members in groups.items():
        kids = [p for p in members if p != root]
        base = auto.get(root)
        if root in man:
            name, m = man[root]
            e = dict(base or {"auto": False, "region": "Lainnya", "league": "Lainnya", "upcoming": False, "start": "", "end": ""})
            e.update({k: v for k, v in m.items() if k in ("path", "region", "league", "split", "year")})
            if base and m.get("league") and base["league"] != m["league"]:
                lmap.setdefault(base["league"], set()).add(m["league"])
            api_final = all([base["final"] if base else not m.get("live", False)] + [auto[p]["final"] for p in kids if p in auto])
            e["live"] = bool(m.get("live", True)) and not api_final
        else:
            name, e = base["name"], dict(base)
            e["live"] = not all([base["final"]] + [auto[p]["final"] for p in kids if p in auto])
        e["final"] = not e["live"]
        e["paths"] = [e["path"]] + sorted(orig(p) for p in kids)
        starts = [e.get("start")] + [auto[p]["start"] for p in kids if p in auto]
        ends = [auto[p]["end"] for p in [root] + kids if p in auto]
        e["start"] = e.get("start") or min([s for s in starts if s] or [""])
        e["end"] = max([x for x in ends if x] or [""])
        events.append((name, e))
    one = {k: next(iter(v)) for k, v in lmap.items() if len(v) == 1}  # penyamaan hanya bila tidak ada konflik
    reg = {}
    for name, e in sorted(events, key=lambda kv: kv[1].get("start") or str(kv[1].get("year") or ""), reverse=True):
        e["league"] = one.get(e.get("league"), e.get("league"))  # samakan nama liga dengan label manual
        reg[name if name not in reg else f'{name} ({e["path"]})'] = e
    return reg, err


# ---------- pemuatan data ----------
LIVE_TTL_MIN, MIN_REFRESH_MIN = 240, 15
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


def _fetch_event(info):
    """Ambil pertandingan dari halaman utama event dan semua halaman babaknya."""
    norm = lambda p: str(p or "").replace(" ", "_").lower()
    paths = info.get("paths") or [info["path"]]
    out, seen, covered = [], set(), set()
    for i, p in enumerate(paths):
        if norm(p) in covered:  # babak ini sudah ikut terambil lewat halaman induk (pertandingan induk memuat `pagename` babak)
            continue
        if i:
            time.sleep(0.3)
        for m in _fetch(p):
            covered.add(norm(m.get("pagename")))
            k = m.get("match2id")
            if k is None or k not in seen:
                seen.add(k)
                out.append(m)
    return out


def _snap(key):
    return os.path.join(DATA_DIR, f"{key.replace(' ', '_').replace('/', '_')}.json")  # nama sama dengan versi lama


def load_one(key, info, force=False, quiet=False, fallback=True):
    """Return (data, sumber). Selesai: snapshot di disk dipakai selamanya. Live: snapshot dipakai bila umurnya < 4 jam
    (dengan force: < 15 menit, agar klik berulang tidak menghabiskan jatah API). Bila API gagal dan ada snapshot lama,
    snapshot itu dipakai. quiet: tulis hanya bila data berubah."""
    final = info.get("final", not info.get("live", False))
    f = _snap(key)
    d = _read_json(f)
    data, at = (d, None) if isinstance(d, list) else ((d or {}).get("matches"), (d or {}).get("fetched_at"))
    age = None if at is None else (pd.Timestamp.now("UTC") - pd.Timestamp(at)).total_seconds() / 60
    if data is not None and (final or (age is not None and age < (MIN_REFRESH_MIN if force else LIVE_TTL_MIN))):
        return data, "disk" + ("" if age is None else f" · {int(age)} mnt")
    try:
        new = _fetch_event(info)
    except Exception:
        if fallback and data is not None:
            return data, "disk · usang (API gagal)"
        raise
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
            rows.append({"Turnamen": k, "Halaman": len(registry[k].get("paths") or [1]), "Sumber": src, "Seri": len(ms), "Game": len(fr),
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


def sync_all(manual, since_year=2024, max_tier=3, budget=45, pause=1.0):
    """Dipakai sync.py (GitHub Actions). Hemat jatah API (sekitar 60 permintaan/jam, dibagi dengan aplikasi): turnamen live
    diperbarui dulu, lalu turnamen selesai yang belum punya snapshot (yang terbaru lebih dulu). Pengisian awal berlangsung
    bertahap: run berikutnya melanjutkan yang tersisa. Berhenti rapi bila jatah habis."""
    set_budget(budget)
    reg, err = get_registry(manual, since_year, max_tier, quiet=True)
    if err:
        print("PERINGATAN daftar turnamen:", err)
    live, backfill = [], []
    for name, info in reg.items():
        if info.get("upcoming"):
            continue
        if not info.get("final", not info.get("live", False)):
            live.append((name, info))
        elif not os.path.exists(_snap(name)):
            backfill.append((name, info))
    backfill.sort(key=lambda t: t[1].get("start") or "", reverse=True)
    done = 0
    for name, info in live + backfill:
        if budget_left() < 1:
            break
        if budget_left() < len(info.get("paths") or [1]):
            continue  # tidak cukup untuk kasus terburuk; coba yang lebih kecil
        try:
            ms, src = load_one(name, info, force=True, quiet=True, fallback=False)
            done += 1
            print(f"{name}: {len(ms)} seri ({src})")
            if src == "API":
                time.sleep(pause)
        except RateLimited as e:
            print("BERHENTI (jatah API):", e)
            break
        except Exception as e:
            print(f"GAGAL {name}: {e}")
    pending = sum(1 for n, _ in backfill if not os.path.exists(_snap(n)))
    print(f"Selesai: {done} turnamen diproses, {_budget['used']}/{budget} permintaan terpakai, {pending} menunggu giliran")
    return reg


def _add(names):
    st.session_state["picked"] = sorted(set(st.session_state.get("picked", [])) | set(names))


def _clear():
    st.session_state["picked"] = []


def tournament_picker(registry):
    """Filter Liga, Split, Region + satu daftar pilihan (state tunggal). Event memuat semua babak/kualifikasinya."""
    g = lambda v, k: v.get(k) or "Lainnya"
    last = lambda x: (x == "Lainnya", x.lower())
    leagues = sorted({g(v, "league") for v in registry.values()}, key=last)
    splits = sorted({g(v, "split") for v in registry.values()}, reverse=True)
    regions = sorted({g(v, "region") for v in registry.values()}, key=lambda r: (r == "Lainnya", r != "International", r))
    with st.expander("Filter turnamen", expanded=True):
        lg = st.multiselect("Liga", leagues)
        spl = st.multiselect("Split", splits)
        reg = st.multiselect("Region", regions)
        hide_up = st.checkbox("Sembunyikan yang belum mulai", value=True)
    names = [n for n, v in registry.items()
             if (not lg or g(v, "league") in lg) and (not spl or g(v, "split") in spl)
             and (not reg or g(v, "region") in reg) and not (hide_up and v.get("upcoming"))]
    c1, c2 = st.columns(2)
    c1.button(f"＋ Tambah {len(names)} hasil", on_click=_add, args=(names,), disabled=not names, width="stretch")
    c2.button("Kosongkan", on_click=_clear, width="stretch")
    tag = lambda n: (f" · {len(registry[n]['paths'])} halaman" if len(registry[n].get("paths") or []) > 1 else "") + \
        (" ⏳ belum mulai" if registry[n].get("upcoming") else " 🔴 live" if registry[n].get("live") else "")
    return st.multiselect("Turnamen dipilih", list(registry), key="picked", format_func=lambda n: n + tag(n))
