"""Normalisasi nama tim & klasifikasi stage (diport dari utils lama, dengan perbaikan bug)."""

TEAM_NORMALIZATION = {  # tambahkan rebrand tim baru di sini
    "AP.Bren": "Falcons AP.Bren",
    "ECHO": "Team Liquid PH",
}

# (prioritas, kata kunci) — aturan pertama yang cocok menang; semua dibandingkan dalam huruf kecil
STAGE_RULES = [
    (40, ("playoff", "final", "knockout")),
    (30, ("rumble", "play-in", "play in")),
    (20, ("stage 2",)),
    (10, ("regular season", "league stage", "group", "swiss", "week", "stage 1")),
]


def normalize_team(n):
    n = (n or "").strip()
    return TEAM_NORMALIZATION.get(n, n)


def get_stage_info(pagename, section):
    """Kembalikan (nama_stage, prioritas); aman untuk nilai None."""
    src = section or ""
    if "/" not in src:
        src = pagename or ""
    stage = (src.split("/")[-1] if "/" in src else src).replace("_", " ").strip() or "Uncategorized"
    low = stage.lower()
    return stage, next((p for p, kws in STAGE_RULES if any(k in low for k in kws)), 99)


from datetime import timedelta as _td, timezone as _tz
WIB = _tz(_td(hours=7))


def to_wib(x):
    """Liquipedia times are UTC; return a tz-naive Timestamp in WIB (UTC+7), or NaT."""
    from datetime import timedelta, timezone
    import pandas as pd
    t = pd.to_datetime(x, errors="coerce", utc=True)
    return t if pd.isna(t) else t.tz_convert(timezone(timedelta(hours=7))).tz_localize(None)


def to_local(x, tz):
    """Ubah waktu (string, epoch, atau Timestamp; UTC bila naive) ke zona `tz` (nama IANA atau 'UTC'). Hasil tz-naive, NaT bila tidak valid."""
    import pandas as pd
    from zoneinfo import ZoneInfo
    t = pd.to_datetime(x, errors="coerce", utc=True)
    if pd.isna(t):
        return pd.NaT
    try:
        zone = ZoneInfo(tz) if tz else WIB
    except Exception:
        zone = WIB
    return t.tz_convert(zone).tz_localize(None)


def tz_label(tz):
    """Label singkat zona untuk tampilan, mis. 'WIB' atau 'Asia/Tokyo (UTC+09:00)'."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    try:
        off = datetime.now(ZoneInfo(tz)).utcoffset()
    except Exception:
        return tz or "WIB"
    if tz == "Asia/Jakarta":
        return "WIB"
    mins = int(off.total_seconds() // 60)
    sign = "+" if mins >= 0 else "-"
    return f"{tz} (UTC{sign}{abs(mins)//60:02d}:{abs(mins)%60:02d})"
