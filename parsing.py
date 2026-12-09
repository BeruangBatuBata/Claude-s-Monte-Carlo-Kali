"""Normalisasi nama tim & klasifikasi stage (diport dari utils lama, dengan perbaikan bug)."""

TEAM_NORMALIZATION = {  # tambahkan rebrand tim baru di sini
    "AP.Bren": "Falcons AP.Bren",
    "ECHO": "Team Liquid PH",
}

# (prioritas, kata kunci) — aturan pertama yang cocok menang; semua dibandingkan dalam huruf kecil
STAGE_RULES = [
    (40, ("playoff", "final", "knockout")),
    (30, ("rumble", "play-in", "play in", "last chance", "wildcard", "wild card", "decider")),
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


def to_local(x, tz="Asia/Jakarta"):
    """Liquipedia times are UTC; return a tz-naive Timestamp in the given IANA time zone, or NaT."""
    import pandas as pd
    t = pd.to_datetime(x, errors="coerce", utc=True)
    return t if pd.isna(t) else t.tz_convert(tz).tz_localize(None)


def tz_label(tz):
    """'WIB (UTC+07:00)'-style label for an IANA time zone name."""
    import pandas as pd
    now = pd.Timestamp.now(tz)
    off, ab = now.strftime("%z"), now.tzname() or tz
    return f"{ab} (UTC{off[:3]}:{off[3:]})"
