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
