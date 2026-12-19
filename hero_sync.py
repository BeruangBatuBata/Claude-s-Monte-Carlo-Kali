"""Hero profile gaps: finds heroes that appear in the match data but have no curated profile in hero_data.py and writes
drafts to hero_data_auto.json. The curated file is never changed; the app merges the drafts behind it (see draft.py).

Run by hand or from the GitHub Action after the data sync:  python hero_sync.py
- new hero: a draft with the role(s) it is picked in (pick slot order = EXP, Jungle, Mid, Gold, Roam), no tags, no damage type.
- spelling variant (same letters/digits ignoring case and punctuation, e.g. "Yi Sun-Shin" vs "Yi Sun-shin"): a copy of the curated profile.
Tags, class and damage type of new heroes stay a manual job: add the hero to hero_data.py and the draft is ignored."""
import copy, glob, json, os, re, sys
from datetime import datetime, timezone

ROLES = ["EXP", "Jungle", "Mid", "Gold", "Roam"]
AUTO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hero_data_auto.json")
_SKIP = ("_", "standings_", "registry", "hero_data_auto")
NOT_A_HERO = {"default", "tbd", "none", "null", "unknown", "n/a", "-", ""}  # placeholders Liquipedia uses for an unknown pick


def _key(n):
    return re.sub(r"[^a-z0-9]", "", str(n).lower())


def slot_counts(df, roles=ROLES):
    """{hero: {role: picks}} from drafts where a side has all 5 picks (the slot is the role)."""
    out = {}
    for s in ("blue", "red"):
        lst = df[f"{s}_picks"]
        ok = lst.str.len() == len(roles)
        for k, r in enumerate(roles):
            for h, n in lst[ok].str[k].value_counts().items():
                out.setdefault(h, {})
                out[h][r] = out[h].get(r, 0) + int(n)
    return out


def draft_entries(df, known, roles=ROLES, min_picks=3, min_share=.2):
    """(new, variants). new = {hero: {"picks": n, "builds": [...]}} for heroes not in `known`; variants = {spelling: curated name}.
    A hero gets one build per role it is picked in at least `min_picks` times and `min_share` of its picks (always its top role)."""
    counts, keys = slot_counts(df, roles), {}
    for h in known:
        keys.setdefault(_key(h), h)
    new, variants = {}, {}
    for h, c in sorted(counts.items()):
        if h in known or str(h).strip().lower() in NOT_A_HERO:
            continue
        if _key(h) in keys:
            variants[h] = keys[_key(h)]
            continue
        tot = sum(c.values())
        rs = [r for r, n in sorted(c.items(), key=lambda x: (-x[1], roles.index(x[0]))) if n >= min_picks and n / tot >= min_share]
        rs = rs or [max(c, key=lambda r: (c[r], -roles.index(r)))]
        new[h] = {"picks": tot, "builds": [{"build_name": r, "primary_role": r, "sub_role": [], "tags": []} for r in rs]}
    return new, variants


def data_fingerprint(data_dir="data"):
    """Cheap fingerprint (names, sizes, modification times) of the cached tournament snapshots: changes whenever data is added or refreshed."""
    out = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        if not os.path.basename(f).startswith(_SKIP):
            try:
                st_ = os.stat(f)
                out.append((os.path.basename(f), st_.st_size, st_.st_mtime_ns))
            except OSError:
                pass
    return tuple(out)


def snippet(new):
    """Paste-ready lines for hero_data.py: (HERO_PROFILES lines, HERO_DAMAGE_TYPE lines) with empty tags and damage type to fill in."""
    prof, dmg = [], []
    for h, e in sorted(new.items()):
        bs = e["builds"]
        rows = [{"build_name": "Standard" if len(bs) == 1 else b["build_name"], "primary_role": b["primary_role"], "sub_role": [], "tags": []} for b in bs]
        prof.append(f"    {h!r}: {rows!r},")
        dmg.append(f"    {h!r}: [],")
    return prof, dmg


def load_matches(data_dir="data"):
    """All cached Liquipedia matches under data_dir (tournament snapshots), de-duplicated by match id."""
    seen, out = set(), []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.json"))):
        if os.path.basename(f).startswith(_SKIP):
            continue
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        for m in (d if isinstance(d, list) else (d.get("matches") if isinstance(d, dict) else None)) or []:
            if not isinstance(m, dict):
                continue
            mid = m.get("match2id")
            if mid is not None and mid in seen:
                continue
            seen.add(mid)
            out.append(m)
    return out


def load_auto(path=AUTO_FILE):
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write_auto(new, variants, path=AUTO_FILE):
    """Write the drafts; leaves the file alone when nothing changed (no commit noise). Returns True if written."""
    old = load_auto(path)
    if old.get("new") == new and old.get("variants") == variants:
        return False
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                   "note": "Generated by hero_sync.py from the match data. Do not edit: add the hero to hero_data.py instead.",
                   "new": new, "variants": variants}, fh, ensure_ascii=False, indent=1, sort_keys=True)
    return True


def apply_auto(profiles, damage, auto):
    """Add drafts to the in-memory dicts for heroes the curated data lacks; curated entries are never touched.
    Returns (heroes with a role-only draft, heroes copied from a spelling variant)."""
    new, var = set(), set()
    for v, canon in (auto.get("variants") or {}).items():
        if v not in profiles and canon in profiles:
            profiles[v] = copy.deepcopy(profiles[canon])
            damage.setdefault(v, list(damage.get(canon, [])))
            var.add(v)
    for h, e in (auto.get("new") or {}).items():
        if h not in profiles and e.get("builds"):
            profiles[h] = copy.deepcopy(e["builds"])
            damage.setdefault(h, [])
            new.add(h)
    return new, var


def main(data_dir="data"):
    import core
    try:
        from utils.hero_data import HERO_PROFILES
    except ImportError:
        from hero_data import HERO_PROFILES
    ms = load_matches(data_dir)
    if not ms:
        print("No cached matches found; nothing to do.")
        return
    df = core.prepare(core.from_liquipedia(ms))
    new, variants = draft_entries(df, set(HERO_PROFILES))
    print(f"{len(ms)} series, {len(df)} games, {len(HERO_PROFILES)} curated heroes.")
    for h, e in new.items():
        print(f"  NEW      {h}: {e['picks']} picks as " + ", ".join(b["primary_role"] for b in e["builds"]) + "  -> add to hero_data.py")
    for v, c in variants.items():
        print(f"  VARIANT  {v} = {c}")
    print("hero_data_auto.json " + ("updated." if write_auto(new, variants) else "unchanged."))
    if new:
        prof, dmg = snippet(new)
        print("\nPaste into HERO_PROFILES in hero_data.py, then fill in sub_role and tags:")
        print("\n".join(prof))
        print("\nPaste into HERO_DAMAGE_TYPE ('Physical', 'Magic', 'True'):")
        print("\n".join(dmg))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
