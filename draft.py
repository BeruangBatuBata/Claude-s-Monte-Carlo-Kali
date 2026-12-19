"""Model & logika Drafting Assistant (tanpa UI)."""
import copy, math
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from utils.hero_data import HERO_PROFILES, HERO_DAMAGE_TYPE
except ImportError:
    try:
        from hero_data import HERO_PROFILES, HERO_DAMAGE_TYPE
    except ImportError:
        HERO_PROFILES, HERO_DAMAGE_TYPE = {}, {}

# Curated profiles (hero_data.py) stay as they are. Heroes missing from them get a draft from hero_data_auto.json (made by hero_sync.py):
# role only for new heroes, a copy of the curated profile for spelling variants. CURATED_PROFILES = what the user maintains by hand.
CURATED_PROFILES = dict(HERO_PROFILES)
HERO_PROFILES, HERO_DAMAGE_TYPE = dict(HERO_PROFILES), dict(HERO_DAMAGE_TYPE)  # copies: the user's module dicts are never modified
AUTO_NEW, AUTO_VARIANT = set(), set()
if HERO_PROFILES:
    try:
        import hero_sync as _hs
        AUTO_NEW, AUTO_VARIANT = _hs.apply_auto(HERO_PROFILES, HERO_DAMAGE_TYPE, _hs.load_auto())
    except Exception:  # drafts are optional: never break the app because of them
        AUTO_NEW, AUTO_VARIANT = set(), set()

ROLES = ["EXP", "Jungle", "Mid", "Gold", "Roam"]


def team_tags(picks):
    """picks: {peran: hero}. Pakai build yang primary_role-nya cocok dengan slot; bila tidak ada,
    fallback ke logika lama (build pertama, atau Tank bila tim belum punya front-line)."""
    tags = defaultdict(int)
    has_front = any("Front-line" in p["tags"] for h in picks.values() for p in HERO_PROFILES.get(h, []))
    for role, h in picks.items():
        ps = HERO_PROFILES.get(h)
        if not ps:
            continue
        build = next((p for p in ps if p["primary_role"] == role), None)
        if build is None:
            build = ps[0]
            if len(ps) > 1 and not has_front:
                build = next((p for p in ps if "Tank" in p["build_name"]), ps[0])
        for t in build["tags"]:
            tags[t] += 1
    return tags


class Featurizer:
    """Fitur: hero×peran, ban, tim (blue +1 / red -1), jumlah tag per sisi."""
    def __init__(self, heroes, teams):
        self.heroes, self.teams = heroes, teams
        self.tags = sorted({t for ps in HERO_PROFILES.values() for p in ps for t in p["tags"]})
        names = ([f"{h}_{r}" for h in heroes for r in ROLES] + [f"{h}_Ban" for h in heroes] + teams
                 + [f"{s}_{t}_count" for s in ("blue", "red") for t in self.tags])
        self.idx, self.n = {n: i for i, n in enumerate(names)}, len(names)

    def vec(self, state, use_team=True):
        x = np.zeros(self.n)

        def put(key, val):
            i = self.idx.get(key)
            if i is not None:
                x[i] = val
        for s, sg in (("blue", 1), ("red", -1)):
            d = state[s]
            for r, h in d["picks"].items():
                put(f"{h}_{r}", sg)
            for h in d["bans"]:
                put(f"{h}_Ban", sg)
            if use_team and d["team"]:
                put(d["team"], sg)
            for t, c in team_tags(d["picks"]).items():
                put(f"{s}_{t}_count", c)
        return x


def _state(r):
    return {"blue": {"picks": dict(zip(ROLES, r.blue_picks)), "bans": r.blue_bans, "team": r.blue},
            "red": {"picks": dict(zip(ROLES, r.red_picks)), "bans": r.red_bans, "team": r.red}}


def train(df):
    """Latih XGBoost & regresi logistik, validasi silang, pakai yang terbaik. Return (feat, model, acc, nama)."""
    d = df[(df.blue_picks.str.len() == 5) & (df.red_picks.str.len() == 5)]
    if len(d) < 50:
        raise ValueError("Need at least 50 games with 5 picks per side to train the model.")
    heroes = sorted({h for c in ("blue_picks", "red_picks") for l in d[c] for h in l})
    f = Featurizer(heroes, sorted(set(d.blue) | set(d.red)))
    X = np.array([f.vec(_state(r)) for r in d.itertuples()])
    y = (d.winner == "blue").astype(int).values
    models = {"Logistic": LogisticRegression(C=0.3, max_iter=1000)}
    if XGBClassifier:
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
    acc = {k: float(cross_val_score(m, X, y, cv=5).mean()) for k, m in models.items()}
    best = max(acc, key=acc.get)
    return f, models[best].fit(X, y), acc, best


def p_blue(f, model, state, use_team=True):
    return float(model.predict_proba([f.vec(state, use_team)])[0, 1])


def can_play(h, r):
    ps = HERO_PROFILES.get(h)
    return not ps or any(p["primary_role"] == r for p in ps)


def suggest(f, model, state, side, phase, avail, k=8, strict_roles=True):
    """PICK: hero+peran terbaik untuk `side`. BAN: hero yang paling merugikan `side` bila di-pick lawan."""
    tgt = side if phase == "PICK" else ("red" if side == "blue" else "blue")
    cands = [(h, r) for h in avail for r in ROLES
             if r not in state[tgt]["picks"] and (not strict_roles or can_play(h, r))]
    if not cands:
        return pd.DataFrame()
    X = []
    for h, r in cands:
        s = copy.deepcopy(state)
        s[tgt]["picks"][r] = h
        X.append(f.vec(s))
    pb = model.predict_proba(np.array(X))[:, 1]
    d = pd.DataFrame(cands, columns=["Hero", "Role"])
    d["p"] = (pb if side == "blue" else 1 - pb) * 100
    if phase == "PICK":
        return d.loc[d.groupby("Hero").p.idxmax()].nlargest(k, "p").rename(columns={"p": "Win prob %"})
    return d.loc[d.groupby("Hero").p.idxmin()].nsmallest(k, "p").rename(columns={"p": "Win prob % if picked by opponent"})


def explain(picks):
    """Catatan komposisi tim; picks = {peran: hero}."""
    picks = {r: h for r, h in picks.items() if h}
    if not picks:
        return ["Waiting for picks…"]
    if not HERO_PROFILES:
        return ["Hero profile data (hero_data.py) not found."]
    tg, heroes = team_tags(picks), list(picks.values())
    out = []
    if not tg.get("Front-line") and not tg.get("Initiator"):
        out.append("⚠️ No durable front-line or initiator.")
    mg = sum("Magic" in HERO_DAMAGE_TYPE.get(h, []) for h in heroes)
    ph = sum("Physical" in HERO_DAMAGE_TYPE.get(h, []) for h in heroes)
    if mg == 0 and ph > 1: out.append("⚠️ Lacks magic damage.")
    elif ph == 0 and mg > 1: out.append("⚠️ Lacks physical damage.")
    else: out.append("✅ Balanced damage profile.")
    if tg["High Mobility"] >= 2 and tg["Burst"] >= 2: out.append("📈 Strong pick-off potential.")
    if tg["Poke"] >= 2 and tg["Long Range"] >= 1: out.append("📈 Strong poke & siege composition.")
    if tg["Initiator"] >= 1 and tg["AoE Damage"] >= 2: out.append("📈 Strong in team fights.")
    return out

def series_probs(p, n=3):
    """Peluang skor seri BO-n; asumsi tiap game independen dengan peluang menang sama."""
    need, q, res = math.ceil((n + 1) / 2), 1 - p, {}
    for loss in range(need):
        c = math.comb(need - 1 + loss, need - 1)
        res[f"{need}-{loss}"] = c * p ** need * q ** loss
        res[f"{loss}-{need}"] = c * q ** need * p ** loss
    return dict(sorted(res.items(), key=lambda kv: -kv[1]))
