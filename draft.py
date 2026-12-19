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

    def row(self, state, use_team=True):
        """{feature index: value} for one draft state (sparse)."""
        out = {}

        def put(key, val):
            i = self.idx.get(key)
            if i is not None:
                out[i] = val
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
        return out

    def vec(self, state, use_team=True):
        x = np.zeros(self.n)
        for i, v in self.row(state, use_team).items():
            x[i] = v
        return x

    def matrix(self, states, use_team=True):
        """Sparse (CSR) feature matrix for many draft states: a dense one would be hundreds of MB for all games."""
        from scipy.sparse import csr_matrix
        ind, dat, ptr = [], [], [0]
        for s in states:
            r = self.row(s, use_team)
            ind += list(r)
            dat += list(r.values())
            ptr.append(len(ind))
        return csr_matrix((np.array(dat, dtype=np.float32), np.array(ind, dtype=np.int32), np.array(ptr)), shape=(len(ptr) - 1, self.n))


def _state(r):
    return {"blue": {"picks": dict(zip(ROLES, r.blue_picks)), "bans": r.blue_bans, "team": r.blue},
            "red": {"picks": dict(zip(ROLES, r.red_picks)), "bans": r.red_bans, "team": r.red}}


def sample_weights(dates, half_life=None):
    """Recency weights: a game `half_life` days older than the newest counts half as much (floor 2%). None = equal weights."""
    if not half_life:
        return np.ones(len(dates))
    age = (dates.max() - dates).dt.total_seconds().values / 86400
    return np.maximum(0.5 ** (age / float(half_life)), 0.02)


def _models():
    ms = {"Logistic": LogisticRegression(C=0.3, max_iter=1000)}
    if XGBClassifier:
        ms["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
    return ms


def _scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"Accuracy": float(((p >= .5) == y).mean()), "Log loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "Brier": float(((p - y) ** 2).mean())}


def fit(df, half_life=120.0, test_frac=0.2, min_games=100):
    """Train on `df` (games table). Older games train, the newest `test_frac` test (time split, like predicting the future);
    the best model (lowest test log loss) is refit on everything. Returns a dict: f, model, name, metrics (table incl. baseline),
    calibration (table), counts and dates. Games are weighted by recency (`half_life` days; None = equal)."""
    d = df[(df.blue_picks.str.len() == 5) & (df.red_picks.str.len() == 5)].sort_values("date", kind="stable").reset_index(drop=True)
    if len(d) < min_games:
        raise ValueError(f"Need at least {min_games} games with 5 picks per side to train and test the model (found {len(d)}).")
    heroes = sorted({h for c in ("blue_picks", "red_picks") for l in d[c] for h in l})
    f = Featurizer(heroes, sorted(set(d.blue) | set(d.red)))
    X = f.matrix([_state(r) for r in d.itertuples()])
    y = (d.winner == "blue").astype(int).values
    w = sample_weights(d.date, half_life)
    cut = int(len(d) * (1 - test_frac))
    if cut < 50 or len(d) - cut < 20 or len(set(y[:cut])) < 2:
        raise ValueError("Not enough games (or only one winner side) for a train/test split; select more data.")
    rows, fitted = [], {}
    base_p = float(np.average(y[:cut], weights=w[:cut]))
    rows.append({"Model": "Baseline (always blue win rate)", **_scores(y[cut:], np.full(len(y) - cut, base_p))})
    for name, m in _models().items():
        m.fit(X[:cut], y[:cut], sample_weight=w[:cut])
        fitted[name] = m
        rows.append({"Model": name, **_scores(y[cut:], m.predict_proba(X[cut:])[:, 1])})
    metrics = pd.DataFrame(rows)
    best = metrics[metrics.Model.isin(fitted)].sort_values("Log loss").Model.iloc[0]
    p_test = fitted[best].predict_proba(X[cut:])[:, 1]
    cal = pd.DataFrame({"p": p_test, "y": y[cut:]})
    cal["bin"] = pd.qcut(cal.p, 5, duplicates="drop")
    cal = cal.groupby("bin", observed=True).agg(**{"Predicted %": ("p", "mean"), "Actual %": ("y", "mean"), "Games": ("y", "size")}).reset_index(drop=True)
    cal[["Predicted %", "Actual %"]] *= 100
    model = _models()[best].fit(X, y, sample_weight=w)
    return {"f": f, "model": model, "name": best, "metrics": metrics, "calibration": cal, "n_all": len(d), "n_train": cut, "n_test": len(d) - cut,
            "date_min": d.date.min(), "date_max": d.date.max(), "test_from": d.date.iloc[cut], "half_life": half_life,
            "baseline_p": base_p, "acc": {r["Model"]: r["Accuracy"] for r in rows}}


def train(df):
    """Old interface: (featurizer, model, {model: accuracy}, best name). Use fit() for the full result."""
    r = fit(df, half_life=None, min_games=50)
    return r["f"], r["model"], {k: v for k, v in r["acc"].items() if k in _models()}, r["name"]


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
        X.append(s)
    pb = model.predict_proba(f.matrix(X))[:, 1]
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
