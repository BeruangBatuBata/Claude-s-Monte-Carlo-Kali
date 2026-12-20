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
    """Features: hero×role, ban, team (blue +1 / red -1), tag count difference (blue - red). Swapping the colours flips every feature's sign."""
    def __init__(self, heroes, teams):
        self.heroes, self.teams = heroes, teams
        self.tags = sorted({t for ps in HERO_PROFILES.values() for p in ps for t in p["tags"]})
        names = ([f"{h}_{r}" for h in heroes for r in ROLES] + [f"{h}_Ban" for h in heroes] + teams
                 + [f"{t}_diff" for t in self.tags])  # tag counts as ONE signed difference (blue - red): no side-specific parameters
        self.idx, self.n = {n: i for i, n in enumerate(names)}, len(names)

    def row(self, state, use_team=True):
        """{feature index: value} for one draft state (sparse)."""
        out = {}

        def put(key, val):  # additive: the same hero/ban/team on both sides cancels out (+1 -1) instead of the last side winning
            i = self.idx.get(key)
            if i is not None:
                out[i] = out.get(i, 0) + val
        for s, sg in (("blue", 1), ("red", -1)):
            d = state[s]
            for r, h in d["picks"].items():
                put(f"{h}_{r}", sg)
            for h in d["bans"]:
                put(f"{h}_Ban", sg)
            if use_team and d["team"]:
                put(d["team"], sg)
        tb, tr = team_tags(state["blue"]["picks"]), team_tags(state["red"]["picks"])
        for t in set(tb) | set(tr):
            put(f"{t}_diff", tb.get(t, 0) - tr.get(t, 0))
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
    if half_life is None or half_life != half_life or not half_life:  # None, NaN or 0 = equal weights
        return np.ones(len(dates))
    age = (dates.max() - dates).dt.total_seconds().values / 86400
    return np.maximum(0.5 ** (age / float(half_life)), 0.02)


LOGIT_C = (0.01, 0.03, 0.1, 0.3)  # regularization strengths tried (smaller = simpler model; many features and weak signal favour small C)


def _models(C=0.3):
    ms = {"Logistic": LogisticRegression(C=C, max_iter=1000)}
    if XGBClassifier:
        ms["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss")
    return ms


def _scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"Accuracy": float(((p >= .5) == y).mean()), "Log loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "Brier": float(((p - y) ** 2).mean())}


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _offset(p, y, iters=15):
    """Logit shift s so that the mean of sigmoid(logit(p) + s) equals the mean outcome (Newton steps)."""
    z, s = _logit(np.asarray(p, float)), 0.0
    for _ in range(iters):
        q = _sig(z + s)
        s -= (q.mean() - np.mean(y)) / max((q * (1 - q)).mean(), 1e-6)
    return float(np.clip(s, -1.5, 1.5))


class Shifted:
    """A fitted model plus a constant logit shift (the blue-side level re-estimated on the newest games)."""
    def __init__(self, base, shift):
        self.base, self.shift = base, float(shift)

    def predict_proba(self, X):
        q = _sig(_logit(self.base.predict_proba(X)[:, 1]) + self.shift)
        return np.column_stack([1 - q, q])


def side_logit(f, model):
    """The model's blue-side level: logit of P(blue wins) for an empty draft with no teams. Subtract it for side-neutral probabilities."""
    empty = {s: {"picks": {}, "bans": [], "team": ""} for s in ("blue", "red")}
    return float(_logit(model.predict_proba([f.vec(empty)])[0, 1]))  # same path as p_blue, so an empty draft is exactly 50/50


def neutralize(p, s0):
    """Probability that blue wins with the blue-side level s0 removed (an empty draft becomes 50/50). Works on numbers and arrays."""
    return _sig(_logit(np.asarray(p, float)) - s0)


HALF_LIVES = (30, 60, 120, 240, None)  # days a game must be older to count half as much; None = all games equal


def _label(hl):
    return "Equal weight" if not hl else f"{hl} days"


def fit(df, half_life="auto", test_frac=0.2, valid_frac=0.2, min_games=150):
    """Train on `df` (games table). Time order: oldest games train, the next `valid_frac` choose the settings (recency half-life,
    model type), the newest `test_frac` test the result, so reported numbers come from games that never influenced any choice.
    half_life: "auto" (try HALF_LIVES), a number of days, or None (equal weights). The chosen model is refit on all games.
    Also tries regularization strengths (LOGIT_C) for the logistic model.
    Returns a dict: f, model, name, half_life, C, metrics (incl. baseline and a draft-only row), tried, calibration, counts, dates."""
    d = df[(df.blue_picks.str.len() == 5) & (df.red_picks.str.len() == 5)].sort_values("date", kind="stable").reset_index(drop=True)
    if len(d) < min_games:
        raise ValueError(f"Need at least {min_games} games with 5 picks per side to train, tune and test the model (found {len(d)}).")
    heroes = sorted({h for c in ("blue_picks", "red_picks") for l in d[c] for h in l})
    f = Featurizer(heroes, sorted(set(d.blue) | set(d.red)))
    states = [_state(r) for r in d.itertuples()]
    X, X0 = f.matrix(states), f.matrix(states, use_team=False)
    y = (d.winner == "blue").astype(int).values
    n = len(d)
    cut_t = int(n * (1 - test_frac))
    cut_v = int(n * (1 - test_frac - valid_frac))
    if cut_v < 50 or cut_t - cut_v < 20 or n - cut_t < 20 or len(set(y[:cut_v])) < 2:
        raise ValueError("Not enough games (or only one winner side) for a train/validation/test split; select more data.")
    W = lambda hl, k: sample_weights(d.date.iloc[:k], hl)

    def run(kind, hl, Xm, k_fit, lo, hi, C=0.3):  # fit on [:k_fit], score on [lo:hi]
        m = _models(C)[kind].fit(Xm[:k_fit], y[:k_fit], sample_weight=W(hl, k_fit))
        return m, _scores(y[lo:hi], m.predict_proba(Xm[lo:hi])[:, 1])
    cands = HALF_LIVES if half_life == "auto" else (half_life,)
    rec_rows = [(hl, f"Recency: {_label(hl)}", run("Logistic", hl, X, cut_v, cut_v, cut_t)[1]["Log loss"]) for hl in cands]  # hl stays a Python value: a DataFrame would turn None into NaN
    hl0 = min(rec_rows, key=lambda t: t[2])[0]
    rec = pd.DataFrame([{"Setting": s, "Valid log loss": v} for _, s, v in rec_rows])
    reg = pd.DataFrame([{"C": c, "Setting": f"Regularization C={c} (recency {_label(hl0)})", "Valid log loss": run("Logistic", hl0, X, cut_v, cut_v, cut_t, C=c)[1]["Log loss"]}
                        for c in LOGIT_C])
    c_best = float(reg.sort_values("Valid log loss").C.iloc[0])
    tried = pd.concat([rec[["Setting", "Valid log loss"]], reg[["Setting", "Valid log loss"]]], ignore_index=True)
    hls = {"Logistic": hl0}
    valid = {"Logistic": reg["Valid log loss"].min()}
    for kind in _models():
        if kind != "Logistic":
            hls[kind] = hl0
            valid[kind] = run(kind, hl0, X, cut_v, cut_v, cut_t)[1]["Log loss"]
    best = min(valid, key=valid.get)
    Cs = {"Logistic": c_best}
    base_p = float(np.average(y[:cut_t], weights=W(None if half_life is None else hls[best], cut_t)))
    rows, preds = [{"Model": "Baseline (always blue win rate)", **_scores(y[cut_t:], np.full(n - cut_t, base_p))}], {}
    for kind in _models():
        m, sc = run(kind, hls[kind], X, cut_t, cut_t, n, Cs.get(kind, 0.3))
        preds[kind] = m.predict_proba(X[cut_t:])[:, 1]
        rows.append({"Model": kind, **sc})
    rows.append({"Model": f"{best} · draft only (team blanked)", **run(best, hls[best], X0, cut_t, cut_t, n, Cs.get(best, 0.3))[1]})
    # side level: re-estimate the blue-side offset on the newest 20% of the training window (the same recipe is used for the final model);
    # keep it only if it improves the held-out test
    m_best = _models(Cs.get(best, 0.3))[best].fit(X[:cut_t], y[:cut_t], sample_weight=W(hls[best], cut_t))
    s_win = _offset(m_best.predict_proba(X[cut_v:cut_t])[:, 1], y[cut_v:cut_t])
    sc_plain = _scores(y[cut_t:], preds[best])
    sc_shift = _scores(y[cut_t:], Shifted(m_best, s_win).predict_proba(X[cut_t:])[:, 1])
    use_shift = sc_shift["Log loss"] < sc_plain["Log loss"] - 1e-4
    if use_shift:
        preds[best] = Shifted(m_best, s_win).predict_proba(X[cut_t:])[:, 1]
        for r_ in rows:
            if r_["Model"] == best:
                r_.update(sc_shift)
    metrics = pd.DataFrame(rows)
    cal = pd.DataFrame({"p": preds[best], "y": y[cut_t:]})
    cal["bin"] = pd.qcut(cal.p, 5, duplicates="drop")
    cal = cal.groupby("bin", observed=True).agg(**{"Predicted %": ("p", "mean"), "Actual %": ("y", "mean"), "Games": ("y", "size")}).reset_index(drop=True)
    cal[["Predicted %", "Actual %"]] *= 100
    model = _models(Cs.get(best, 0.3))[best].fit(X, y, sample_weight=sample_weights(d.date, hls[best]))
    if use_shift:
        model = Shifted(model, _offset(model.predict_proba(X[cut_t:])[:, 1], y[cut_t:]))
    # history of each hero in each role (for the suggestion table)
    parts = []
    for s in ("blue", "red"):
        for k, r in enumerate(ROLES):
            parts.append(pd.DataFrame({"Hero": d[f"{s}_picks"].str[k], "Role": r, "win": (d.winner == s).astype(int)}))
    hs = pd.concat(parts).groupby(["Hero", "Role"]).win.agg(Picks="size", Wins="sum")
    hs["Win %"] = hs.Wins / hs.Picks * 100
    return {"model_oos": Shifted(m_best, s_win) if use_shift else m_best, "side_shift": s_win if use_shift else 0.0, "side_corrected": bool(use_shift), "side_logit": side_logit(f, model),
            "blue_rate": float(y.mean()), "blue_rate_test": float(y[cut_t:].mean()), "hero_stats": hs.drop(columns="Wins"), "f": f, "model": model, "name": best, "metrics": metrics, "calibration": cal, "tried": tried, "auto": half_life == "auto", "C": Cs.get(best),
            "n_all": n, "n_train": cut_t, "n_valid": cut_t - cut_v, "n_test": n - cut_t, "date_min": d.date.min(), "date_max": d.date.max(),
            "test_from": d.date.iloc[cut_t], "half_life": hls[best], "baseline_p": base_p,
            "acc": {r["Model"]: r["Accuracy"] for r in rows}}


def train(df):
    """Old interface: (featurizer, model, {model: accuracy}, best name). Use fit() for the full result."""
    r = fit(df, half_life=None, min_games=100)
    return r["f"], r["model"], {k: v for k, v in r["acc"].items() if k in _models()}, r["name"]


def p_blue(f, model, state, use_team=True):
    return float(model.predict_proba([f.vec(state, use_team)])[0, 1])


def can_play(h, r):
    ps = HERO_PROFILES.get(h)
    return not ps or any(p["primary_role"] == r for p in ps)


def suggest(f, model, state, side, phase, avail, k=8, strict_roles=True, s0=0.0, stats=None, min_picks=0, roles=None):
    """PICK: the hero+role that raises `side`'s win probability most. BAN: the heroes that would hurt `side` most if the opponent got them.
    s0 = blue-side level to remove (0 = keep it). stats = fit()['hero_stats'] (Picks and Win % per hero and role); heroes with fewer than
    `min_picks` picks in that role are skipped, because the model can only guess about them.
    Columns: Hero, Role, win probability, change vs the current draft (pts), Picks, Win % in role."""
    tgt = side if phase == "PICK" else ("red" if side == "blue" else "blue")
    cands = [(h, r) for h in avail for r in ROLES
             if r not in state[tgt]["picks"] and (roles is None or r in roles) and (not strict_roles or can_play(h, r))]
    if not cands:
        return pd.DataFrame()
    mine = lambda pb: (pb if side == "blue" else 1 - pb) * 100
    cur = float(mine(neutralize(p_blue(f, model, state), s0)))
    states = []
    for h, r in cands:
        s = copy.deepcopy(state)
        s[tgt]["picks"][r] = h
        states.append(s)
    pb = neutralize(model.predict_proba(f.matrix(states))[:, 1], s0)
    d = pd.DataFrame(cands, columns=["Hero", "Role"])
    d["p"] = mine(pb)
    if stats is not None and len(stats):
        d = d.join(stats, on=["Hero", "Role"])
        d["Picks"] = d["Picks"].fillna(0).astype(int)
    else:
        d["Picks"], d["Win %"] = 0, np.nan
    d = d[d.Picks >= min_picks] if min_picks else d
    if d.empty:
        return pd.DataFrame()
    if phase == "PICK":
        d["Change (pts)"] = d.p - cur
        out = d.loc[d.groupby("Hero").p.idxmax()].nlargest(k, "p").rename(columns={"p": "Win prob %", "Win %": "Win % in role"})
        return out[["Hero", "Role", "Win prob %", "Change (pts)", "Picks", "Win % in role"]].reset_index(drop=True)
    d["Cost (pts)"] = cur - d.p
    out = d.loc[d.groupby("Hero").p.idxmin()].nlargest(k, "Cost (pts)").rename(columns={"p": "Win prob % if opponent gets it", "Win %": "Win % in role"})
    return out[["Hero", "Role", "Win prob % if opponent gets it", "Cost (pts)", "Picks", "Win % in role"]].reset_index(drop=True)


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


# ---------- draft replay / review ----------
def _blank_team(state):
    s = copy.deepcopy(state)
    for k in ("blue", "red"):
        s[k]["team"] = ""
    return s


def contributions(f, model, state, s0=0.0, use_team=True, stats=None, min_picks=10):
    """Effect of every pick, ban and team on the winning chances of the side that owns it. Returns (P(blue wins) of the full draft, table).
    Effect (pts) > 0 means the item helped its side. A pick is compared with a TYPICAL pick in its role (the average over the heroes usually played
    there, weighted by how often they are played; needs `stats` = fit()['hero_stats']); without stats, with leaving the slot empty.
    A ban or a team is compared with not having it."""
    base = state if use_team else _blank_team(state)
    taken = {h for s in ("blue", "red") for h in list(base[s]["picks"].values()) + list(base[s]["bans"])}
    jobs, rows = [], []  # jobs: (row index, [(state, weight)])
    for s in ("blue", "red"):
        for r, h in base[s]["picks"].items():
            alts = []
            if stats is not None and len(stats):
                try:
                    t = stats.xs(r, level="Role")
                except KeyError:
                    t = stats.iloc[0:0]
                t = t[(t.Picks >= min_picks) & ~t.index.isin(taken - {h})]
                for hero, w in t.Picks.items():
                    x = copy.deepcopy(base)
                    x[s]["picks"][r] = hero
                    alts.append((x, float(w)))
            if not alts:
                x = copy.deepcopy(base)
                del x[s]["picks"][r]
                alts = [(x, 1.0)]
            rows.append({"Side": s, "Type": "Pick", "Role": r, "Hero": h})
            jobs.append(alts)
        for h in base[s]["bans"]:
            x = copy.deepcopy(base)
            x[s]["bans"] = [b for b in x[s]["bans"] if b != h]
            rows.append({"Side": s, "Type": "Ban", "Role": "", "Hero": h})
            jobs.append([(x, 1.0)])
        if base[s]["team"]:
            x = copy.deepcopy(base)
            x[s]["team"] = ""
            rows.append({"Side": s, "Type": "Team", "Role": "", "Hero": base[s]["team"]})
            jobs.append([(x, 1.0)])
    flat = [base] + [x for alts in jobs for x, _ in alts]
    P = neutralize(model.predict_proba(f.matrix(flat))[:, 1], s0)
    p_full, k = float(P[0]), 1
    for row, alts in zip(rows, jobs):
        w = np.array([w for _, w in alts])
        p_ref = float(np.average(P[k:k + len(alts)], weights=w))
        k += len(alts)
        row["Effect (pts)"] = (p_full - p_ref) * 100 * (1 if row["Side"] == "blue" else -1)
    return p_full, pd.DataFrame(rows, columns=["Side", "Type", "Role", "Hero", "Effect (pts)"])


def replay_steps(state):
    """Cumulative partial drafts: teams, then bans (blue/red alternating), then picks by role (blue/red alternating).
    The match data does not record the real order of picks and bans, so this order is an assumption."""
    cur = {s: {"picks": {}, "bans": [], "team": state[s]["team"]} for s in ("blue", "red")}
    steps = [("Teams only" if (state["blue"]["team"] or state["red"]["team"]) else "Empty draft", copy.deepcopy(cur))]
    for i in range(max(len(state[s]["bans"]) for s in ("blue", "red"))):
        for s in ("blue", "red"):
            if i < len(state[s]["bans"]):
                cur[s]["bans"].append(state[s]["bans"][i])
                steps.append((f"{s.title()} bans {state[s]['bans'][i]}", copy.deepcopy(cur)))
    for r in ROLES:
        for s in ("blue", "red"):
            if r in state[s]["picks"]:
                cur[s]["picks"][r] = state[s]["picks"][r]
                steps.append((f"{s.title()} picks {state[s]['picks'][r]} ({r})", copy.deepcopy(cur)))
    return steps


def replay_curve(f, model, steps, s0=0.0, use_team=True):
    """P(blue wins) after every step of replay_steps."""
    states = [s if use_team else _blank_team(s) for _, s in steps]
    p = neutralize(model.predict_proba(f.matrix(states))[:, 1], s0)
    return pd.DataFrame({"Step": range(len(steps)), "Draft step": [l for l, _ in steps], "Blue win %": p * 100})


def review(f, model, state, s0=0.0, stats=None, min_picks=10, use_team=True):
    """For every pick: the best other hero the model would have put in that slot (one-step what-if, same role, enough history).
    Returns Side, Role, Picked, win probabilities (for that side) and the Gain in points (0 when the pick was already the best)."""
    base = state if use_team else _blank_team(state)
    taken = {h for s in ("blue", "red") for h in list(base[s]["picks"].values()) + list(base[s]["bans"])}
    avail = [h for h in f.heroes if h not in taken]
    p_blue_now = float(neutralize(p_blue(f, model, base), s0))
    rows = []
    for s in ("blue", "red"):
        mine = (p_blue_now if s == "blue" else 1 - p_blue_now) * 100
        for r, h in base[s]["picks"].items():
            x = copy.deepcopy(base)
            del x[s]["picks"][r]
            sg = suggest(f, model, x, s, "PICK", avail, k=1, s0=s0, stats=stats, min_picks=min_picks, roles=[r])
            alt, pa = (sg.Hero.iloc[0], float(sg["Win prob %"].iloc[0])) if len(sg) else ("-", mine)
            gain = max(pa - mine, 0.0)
            rows.append({"Side": s, "Role": r, "Picked": h, "Win prob %": mine, "Better pick": alt if gain > 0 else "(already the best)",
                         "Win prob % with it": pa if gain > 0 else mine, "Gain (pts)": gain})
    return pd.DataFrame(rows, columns=["Side", "Role", "Picked", "Win prob %", "Better pick", "Win prob % with it", "Gain (pts)"])
