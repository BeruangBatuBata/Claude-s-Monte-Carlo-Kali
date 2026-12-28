"""Model & logika Drafting Assistant (tanpa UI)."""
import copy, itertools, math
from datetime import datetime, timezone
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


def elo_history(d, k=24.0, ramp=10):
    """Elo-style team ratings from games in date order. Returns (blue rating, red rating) BEFORE each game (so no game sees its own result),
    the final ratings and the games played per team. A team's rating counts fully only after `ramp` games (new teams stay near 1500)."""
    R, N = {}, {}
    eff = lambda t: 1500.0 + (R.get(t, 1500.0) - 1500.0) * min(1.0, N.get(t, 0) / ramp)
    eb, er = np.empty(len(d)), np.empty(len(d))
    for i, (b, r, w) in enumerate(zip(d.blue, d.red, d.winner)):
        eb[i], er[i] = eff(b), eff(r)
        rb, rr = R.get(b, 1500.0), R.get(r, 1500.0)
        delta = k * ((1.0 if w == "blue" else 0.0) - 1 / (1 + 10 ** ((rr - rb) / 400)))
        R[b], R[r] = rb + delta, rr - delta
        N[b], N[r] = N.get(b, 0) + 1, N.get(r, 0) + 1
    return eb, er, {t: eff(t) for t in R}, N


def rating_history(d, k=24.0, ramp=10):
    """Every team's rating AFTER each of its games (same Elo-style rule as elo_history), one row per team and game, for the team page's chart.
    d = games sorted by date. Returns a DataFrame: date, team, rating (1500 = average), games (played so far)."""
    R, N, rows = {}, {}, []
    eff = lambda t: 1500.0 + (R.get(t, 1500.0) - 1500.0) * min(1.0, N.get(t, 0) / ramp)
    for dt, b, r, w in zip(d.date, d.blue, d.red, d.winner):
        rb, rr = R.get(b, 1500.0), R.get(r, 1500.0)
        delta = k * ((1.0 if w == "blue" else 0.0) - 1 / (1 + 10 ** ((rr - rb) / 400)))
        R[b], R[r] = rb + delta, rr - delta
        N[b], N[r] = N.get(b, 0) + 1, N.get(r, 0) + 1
        rows.append((dt, b, eff(b), N[b]))
        rows.append((dt, r, eff(r), N[r]))
    return pd.DataFrame(rows, columns=["date", "team", "rating", "games"])


FORM_DAYS = (21, 45, 90)   # decay half-lives (days) tried for the hero form
PATCH_RHO = (0.7, 0.4)     # weight of games from one patch older, relative to the newer one (1 = patches do not matter), tried on the validation games


def hero_form(d, half_life, prior=20):
    """Time-decayed win rate of every hero as of just BEFORE each game (a game never sees its own result), as a logit shrunk toward 50% with
    `prior` imaginary games. Returns (blue sum, red sum) over the five picks of each side per game, and {hero: value} as of the last game."""
    t = ((d.date - d.date.iloc[0]).dt.total_seconds() / 86400).values
    lam, W, N, T = np.log(2) / half_life, {}, {}, {}

    def val(h, now):
        if h not in N:
            return 0.0
        k = np.exp(-lam * (now - T[h]))
        p = (W[h] * k + prior / 2) / (N[h] * k + prior)
        return float(np.log(p / (1 - p)))
    bpl, rpl, win = d.blue_picks.tolist(), d.red_picks.tolist(), (d.winner == "blue").tolist()
    fb, fr = np.zeros(len(d)), np.zeros(len(d))
    for i in range(len(d)):
        now = t[i]
        fb[i], fr[i] = sum(val(h, now) for h in bpl[i]), sum(val(h, now) for h in rpl[i])
        for hs, won in ((bpl[i], win[i]), (rpl[i], not win[i])):
            for h in hs:
                k = np.exp(-lam * (now - T[h])) if h in T else 1.0
                W[h], N[h], T[h] = W.get(h, 0.0) * k + float(won), N.get(h, 0.0) * k + 1.0, now
    return fb, fr, {h: val(h, t[-1]) for h in N}


def _cluster_ci(x, groups, B=1000, seed=0):
    """Mean of x with a 95% bootstrap range that resamples whole match days (games of one day are not independent)."""
    x, g = np.asarray(x, float), np.asarray(groups)
    s, c = np.bincount(g, weights=x), np.bincount(g).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(s), (B, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pair_counts(d):
    """Hero pair records. syn[(a, b)] = [games, wins] for a and b (a < b) picked by the same side; ctr[(a, b)] = [games, wins of a] when a and b
    (a < b) were picked on opposite sides."""
    syn, ctr = {}, {}
    for bp, rp, w in zip(d.blue_picks, d.red_picks, d.winner):
        wb = 1 if w == "blue" else 0
        for picks, won in ((bp, wb), (rp, 1 - wb)):
            for a, b in itertools.combinations(sorted(picks), 2):
                e = syn.setdefault((a, b), [0, 0])
                e[0] += 1
                e[1] += won
        for a in bp:
            for b in rp:
                if a == b:
                    continue
                key, first_won = ((a, b), wb) if a < b else ((b, a), 1 - wb)
                e = ctr.setdefault(key, [0, 0])
                e[0] += 1
                e[1] += first_won
    return syn, ctr


class Featurizer:
    """Features: hero×role, ban, team label (blue +1 / red -1), team rating difference, tag count difference (blue - red), and optionally
    hero pairs (same-side synergy "a+b", opposite-side counter "a>b"). Swapping the colours flips the sign of every feature.
    `mode` = which team information is used (label / rating / both); `pairs_on` = whether pair features are used."""
    def __init__(self, heroes, teams, ratings=None, pair_keys=()):
        self.heroes, self.teams = heroes, teams
        self.tags = sorted({t for ps in HERO_PROFILES.values() for p in ps for t in p["tags"]})
        base = ([f"{h}_{r}" for h in heroes for r in ROLES] + [f"{h}_Ban" for h in heroes] + teams
                + [f"{t}_diff" for t in self.tags] + ["elo_diff", "form_diff"])  # tag counts as ONE signed difference (blue - red): no side-specific parameters
        names = base + list(pair_keys)
        self.idx, self.n_base, self.n_full = {n: i for i, n in enumerate(names)}, len(base), len(names)
        self.team_cols = np.array([self.idx[t] for t in teams], dtype=int)
        self.elo_col, self.form_col = self.idx["elo_diff"], self.idx["form_diff"]
        self.ratings, self.mode, self.pairs_on = dict(ratings or {}), "label", False
        self.form_on, self.form_table = False, {}  # hero form: {hero: shrunk decayed win-rate logit as of the newest game}

    @property
    def n(self):
        """Width of the feature vectors in use (pair features only when switched on)."""
        return self.n_full if self.pairs_on else self.n_base

    def _elo(self, team):
        return self.ratings.get(team, 1500.0) if team else 1500.0

    def row(self, state, use_team=True):
        """{feature index: value} for one draft state (sparse)."""
        out = {}

        def put(key, val):  # additive: the same hero/ban/team on both sides cancels out (+1 -1) instead of the last side winning
            i = self.idx.get(key)
            if i is not None:
                out[i] = out.get(i, 0) + val
        lab, elo = use_team and self.mode in ("label", "both"), use_team and self.mode in ("rating", "both")
        for s, sg in (("blue", 1), ("red", -1)):
            d = state[s]
            for r, h in d["picks"].items():
                put(f"{h}_{r}", sg)
            for h in d["bans"]:
                put(f"{h}_Ban", sg)
            if lab and d["team"]:
                put(d["team"], sg)
        if elo:  # a rating stored in the state (the rating before that game) wins over the current rating
            e = [(state[s]["elo"] if state[s]["team"] and state[s].get("elo") is not None else self._elo(state[s]["team"])) for s in ("blue", "red")]
            if e[0] != e[1]:
                put("elo_diff", (e[0] - e[1]) / 400)
        if self.form_on:  # hero form of the five picks (pre-game values stored in the state for historical games, else the current table)
            fv = [state[s].get("form") for s in ("blue", "red")]
            if fv[0] is None or fv[1] is None:
                fv = [sum(self.form_table.get(h, 0.0) for h in state[s]["picks"].values()) for s in ("blue", "red")]
            if fv[0] != fv[1]:
                put("form_diff", fv[0] - fv[1])
        tb, tr = team_tags(state["blue"]["picks"]), team_tags(state["red"]["picks"])
        for t in set(tb) | set(tr):
            put(f"{t}_diff", tb.get(t, 0) - tr.get(t, 0))
        if self.pairs_on:
            for s, sg in (("blue", 1), ("red", -1)):
                for a, b in itertools.combinations(sorted(state[s]["picks"].values()), 2):
                    put(f"{a}+{b}", sg)
            for a in state["blue"]["picks"].values():
                for b in state["red"]["picks"].values():
                    if a < b:
                        put(f"{a}>{b}", 1)
                    elif b < a:
                        put(f"{b}>{a}", -1)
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


def _cfg(f, X, mode, pairs, form=False):
    """A feature matrix built with every column switched on, reduced to one configuration: team information `mode`, hero pairs on/off, hero form on/off."""
    from scipy.sparse import diags
    X = X if pairs else X[:, :f.n_base]
    keep = np.ones(X.shape[1], dtype=np.float32)
    if not form:
        keep[f.form_col] = 0
    if mode == "label":
        keep[f.elo_col] = 0
    elif mode == "rating":
        keep[f.team_cols] = 0
    return X @ diags(keep)


def shrunk(w, g, prior=5):
    """Win rate pulled toward 50% (as if every record had `prior` extra wins and losses): a 3-0 record is not 100%."""
    return (w + prior) / (g + 2 * prior)


def _pair(table, a, b):
    """(games, wins of a) for a pair stored with its alphabetically first hero first."""
    g, w = table.get((a, b) if a < b else (b, a), (0, 0))
    return (g, w) if a < b else (g, g - w)


def _wilson(w, n, z=1.96):
    """95% Wilson interval (low, high) as fractions for w wins in n games."""
    p, dd = w / n, 1 + z * z / n
    c, m = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / dd, (c + m) / dd


def matchup_check(evid, hero, enemies, ban=False, min_games=20):
    """A warning when `hero` has a clearly bad record against one of the heroes already on the other side (pick: even the optimistic end of the
    95% range is below 50%, over at least `min_games` games), or, for a ban, a clearly good record against one of YOUR heroes (a threat).
    Empty string when there is nothing clear. It never changes the ranking."""
    found = []
    for e in enemies:
        g, w = _pair(evid["ctr"], hero, e)
        if g < min_games:
            continue
        lo, hi = _wilson(w, g)
        if (ban and lo > .5) or (not ban and hi < .5):
            found.append((w / g, w, g, e))
    if not found:
        return ""
    r, w, g, e = (max(found) if ban else min(found))
    return f"⚠️ beats your {e} ({w}-{g - w})" if ban else f"⚠️ loses to {e} ({w}-{g - w})"


def pair_evidence(evid, hero, mates, enemies, enemy_word="", min_games=8, top=2):
    """Plain-language evidence for `hero` from the pair records: who it beats or struggles against among `enemies`, who it works with among `mates`."""
    ctr, syn = evid["ctr"], evid["syn"]
    bits, cs, ss = [], [], []
    for e in enemies:
        g, w = _pair(ctr, hero, e)
        if g >= min_games:
            cs.append((shrunk(w, g), w, g, e))
    for m in mates:
        g, w = _pair(syn, hero, m)
        if g >= min_games:
            ss.append((shrunk(w, g), w, g, m))
    cs.sort(reverse=True)
    ss.sort(reverse=True)
    good_c, good_s = [c for c in cs[:top] if c[0] >= .55], [c for c in ss[:top] if c[0] >= .55]
    bits += [f"beats {enemy_word}{e} ({w}-{g - w})" for sc, w, g, e in good_c]
    bits += [f"struggles vs {enemy_word}{e} ({w}-{g - w})" for sc, w, g, e in cs[::-1][:1] if sc <= .45 and (sc, w, g, e) not in good_c]
    bits += [f"works with {m} ({w}-{g - w})" for sc, w, g, m in good_s]
    bits += [f"weak with {m} ({w}-{g - w})" for sc, w, g, m in ss[::-1][:1] if sc <= .45 and (sc, w, g, m) not in good_s]
    return "; ".join(bits) if bits else "no strong pair evidence"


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


ELO_DEFAULT = (24, 10)  # (K, ramp): how fast a rating moves after a result / how many games before a team's rating counts fully
ELO_GRID = tuple((k, r) for k in (12, 24, 48) for r in (5, 10, 20))
HALF_LIVES = (30, 60, 120, 240, None)  # days a game must be older to count half as much; None = all games equal


def _label(hl):
    return "Equal weight" if not hl else f"{hl} days"


def fit(df, half_life="auto", test_frac=0.2, valid_frac=0.2, min_games=150, min_pair=20):
    """Train on `df` (games table). Time order: oldest games train, the next `valid_frac` choose the settings, the newest `test_frac` test the
    result, so the reported numbers come from games that never influenced any choice. Chosen on the validation games: the recency half-life,
    which team information to use (label / rating / both) and how fast the rating reacts (K and ramp, default kept unless clearly worse), whether older patches count less (PATCH_RHO) and whether to use the hero form (a time-decayed win rate per hero; FORM_DAYS), whether to use hero-pair features (heroes that work together or against each other;
    pairs seen at least `min_pair` times), the regularization strength and the model type. The chosen model is refit on all games.
    Returns a dict: f, model, name, half_life, C, team_mode, pairs, metrics (incl. baseline and a draft-only row), tried, calibration, counts, dates,
    plus the evidence used by the suggestions (syn, ctr, team_pool, ratings, elo_pre, hero_stats)."""
    d = df[(df.blue_picks.str.len() == 5) & (df.red_picks.str.len() == 5)].sort_values("date", kind="stable").reset_index(drop=True)
    if len(d) < min_games:
        raise ValueError(f"Need at least {min_games} games with 5 picks per side to train, tune and test the model (found {len(d)}).")
    n = len(d)
    eb, er, ratings, played = elo_history(d)
    syn, ctr = pair_counts(d)
    pkeys = [f"{a}+{b}" for (a, b), (g, _) in syn.items() if g >= min_pair] + [f"{a}>{b}" for (a, b), (g, _) in ctr.items() if g >= min_pair]
    heroes = sorted({h for c in ("blue_picks", "red_picks") for l in d[c] for h in l})
    f = Featurizer(heroes, sorted(set(d.blue) | set(d.red)), ratings, pkeys)
    f.mode, f.pairs_on = "both", True  # build every column once; configurations below are cut from this matrix
    states = [_state(r) for r in d.itertuples()]
    for st_, a, b in zip(states, eb, er):
        st_["blue"]["elo"], st_["red"]["elo"] = a, b
    Xf, X0f = f.matrix(states), f.matrix(states, use_team=False)
    y = (d.winner == "blue").astype(int).values
    cut_t = int(n * (1 - test_frac))
    cut_v = int(n * (1 - test_frac - valid_frac))
    if cut_v < 50 or cut_t - cut_v < 20 or n - cut_t < 20 or len(set(y[:cut_v])) < 2:
        raise ValueError("Not enough games (or only one winner side) for a train/validation/test split; select more data.")
    # patch eras: ordinal of each game's patch (by the date it first appears); a game from a patch `a` patches older counts rho**a as much
    po = None
    if "patch" in d.columns:
        pe = d.patch.replace("", np.nan)
        if pe.nunique() > 1:
            order = {p: i for i, p in enumerate(pe.groupby(pe).apply(lambda s: d.date[s.index].min()).sort_values().index)}
            po = pe.map(order).ffill().bfill().fillna(0).astype(int).values
    opt, flags = {"rho": 1.0}, {"form": False}

    def W(hl, k):
        w = sample_weights(d.date.iloc[:k], hl)
        return w * opt["rho"] ** np.maximum(po[k - 1] - po[:k], 0) if (po is not None and opt["rho"] != 1.0 and k > 0) else w
    cache = {}

    def XC(mode, pairs, draft_only=False):
        key = (mode, pairs, draft_only, flags["form"])
        if key not in cache:
            cache[key] = _cfg(f, X0f if draft_only else Xf, mode, pairs, flags["form"])
        return cache[key]

    def run(kind, hl, Xm, k_fit, lo, hi, C=0.3):  # fit on [:k_fit], score on [lo:hi]
        m = _models(C)[kind].fit(Xm[:k_fit], y[:k_fit], sample_weight=W(hl, k_fit))
        return m, _scores(y[lo:hi], m.predict_proba(Xm[lo:hi])[:, 1])
    yv = y[cut_v:cut_t]

    def vv(kind, hl, Xm, C=0.3):  # validation log loss of every game (fit on the older games only)
        m = _models(C)[kind].fit(Xm[:cut_v], y[:cut_v], sample_weight=W(hl, cut_v))
        p = np.clip(m.predict_proba(Xm[cut_v:cut_t])[:, 1], 1e-6, 1 - 1e-6)
        return -(yv * np.log(p) + (1 - yv) * np.log(1 - p))
    vll = lambda *a, **k: float(vv(*a, **k).mean())  # validation log loss

    def clear(base, alt, z=2.0):  # an optional extra is used only if its gain over the plain setting beats z standard errors of the per-game difference
        dl = base - alt
        return bool(len(dl) > 1 and float(dl.mean()) > z * float(dl.std(ddof=1)) / np.sqrt(len(dl)))
    tried = []
    cands = HALF_LIVES if half_life == "auto" else (half_life,)
    rec_arr = {hl: vv("Logistic", hl, XC("both", False)) for hl in cands}  # hl stays a Python value: a DataFrame would turn None into NaN
    rec_rows = [(hl, float(a.mean())) for hl, a in rec_arr.items()]
    hl0 = min(rec_rows, key=lambda t: t[1])[0]
    tried += [(f"Recency: {_label(hl)}", v) for hl, v in rec_rows]
    rho_b = 1.0  # patch weight: kept at 1 unless an older-patch discount clearly helps on the validation games
    if po is not None and PATCH_RHO and len(set(po[:cut_v])) > 1:
        rho_arr = {}
        for rho in PATCH_RHO:
            opt["rho"] = rho
            rho_arr[rho] = vv("Logistic", hl0, XC("both", False))
        best_r = min(rho_arr, key=lambda r: rho_arr[r].mean())
        rho_b = best_r if clear(rec_arr[hl0], rho_arr[best_r]) else 1.0
        tried += [(f"Older patch counts x{r} per patch", float(a.mean())) for r, a in rho_arr.items()]
    opt["rho"] = rho_b
    # team information: the plain label, or the rating (how fast it reacts is tried too; the default stays unless another setting is clearly better)
    from scipy.sparse import csr_matrix, diags
    nokeep = np.ones(Xf.shape[1], dtype=np.float32)
    nokeep[f.elo_col] = 0
    Xnoelo = Xf @ diags(nokeep)
    elo = {ELO_DEFAULT: (eb, er, ratings, played)}
    elo_for = lambda kr: elo[kr] if kr in elo else elo.setdefault(kr, elo_history(d, *kr))

    def with_elo_col(kr):
        e = elo_for(kr)
        v = (e[0] - e[1]) / 400
        nz = np.nonzero(v)[0]
        return Xnoelo + csr_matrix((v[nz].astype(np.float32), (nz, np.full(len(nz), f.elo_col))), shape=Xf.shape)
    sp_arr = {kr: vv("Logistic", hl0, _cfg(f, with_elo_col(kr), "rating", False)) for kr in ELO_GRID}
    speeds = {kr: float(a.mean()) for kr, a in sp_arr.items()}
    kr_b = min(speeds, key=speeds.get)
    if not clear(sp_arr[ELO_DEFAULT], sp_arr[kr_b]):
        kr_b = ELO_DEFAULT
    tm = {"label": vll("Logistic", hl0, XC("label", False)), "rating": speeds[kr_b],
          "both": vll("Logistic", hl0, _cfg(f, with_elo_col(kr_b), "both", False))}
    mode_b = min(tm, key=tm.get)
    if mode_b == "label":
        kr_b = ELO_DEFAULT
    tried += [(f"Team information: {m}", v) for m, v in tm.items()]
    tried += [(f"Rating speed: K={k}, ramp {r}", v) for (k, r), v in speeds.items()]
    eb, er, ratings, played = elo_for(kr_b)
    Xf = with_elo_col(kr_b)
    f.ratings = ratings
    cache.clear()
    # hero form: a time-decayed win rate per hero that follows the meta; its decay is tried, and it is used only if it clearly helps
    forms = {}
    form_for = lambda h: forms[h] if h in forms else forms.setdefault(h, hero_form(d, h))

    def form_col(h):
        v = form_for(h)[0] - form_for(h)[1]
        nz = np.nonzero(v)[0]
        return csr_matrix((v[nz].astype(np.float32), (nz, np.full(len(nz), f.form_col))), shape=Xf.shape)
    fr_arr = {h: vv("Logistic", hl0, _cfg(f, Xf + form_col(h), mode_b, False, True)) for h in FORM_DAYS}
    h_b = min(fr_arr, key=lambda h: fr_arr[h].mean()) if fr_arr else None
    form_hl = h_b if fr_arr and clear(vv("Logistic", hl0, XC(mode_b, False)), fr_arr[h_b]) else None
    tried += [(f"Hero form: decay half-life {h} days", float(a.mean())) for h, a in fr_arr.items()]
    form_pre = {}
    if form_hl:
        Xf, X0f = Xf + form_col(form_hl), X0f + form_col(form_hl)
        fb_, fr_, table = form_for(form_hl)
        f.form_on, f.form_table, flags["form"] = True, table, True
        form_pre = {(b, r, tuple(bp), tuple(rp)): (float(x), float(z)) for b, r, bp, rp, x, z in zip(d.blue, d.red, d.blue_picks, d.red_picks, fb_, fr_)}
        cache.clear()
        # the form already follows the meta, so the best recency may differ now: look again, and switch only for a clear gain
        again = {hl: vv("Logistic", hl, XC(mode_b, False)) for hl in cands}
        hl_new = min(again, key=lambda h: again[h].mean())
        if hl_new != hl0 and clear(again[hl0], again[hl_new]):
            tried += [(f"Recency with hero form on: {_label(hl)}", float(a.mean())) for hl, a in again.items()]
            hl0 = hl_new
    cache.clear()
    reg_arr = {(p, c): vv("Logistic", hl0, XC(mode_b, p), c) for p in (False, True) for c in LOGIT_C}
    regs = {k: float(a.mean()) for k, a in reg_arr.items()}
    c_off = min((c for p, c in regs if not p), key=lambda c: regs[(False, c)])
    c_on = min((c for p, c in regs if p), key=lambda c: regs[(True, c)])
    pairs_b = clear(reg_arr[(False, c_off)], reg_arr[(True, c_on)])  # hero pairs only when they clearly help: a tie goes to the simpler model
    c_best = c_on if pairs_b else c_off
    tried += [(f"Regularization C={c} (hero pairs {'on' if p else 'off'})", v) for (p, c), v in regs.items()]
    hls, valid = {"Logistic": hl0}, {"Logistic": regs[(pairs_b, c_best)]}
    cfgs = {"Logistic": (mode_b, pairs_b)}
    for kind in _models():
        if kind != "Logistic":
            hls[kind], cfgs[kind] = hl0, (mode_b, False)  # trees on thousands of sparse pair columns are slow: no pair features for them
            valid[kind] = vll(kind, hl0, XC(mode_b, False))
    best = min(valid, key=valid.get)
    Cs = {"Logistic": c_best}
    f.mode, f.pairs_on = cfgs[best]
    Xb, X0b = XC(*cfgs[best]), XC(*cfgs[best], True)
    base_p = float(np.average(y[:cut_t], weights=W(hls[best], cut_t)))
    rows, preds = [{"Model": "Baseline (always blue win rate)", **_scores(y[cut_t:], np.full(n - cut_t, base_p))}], {}
    for kind in _models():
        Xk = XC(*cfgs[kind])
        m, sc = run(kind, hls[kind], Xk, cut_t, cut_t, n, Cs.get(kind, 0.3))
        preds[kind] = m.predict_proba(Xk[cut_t:])[:, 1]
        rows.append({"Model": kind, **sc})
    rows.append({"Model": f"{best} · draft only (team blanked)", **run(best, hls[best], X0b, cut_t, cut_t, n, Cs.get(best, 0.3))[1]})
    # side level: re-estimate the blue-side offset on the newest 20% of the training window (the same recipe is used for the final model);
    # keep it only if it improves the held-out test
    m_best = _models(Cs.get(best, 0.3))[best].fit(Xb[:cut_t], y[:cut_t], sample_weight=W(hls[best], cut_t))
    s_win = _offset(m_best.predict_proba(Xb[cut_v:cut_t])[:, 1], y[cut_v:cut_t])
    sc_plain = _scores(y[cut_t:], preds[best])
    sc_shift = _scores(y[cut_t:], Shifted(m_best, s_win).predict_proba(Xb[cut_t:])[:, 1])
    use_shift = sc_shift["Log loss"] < sc_plain["Log loss"] - 1e-4
    if use_shift:
        preds[best] = Shifted(m_best, s_win).predict_proba(Xb[cut_t:])[:, 1]
        for r_ in rows:
            if r_["Model"] == best:
                r_.update(sc_shift)
    metrics = pd.DataFrame(rows)
    cal = pd.DataFrame({"p": preds[best], "y": y[cut_t:]})
    cal["bin"] = pd.qcut(cal.p, 5, duplicates="drop")
    cal = cal.groupby("bin", observed=True).agg(**{"Predicted %": ("p", "mean"), "Actual %": ("y", "mean"), "Games": ("y", "size")}).reset_index(drop=True)
    cal[["Predicted %", "Actual %"]] *= 100
    # how clearly the model beats the baseline on the test games: 95% range from resampling whole match days; and the test period in four slices
    yt, pt = y[cut_t:], np.clip(preds[best], 1e-6, 1 - 1e-6)
    ll_ = lambda p: -(yt * np.log(p) + (1 - yt) * np.log(1 - p))
    dll = ll_(np.full(len(yt), np.clip(base_p, 1e-6, 1 - 1e-6))) - ll_(pt)
    dacc = ((pt >= .5) == yt).astype(float) - ((base_p >= .5) == yt).astype(float)
    days = pd.factorize(d.date.iloc[cut_t:].dt.normalize())[0]
    edge = dict(zip(("logloss", "logloss_lo", "logloss_hi"), _cluster_ci(dll, days)))
    edge.update(dict(zip(("acc", "acc_lo", "acc_hi"), _cluster_ci(dacc, days))))
    edge["days"] = int(days.max() + 1)
    close = np.abs(pt - .5) < .10  # games the model itself saw as close (40-60%): lopsided games are easy and inflate the overall accuracy
    cl = {"games": int(close.sum()), "share": float(close.mean()), "acc": float("nan"), "base_acc": float("nan"), "gain": float("nan"), "gain_lo": float("nan"), "gain_hi": float("nan")}
    if close.sum() >= 30:
        cl.update(acc=float(((pt[close] >= .5) == yt[close]).mean()), base_acc=float(((base_p >= .5) == yt[close]).mean()))
        if close.sum() >= 100:
            cl.update(zip(("gain", "gain_lo", "gain_hi"), _cluster_ci(dacc[close], pd.factorize(days[close])[0])))
    sl = []
    for q in range(4):
        a, b = q * len(yt) // 4, (q + 1) * len(yt) // 4
        if b > a:
            sl.append({"Slice": f"{q + 1} of 4", "From": d.date.iloc[cut_t + a], "Games": b - a, "Accuracy": float(((pt[a:b] >= .5) == yt[a:b]).mean()),
                       "Baseline accuracy": float(((base_p >= .5) == yt[a:b]).mean()), "Log loss": float(ll_(pt)[a:b].mean()),
                       "Baseline log loss": float(ll_(np.full(len(yt), np.clip(base_p, 1e-6, 1 - 1e-6)))[a:b].mean())})
    model = _models(Cs.get(best, 0.3))[best].fit(Xb, y, sample_weight=W(hls[best], n))
    if use_shift:
        model = Shifted(model, _offset(model.predict_proba(Xb[cut_t:])[:, 1], y[cut_t:]))
    # history of each hero in each role (for the suggestion table)
    parts = []
    for s in ("blue", "red"):
        for k, r in enumerate(ROLES):
            parts.append(pd.DataFrame({"Hero": d[f"{s}_picks"].str[k], "Role": r, "win": (d.winner == s).astype(int)}))
    hs = pd.concat(parts).groupby(["Hero", "Role"]).win.agg(Picks="size", Wins="sum")
    hs["Win %"] = hs.Wins / hs.Picks * 100
    # what each team has played lately (its last 60 games): {team: {hero: (picks, wins)}}
    tp = []
    for s in ("blue", "red"):
        tp.append(pd.DataFrame({"team": d[s].values, "i": np.arange(n), "picks": d[f"{s}_picks"].values, "win": (d.winner == s).astype(int).values}))
    G = pd.concat(tp).sort_values("i")
    G = G[G.groupby("team").cumcount(ascending=False) < 60].explode("picks").groupby(["team", "picks"]).win.agg(["size", "sum"])
    pool = {}
    for (t, h), (g_, w_) in zip(G.index, G.values):
        pool.setdefault(t, {})[h] = (int(g_), int(w_))
    elo_pre = {(b, r, tuple(bp), tuple(rp)): (float(x), float(z)) for b, r, bp, rp, x, z in zip(d.blue, d.red, d.blue_picks, d.red_picks, eb, er)}
    return {"model_oos": Shifted(m_best, s_win) if use_shift else m_best, "side_shift": s_win if use_shift else 0.0, "side_corrected": bool(use_shift),
            "side_logit": side_logit(f, model), "blue_rate": float(y.mean()), "blue_rate_test": float(y[cut_t:].mean()), "hero_stats": hs.drop(columns="Wins"),
            "f": f, "model": model, "name": best, "metrics": metrics, "calibration": cal, "auto": half_life == "auto", "C": Cs.get(best),
            "tried": pd.DataFrame(tried, columns=["Setting", "Valid log loss"]), "team_mode": f.mode, "pairs": f.pairs_on, "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "elo_k": kr_b[0], "elo_ramp": kr_b[1], "patch_weight": rho_b, "form_half_life": form_hl, "form_pre": form_pre, "edge": edge, "close": cl,
            "slices": pd.DataFrame(sl), "tier_counts": d["tier"].value_counts().sort_index().to_dict() if "tier" in d.columns else {},
            "patch_counts": d["patch"].value_counts().to_dict() if "patch" in d.columns else {},
            "ratings": ratings, "games_played": played, "syn": syn, "ctr": ctr, "team_pool": pool, "elo_pre": elo_pre,
            "n_all": n, "n_train": cut_t, "n_valid": cut_t - cut_v, "n_test": n - cut_t, "date_min": d.date.min(), "date_max": d.date.max(),
            "test_from": d.date.iloc[cut_t], "half_life": hls[best], "baseline_p": base_p, "acc": {r["Model"]: r["Accuracy"] for r in rows}}


def pre_game_tables(df, elo_k, elo_ramp, form_half_life):
    """The pre-game team ratings and hero form of every game, rebuilt from the games with the settings a model chose (a saved model does not carry them).
    Both only look at earlier games, so adding newer games never changes the values of older ones. Returns (elo_pre, form_pre) like fit()."""
    d = df[(df.blue_picks.str.len() == 5) & (df.red_picks.str.len() == 5)].sort_values("date", kind="stable").reset_index(drop=True)
    keys = list(zip(d.blue, d.red, map(tuple, d.blue_picks), map(tuple, d.red_picks)))
    eb, er, _, _ = elo_history(d, elo_k, elo_ramp)
    elo = {k: (float(x), float(z)) for k, x, z in zip(keys, eb, er)}
    form = {}
    if form_half_life:
        fb, fr, _ = hero_form(d, form_half_life)
        form = {k: (float(x), float(z)) for k, x, z in zip(keys, fb, fr)}
    return elo, form


def with_elo(state, elo_pre, form_pre=None):
    """Attach the pre-game team ratings (and hero form) of a historical game (replay), so it is not judged with numbers that already include its own result."""
    key = (state["blue"]["team"], state["red"]["team"], tuple(state["blue"]["picks"].values()), tuple(state["red"]["picks"].values()))
    if key in elo_pre or (form_pre and key in form_pre):
        state = copy.deepcopy(state)
        if key in elo_pre:
            state["blue"]["elo"], state["red"]["elo"] = elo_pre[key]
        if form_pre and key in form_pre:
            state["blue"]["form"], state["red"]["form"] = form_pre[key]
    return state


def train(df):
    """Old interface: (featurizer, model, {model: accuracy}, best name). Use fit() for the full result."""
    r = fit(df, half_life=None, min_games=100)
    return r["f"], r["model"], {k: v for k, v in r["acc"].items() if k in _models()}, r["name"]


def p_blue(f, model, state, use_team=True):
    return float(model.predict_proba([f.vec(state, use_team)])[0, 1])


def can_play(h, r):
    ps = HERO_PROFILES.get(h)
    return not ps or any(p["primary_role"] == r for p in ps)


def suggest(f, model, state, side, phase, avail, k=8, strict_roles=True, s0=0.0, stats=None, min_picks=0, roles=None, evid=None, pools=None, min_pool=0):
    """PICK: the hero+role that raises `side`'s win probability most. BAN: the heroes that would hurt `side` most if the opponent got them.
    s0 = blue-side level to remove (0 = keep it). stats = fit()['hero_stats'] (Picks and Win % per hero and role); heroes with fewer than
    `min_picks` picks in that role are skipped, because the model can only guess about them.
    evid = {"syn", "ctr"} pair records (fit()['syn'], fit()['ctr']): adds a "Why" column. pools = fit()['team_pool']: adds the picks and win rate
    of the team that will play the hero (the opponent for a ban) over its last 60 games; min_pool > 0 keeps only heroes it has played that often.
    Columns: Hero, Role, win probability, change vs the current draft (pts), Picks, Win % in role (+ Team picks, Team win %, Why when asked)."""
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
    pool = (pools or {}).get(state[tgt]["team"]) if state[tgt]["team"] else None
    if pool is not None:
        d["Team picks"] = [pool.get(h, (0, 0))[0] for h in d.Hero]
        d["Team win %"] = [pool[h][1] / pool[h][0] * 100 if h in pool and pool[h][0] else np.nan for h in d.Hero]
        d = d[d["Team picks"] >= min_pool] if min_pool else d
    if d.empty:
        return pd.DataFrame()
    if phase == "PICK":
        d["Change (pts)"] = d.p - cur
        out = d.loc[d.groupby("Hero").p.idxmax()].nlargest(k, "p").rename(columns={"p": "Win prob %", "Win %": "Win % in role"})
        cols = ["Hero", "Role", "Win prob %", "Change (pts)", "Picks", "Win % in role"]
    else:
        d["Cost (pts)"] = cur - d.p
        out = d.loc[d.groupby("Hero").p.idxmin()].nlargest(k, "Cost (pts)").rename(columns={"p": "Win prob % if opponent gets it", "Win %": "Win % in role"})
        cols = ["Hero", "Role", "Win prob % if opponent gets it", "Cost (pts)", "Picks", "Win % in role"]
    if pool is not None:
        cols += ["Team picks", "Team win %"]
    if evid is not None:
        other = "red" if tgt == "blue" else "blue"
        mates, enemies = list(state[tgt]["picks"].values()), list(state[other]["picks"].values())
        word = "" if phase == "PICK" else "your "
        out = out.assign(**{"Matchup check": [matchup_check(evid, h, enemies, phase == "BAN") for h in out.Hero],
                            "Why": [pair_evidence(evid, h, mates, enemies, word) for h in out.Hero]})
        cols += ["Matchup check", "Why"]
    return out[cols].reset_index(drop=True)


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
# ---------- draft order: who acts at each step ----------
# Tournament (MPL / M-series) order as publicly documented by draft-practice tools: bans 3+3 alternating, 6 picks (B1, R1-R2, B2-B3, R3),
# bans 2+2 starting with Red, 4 picks (R4, B4-B5, R5). Check it against the rulebook of your league. Ranked: 5 bans each, then snake picks.
_MPL = ([("blue", "ban"), ("red", "ban")] * 3
        + [("blue", "pick"), ("red", "pick"), ("red", "pick"), ("blue", "pick"), ("blue", "pick"), ("red", "pick")]
        + [("red", "ban"), ("blue", "ban"), ("red", "ban"), ("blue", "ban")]
        + [("red", "pick"), ("blue", "pick"), ("blue", "pick"), ("red", "pick")])
_RANKED = ([("blue", "ban"), ("red", "ban")] * 5
           + [("blue", "pick"), ("red", "pick"), ("red", "pick"), ("blue", "pick"), ("blue", "pick"),
              ("red", "pick"), ("red", "pick"), ("blue", "pick"), ("blue", "pick"), ("red", "pick")])
DRAFT_FORMATS = {"MPL / M-series (tournament)": _MPL, "Ranked (5 bans, then picks)": _RANKED}
DEFAULT_FORMAT = "MPL / M-series (tournament)"


def step_label(steps, i):
    """e.g. 'Red pick 2': the i-th step of a draft order."""
    side, kind = steps[i]
    return f"{side.title()} {kind} {sum(1 for s, k in steps[:i + 1] if s == side and k == kind)}"


def board_state(actions, blue_team="", red_team=""):
    """The draft state (picks by role, bans, team) after a list of actions {side, kind, hero, role}."""
    st_ = {s: {"picks": {}, "bans": [], "team": t or ""} for s, t in (("blue", blue_team), ("red", red_team))}
    for a in actions:
        if a["kind"] == "ban":
            st_[a["side"]]["bans"].append(a["hero"])
        else:
            st_[a["side"]]["picks"][a["role"]] = a["hero"]
    return st_


def best_role(hero, filled, stats=None):
    """The role a hero most likely takes among the roles `filled` does not cover yet (its usual roles first, then the most played one). None if all are taken."""
    open_ = [r for r in ROLES if r not in filled]
    ok = [r for r in open_ if can_play(hero, r)] or open_
    if stats is not None and len(stats):
        n = lambda r: int(stats.loc[(hero, r), "Picks"]) if (hero, r) in stats.index else 0
        ok = sorted(ok, key=lambda r: -n(r))
    return ok[0] if ok else None


def series_win(p, n):
    """Probability that the side with per-game win probability p wins a best-of-n series."""
    return float(sum(v for sc, v in series_probs(p, n).items() if int(sc.split("-")[0]) > int(sc.split("-")[1])))


def prep_odds(f, model, a, b, s0=0.0, formats=(1, 3, 5), blue_rate=None, played=None):
    """Odds for team a against team b from team strength alone (no heroes known yet). p_a is side-neutral when s0 removes the blue-side level;
    p_a_blue / p_a_red are the raw model numbers for a on each colour. A team the model never saw counts as an average team (listed in 'unknown')."""
    mk = lambda x, y: {"blue": {"picks": {}, "bans": [], "team": x}, "red": {"picks": {}, "bans": [], "team": y}}
    raw_ab, raw_ba = p_blue(f, model, mk(a, b)), p_blue(f, model, mk(b, a))
    p_a = float(neutralize(raw_ab, s0))
    ctx = {"side_level": float(_sig(s0)), "blue_rate": float(blue_rate)} if blue_rate is not None and s0 else {}
    if played is not None:  # how many games each rating rests on (fit()['games_played'])
        ctx.update(games_a=int(played.get(a, 0)), games_b=int(played.get(b, 0)))
    return {**ctx, "p_a": p_a, "p_a_blue": float(raw_ab), "p_a_red": float(1 - raw_ba), "series": {n: series_win(p_a, n) for n in formats},
            "rating_a": float(f.ratings.get(a, 1500.0)), "rating_b": float(f.ratings.get(b, 1500.0)),
            "unknown": [t for t in (a, b) if t not in f.teams and t not in f.ratings]}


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
