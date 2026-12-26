"""Saving and loading the trained Drafting Assistant model, and keeping a fresh one ready in memory.

Why: training takes a while and an app that has been asleep starts with an empty memory. A small saved model (models/draft_model.pkl.gz, made by
train_model.py and the daily workflow) is loaded in a blink; if newer data exists the app keeps showing it and retrains in a background thread
(stale-while-revalidate), so no visit has to wait. No Streamlit in here: the page decides how to show things.

A saved model is used only if it matches the running code, the hero profiles and the library versions; otherwise it is ignored (and the app trains as before).
Only load files from your own repository: they are pickles."""
import glob, gzip, hashlib, json, os, pickle, threading
from collections import OrderedDict
from datetime import datetime, timezone

from hero_sync import _SKIP  # which files in data/ are tournament snapshots

FORMAT = 1
HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "models", "draft_model.pkl.gz")
DROP = ("elo_pre", "form_pre")  # large and recomputable from the games (draft.pre_game_tables): not saved


def _sha(b):
    return hashlib.sha1(b).hexdigest()[:16]


def data_signature(data_dir="data"):
    """Identifies the saved tournament data by file names and sizes (not modification times: they change with every checkout)."""
    items = sorted((os.path.basename(f), os.path.getsize(f)) for f in glob.glob(os.path.join(data_dir, "*.json")) if not os.path.basename(f).startswith(_SKIP))
    return _sha(json.dumps(items).encode())


def code_hash():
    """Hash of draft.py: a model made by other code (different features) must not be used."""
    try:
        with open(os.path.join(HERE, "draft.py"), "rb") as fh:
            return _sha(fh.read())
    except OSError:
        return "unknown"


def profile_hash(profiles):
    """Hash of the hero profiles (tags and roles): the model's composition features depend on them."""
    return _sha(json.dumps(profiles, sort_keys=True, default=str).encode())


def lib_versions():
    out = {}
    for name in ("numpy", "scipy", "pandas", "sklearn", "xgboost"):
        try:
            out[name] = ".".join(__import__(name).__version__.split(".")[:2])  # major.minor
        except Exception:
            out[name] = "none"
    return out


def meta_path(path=PATH):
    return path.replace(".pkl.gz", ".json")


def save(res, path=PATH, *, signature, profiles, extra=None):
    """Write the slim model and a small JSON sidecar with its metadata. Returns the metadata."""
    meta = {"format": FORMAT, "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "data_signature": signature, "code": code_hash(),
            "profiles": profile_hash(profiles), "libs": lib_versions(), "n_games": int(res["n_all"]), "date_max": str(res["date_max"]),
            "trained_at": res.get("trained_at", ""), **(extra or {})}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb", 6) as fh:
        pickle.dump({"meta": meta, "res": {k: v for k, v in res.items() if k not in DROP}}, fh, protocol=4)
    os.replace(tmp, path)
    with open(meta_path(path), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def read_meta(path=PATH):
    try:
        with open(meta_path(path), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def incompatible(meta, profiles):
    """Why a saved model must not be used with the running code, or None when it can be used."""
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        return "saved in another format"
    if meta.get("code") != code_hash():
        return "made by a different version of draft.py"
    if meta.get("profiles") != profile_hash(profiles):
        return "hero_data.py changed since it was made"
    now, then = lib_versions(), meta.get("libs") or {}
    diff = [k for k in now if now[k] != then.get(k)]
    return f"library versions differ ({', '.join(diff)})" if diff else None


def load(path=PATH, *, profiles):
    """(result, metadata, None) for a usable saved model, else (None, metadata or None, reason). Never raises."""
    if not os.path.exists(path):
        return None, None, "no saved model yet"
    try:
        with gzip.open(path, "rb") as fh:
            blob = pickle.load(fh)
        meta, res = blob["meta"], blob["res"]
    except Exception as e:  # corrupt, truncated, or made by an incompatible library
        return None, read_meta(path), f"unreadable ({type(e).__name__})"
    why = incompatible(meta, profiles)
    if why:
        return None, meta, why
    res["elo_pre"], res["form_pre"] = None, None  # recomputed on demand by draft.pre_game_tables
    return res, meta, None


class Manager:
    """Models kept in memory, per settings group and data version. `get` returns (result, state): "fresh" = for the current data;
    "stale" = an older model (kept or loaded from disk) is returned at once while the current one trains in a background thread.
    Only when there is nothing at all to show does the first caller train (others wait for it). At most `max_entries` models are kept."""

    def __init__(self, max_entries=2):
        self.max = max_entries
        self._lock = threading.RLock()
        self._done, self._latest, self._jobs, self._errors, self._klocks, self._notes = OrderedDict(), {}, {}, {}, {}, {}

    def clear(self):
        with self._lock:
            self._done.clear(), self._latest.clear(), self._errors.clear(), self._notes.clear()  # running jobs finish and are stored again

    def latest(self, group):
        """The newest model held in memory for a settings group, or None (does not train anything)."""
        v = self._latest.get(group)
        return v[1] if v else None

    def note(self, group):
        """What the saved-model loader said for this group (used, or why it was ignored)."""
        return self._notes.get(group, "")

    def is_done(self, group, version):
        return (group, version) in self._done

    def running(self, group, version):
        return (group, version) in self._jobs

    def error(self, group, version):
        return self._errors.get((group, version))

    def _store(self, group, key, res):
        with self._lock:
            self._done[key] = res
            self._done.move_to_end(key)
            self._latest[group] = (key, res)
            while len(self._done) > self.max:
                self._done.popitem(last=False)

    def _run(self, key, group, train):
        try:
            self._store(group, key, train())
        except Exception as e:  # a failed refresh keeps the older model and is not retried until the data changes again
            with self._lock:
                self._errors[key] = f"{type(e).__name__}: {e}"
        finally:
            with self._lock:
                self._jobs.pop(key, None)

    def _start(self, key, group, train):
        with self._lock:
            if key in self._jobs or key in self._errors:
                return
            t = self._jobs[key] = threading.Thread(target=self._run, args=(key, group, train), daemon=True)
        t.start()

    def get(self, group, version, train, saved=None):
        """train() -> result; saved() -> (result or None, version it was trained for, note) or None. (A 2-tuple without a note is accepted.)"""
        key = (group, version)
        with self._lock:
            if key in self._done:
                self._done.move_to_end(key)
                return self._done[key], "fresh"
            latest = self._latest.get(group)
        if latest is None and saved is not None:
            got = saved()
            if got:
                res_s, ver_s, note = (tuple(got) + ("",))[:3]
                self._notes[group] = note
                if res_s is None:
                    pass
                elif ver_s == version:
                    self._store(group, key, res_s)
                    return res_s, "fresh"
                else:
                    with self._lock:
                        self._latest[group] = latest = ((group, ver_s), res_s)
        if latest is not None:
            self._start(key, group, train)
            return latest[1], "stale"
        with self._lock:
            kl = self._klocks.setdefault(key, threading.Lock())
        with kl:
            with self._lock:
                if key in self._done:
                    return self._done[key], "fresh"
            res = train()
            self._store(group, key, res)
            return res, "fresh"


MANAGER = Manager()
