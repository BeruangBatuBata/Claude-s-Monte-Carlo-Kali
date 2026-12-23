"""Train the Drafting Assistant model on every cached tournament and save it for the app (models/draft_model.pkl.gz).
Run by the daily workflow (.github/workflows/train.yml) or by hand:  python train_model.py   (add --force to retrain even if nothing changed).
Nothing is written when the saved model already matches the data, the code and the hero profiles, so the repository does not grow without reason."""
import sys

import core
import draft as dm
import modelstore


def main(force=False):
    sig = modelstore.data_signature("data")
    meta = modelstore.read_meta()
    if not force and meta and meta.get("data_signature") == sig and modelstore.incompatible(meta, dm.HERO_PROFILES) is None:
        print(f"Saved model is up to date ({meta['n_games']:,} games, trained {meta['trained_at']}). Nothing to do.")
        return
    df = core.cached_games("data")
    try:
        res = dm.fit(df, "auto")
    except ValueError as e:
        print("Not trained:", e)
        return
    m = modelstore.save(res, signature=sig, profiles=dm.HERO_PROFILES)
    e = res["edge"]
    print(f"Trained on {res['n_all']:,} games ({res['date_min']:%d %b %Y} - {res['date_max']:%d %b %Y}); {res['name']}, team information {res['team_mode']}, "
          f"hero pairs {'on' if res['pairs'] else 'off'}, hero form {res['form_half_life']}, patch weight {res['patch_weight']}.")
    print(f"Edge over the baseline: log loss {e['logloss']:+.4f} (95% range {e['logloss_lo']:+.4f} to {e['logloss_hi']:+.4f}). Saved as {modelstore.PATH} ({m['saved_at']}).")


if __name__ == "__main__":
    main("--force" in sys.argv)
