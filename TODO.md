# Remaining work

## Done
- Auto-discovery of tournaments, URL-remembered selection, data freshness, progress bar
- Bulk (global) fetching grouped by `parent`, resumable, API-quota aware; hourly GitHub Actions sync
- League-first filters; stage/qualifier pages grouped under their parent event
- Global time-range filter; dates and weeks in WIB (UTC+7)
- Small-sample warnings (Sample column, 95% Wilson CI) and incomplete-hero-data banner
- English UI
- Time zone selector (browser time zone by default); data stored in UTC
- Playoff Odds: time-point unit adapts (match days for short tournaments, weeks for long ones); scenarios hidden when nothing is left to play
- Groups, advancement brackets and tie-breakers read from the Liquipedia standings API (cached; synced hourly within quota)
- Standings split into one table per group and one tab per regular stage; brackets inferred from the teams that reached later stages
- Pick-trend chart adapts (daily when there are fewer than 4 weeks of data)
- Performance: cheap cache keys for the games table, explicit "Retrain" for the draft model, scenarios inside `st.form`
- Playoff: groups auto-filled from the match `section`; walkover count shown; reusable pure functions
  (`simulate_groups`, `overview_odds`, `ratings`, `series_odds`, stage helpers) for the overview page

## Overview page (audience: people following the competitive scene)
Built: focus-tournament selector, Match center (1), Meta changes (2), Standings + odds (3), Hero map (4), Team power ranking (5), Role meta (6). Auto highlights (7) built. Overview blocks are complete.
Principles: one focus tournament chosen at the top (default: latest live); each block states its scope; short blocks with
"see all" links to the detail pages; blocks are independent (one failing must not break the others).
1. DONE Match center: upcoming series with win odds (from `series_odds`) and each team's last results
2. DONE Meta with change: top heroes, rising and falling vs the previous period, with Sample badges
3. DONE Standings + odds: from `overview_odds` for the focus tournament (needs series-level data)
4. DONE Hero map: presence vs win rate scatter (min-picks slider, colour = sample size). Chart spec not yet seen in the real app
5. DONE Team power ranking (`pm.power_table`: smoothed strength, series/game record, form; no schedule-strength adjustment)
6. DONE Role meta (`core.role_meta`): top 5 per slot; verifies slot order against HERO_PROFILES at runtime (hidden if < 60% match, caveat if hero_data.py is missing). Real slot order still unconfirmed on real data: check the caption percentage
7. DONE Auto highlights: `pm.team_highlights` (streaks of 3+, strength leader, biggest favourite, closest call; needs 6+ games) and `core.hero_highlights` (rise/fade/win rate; rise and win lines need 10+ picks). Rule-based, thresholds are function arguments. Playoff-race lines not included

## Still open
- DONE (logic-tested only, not yet seen on real data): the simulator can rank by the league's own tie-break ids and an inferred points rule (`pm.league_rules`, `pm.simulate_rule`); the old ranking stays as fallback. To verify on real data: the caption under Standings and odds shows the inferred points rule and 'Our current order matches Liquipedia's table in X of Y groups'
- Next ideas: Swiss / elimination formats, a manual override of the points rule, tie-break id `manual` (cannot be simulated)
- Standings are fetched for the event's root page only; qualifier pages that are separate tournaments have no standings yet
- Standings snapshots add to repository size (small, trimmed); watch it together with the match data
- Walkovers: confirm against real data that standings/game difference match the league rules (check the caption count and send an example)
- Swiss and elimination-bracket formats in Playoff Odds
- Data quality page; team aliases in a config file instead of code
- Hero Detail: team filter; relative "last played"; Sample column in trending tables
- Monitor repository size weekly (`"size"` from the GitHub API); if it grows > 10 MB/week, store only the fields the app uses
- Decide the future of the published single-file web version (still Indonesian, much simpler than the Streamlit app)
- Restrict access to the Streamlit app so others cannot use the API quota
- Default selection when the URL is empty (nothing is loaded automatically today)

- DONE hero_sync.py: draft profiles for heroes missing from hero_data.py (see HANDOFF 6b). Next: optional enrichment of class/damage type for new heroes from Liquipedia hero pages (needs one sample page to write the parser)

## Drafting Assistant roadmap
1. DONE auto training + honest evaluation (see HANDOFF 6c)
2. DONE Draft replay (contributions, better-pick review, assumed-order step-through)
3. DONE Opponent scouting report
4. PARTLY DONE explained suggestions (gain, picks, win % in role, min history); still open: counters/synergy reasons, team hero pool filter
5. Model upgrades (team rating instead of team label, counter/synergy pair features)
6. Real pick/ban order mode: blocked, the data has no pick order (only final picks and bans)

- DONE v5: team rating + hero-pair features chosen on validation, 'Why' evidence and team hero pool in suggestions. Next ideas: tune Elo K/ramp on validation, player-level data if a source appears, check on real data which options were chosen

- DONE v6: Drafting Assistant redesigned as a turn-by-turn draft room with tabs. To confirm: the draft order against your league's rulebook; add a custom order if it differs. Ideas: matchup warning column (see chat), sidebar/navigation regrouping (Heroes / Teams / Draft), collapse the sidebar filters

- DONE v7: matchup warning column, rating speed (K, ramp) tuned on validation. Postponed by the user: (2) navigation/sidebar regrouping (Heroes / Teams / Draft, collapse filters), (3) check the draft order against the league rulebook and add a custom preset if it differs

- DONE v8: parser carries tier/patch/league/length/mapmode/venue; hero form, patch weighting, noise-aware choices, edge range + test slices, tier control, data coverage panel.
- Ideas: map mode features once there are enough M8-style games (a new mechanic), per-patch hero effects, league/region feature for cross-league ratings, tags for the seven new heroes (the model already learns per-hero effects from picks, so tags matter mostly for composition notes), a second data source with player-hero records

- DONE v9: saved daily model + background refresh (modelstore.py, train_model.py, train.yml). To do by the user: run the 'Train Drafting Assistant model' workflow once after deploying; later: check the repo size of models/ after a few weeks

- DONE v10: Data page, slim sidebar (status + refresh + filters), default tournament on a fresh visit, settings kept across pages.
- Still open from the navigation idea: regroup the analysis pages into Heroes / Teams / Draft; keep the Drafting Assistant board (teams, format, tabs) when moving between pages (same persist trick as PERSIST)

- DONE v11: Match Prep (with Markdown/HTML briefing), Team Page, Patch & Tier List, navigation regrouped.
- Ideas: pick the two teams of the next scheduled match automatically on Match Prep; per-role tier lists; patch notes link; PDF export (needs a PDF library); league column so ratings are only compared within a league
