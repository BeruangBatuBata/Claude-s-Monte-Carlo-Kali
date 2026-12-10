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
Built: focus-tournament selector, Match center (blocks 1), Standings + odds (3), Meta changes (2). Remaining blocks below.
Principles: one focus tournament chosen at the top (default: latest live); each block states its scope; short blocks with
"see all" links to the detail pages; blocks are independent (one failing must not break the others).
1. DONE Match center: upcoming series with win odds (from `series_odds`) and each team's last results
2. DONE Meta with change: top heroes, rising and falling vs the previous period, with Sample badges
3. DONE Standings + odds: from `overview_odds` for the focus tournament (needs series-level data)
4. Hero map: presence vs win rate scatter
5. Team form / power ranking (from `ratings`)
6. Role meta (heroes per EXP/Jungle/Mid/Gold/Roam)
7. Auto highlights (threshold rules; must respect the small-sample limits)

## Still open
- Use the league's own points rule (e.g. 3 per match win) and tie-break order in the simulator; today they are only displayed (simulator: series wins → game difference → head-to-head → random)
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
