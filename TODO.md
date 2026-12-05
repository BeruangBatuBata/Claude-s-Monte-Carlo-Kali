# Remaining work

## Done
- Auto-discovery of tournaments, URL-remembered selection, data freshness, progress bar
- Bulk (global) fetching grouped by `parent`, resumable, API-quota aware; hourly GitHub Actions sync
- League-first filters; stage/qualifier pages grouped under their parent event
- Global time-range filter; dates and weeks in WIB (UTC+7)
- Small-sample warnings (Sample column, 95% Wilson CI) and incomplete-hero-data banner
- English UI

## Planned
1. Performance: lighter cache keys (version key instead of hashing big tables), explicit "Retrain" button for the draft model,
   `st.form` for playoff scenarios so the page does not rerun on every selectbox change.
2. Playoff: auto-fill groups from the match `section` field ("Group A"); Swiss and elimination-bracket formats;
   check that walkovers (`walkover` field) are counted correctly in standings and game difference.
3. Data quality page: heroes/teams without profile or alias; team aliases in a config file instead of code.
4. Hero Detail: team filter; relative "last played".
5. Monitor repository size weekly (`"size"` from the GitHub API); if it grows > 10 MB/week, store only the fields the app uses.
6. Decide the future of the published single-file web version (still Indonesian, much simpler than the Streamlit app).
7. Restrict access to the Streamlit app so others cannot use the API quota.
