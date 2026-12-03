"""Sinkronisasi data Liquipedia ke folder data/ (dijalankan terjadwal oleh GitHub Actions, atau manual).
Butuh variabel lingkungan LIQUIPEDIA_API_KEY. Opsional: SINCE_YEAR (bawaan 2024), MAX_TIER (bawaan 3)."""
import os
try:
    from utils.tournaments import ALL_TOURNAMENTS
except ImportError:
    from tournaments import ALL_TOURNAMENTS
import loader

loader.sync_all(ALL_TOURNAMENTS, int(os.environ.get("SINCE_YEAR", "2024")), int(os.environ.get("MAX_TIER", "3")))
