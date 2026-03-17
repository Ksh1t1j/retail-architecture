"""
ExternalSignalFetcher — pulls news from GDELT / NewsAPI and weather from Open-Meteo.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

try:
    from ...config import (
        GDELT_API,
        NEWSAPI_BASE,
        NEWSAPI_KEY,
        OPEN_METEO_API,
        SAO_PAULO_LAT,
        SAO_PAULO_LON,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from config import (
        GDELT_API,
        NEWSAPI_BASE,
        NEWSAPI_KEY,
        OPEN_METEO_API,
        SAO_PAULO_LAT,
        SAO_PAULO_LON,
    )

_REQUEST_TIMEOUT = 10  # seconds


class ExternalSignalFetcher:
    """
    Fetches external signals (news, weather) that can influence demand.

    All methods return empty structures gracefully on failure so downstream
    code is never broken by network issues.
    """

    # ------------------------------------------------------------------
    # GDELT news
    # ------------------------------------------------------------------

    def fetch_gdelt_news(
        self, query: str, days_back: int = 7
    ) -> List[Dict]:
        """
        Fetch articles from GDELT API.

        Parameters
        ----------
        query : str
            Search query string (keywords).
        days_back : int
            Look-back window in days.

        Returns
        -------
        List[Dict]
            Each dict has keys: title, url, seendate, domain.
        """
        timespan_min = days_back * 24 * 60
        params = {
            "query": query,
            "mode": "artlist",
            "maxrecords": 25,
            "format": "json",
            "TIMESPAN": f"{timespan_min}min",
        }
        try:
            resp = requests.get(GDELT_API, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            articles = data.get("articles", [])
            return [
                {
                    "title": a.get("title", ""),
                    "url": a.get("url", ""),
                    "seendate": a.get("seendate", ""),
                    "domain": a.get("domain", ""),
                    "source": "GDELT",
                }
                for a in articles
            ]
        except requests.exceptions.Timeout:
            print(f"[ExternalSignalFetcher] GDELT request timed out for query='{query}'")
            return []
        except requests.exceptions.RequestException as exc:
            print(f"[ExternalSignalFetcher] GDELT error: {exc}")
            return []
        except Exception as exc:
            print(f"[ExternalSignalFetcher] GDELT parse error: {exc}")
            return []

    # ------------------------------------------------------------------
    # Open-Meteo weather (no API key required)
    # ------------------------------------------------------------------

    def fetch_weather(
        self,
        lat: float,
        lon: float,
        days: int = 7,
    ) -> pd.DataFrame:
        """
        Fetch daily weather forecast from Open-Meteo.

        Parameters
        ----------
        lat, lon : float
            Coordinates.
        days : int
            Number of forecast days (max 16 for free tier).

        Returns
        -------
        pd.DataFrame
            Columns: date, max_temp, precipitation.
            Empty DataFrame on error.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "temperature_2m_max,precipitation_sum",
            "forecast_days": min(days, 16),
            "timezone": "America/Sao_Paulo",
        }
        try:
            resp = requests.get(OPEN_METEO_API, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            daily = data.get("daily", {})
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(daily.get("time", [])),
                    "max_temp": daily.get("temperature_2m_max", []),
                    "precipitation": daily.get("precipitation_sum", []),
                }
            )
            return df
        except requests.exceptions.Timeout:
            print("[ExternalSignalFetcher] Open-Meteo request timed out.")
            return pd.DataFrame(columns=["date", "max_temp", "precipitation"])
        except requests.exceptions.RequestException as exc:
            print(f"[ExternalSignalFetcher] Open-Meteo error: {exc}")
            return pd.DataFrame(columns=["date", "max_temp", "precipitation"])
        except Exception as exc:
            print(f"[ExternalSignalFetcher] Open-Meteo parse error: {exc}")
            return pd.DataFrame(columns=["date", "max_temp", "precipitation"])

    # ------------------------------------------------------------------
    # NewsAPI
    # ------------------------------------------------------------------

    def fetch_newsapi(
        self, query: str, days_back: int = 7
    ) -> List[Dict]:
        """
        Fetch articles from NewsAPI.org (requires NEWSAPI_KEY env var).

        Returns empty list if key is missing.
        """
        if not NEWSAPI_KEY:
            return []

        from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime(
            "%Y-%m-%d"
        )
        params = {
            "q": query,
            "from": from_date,
            "sortBy": "publishedAt",
            "apiKey": NEWSAPI_KEY,
            "language": "en",
            "pageSize": 25,
        }
        try:
            resp = requests.get(NEWSAPI_BASE, params=params, timeout=_REQUEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            articles = data.get("articles", [])
            return [
                {
                    "title": a.get("title", ""),
                    "url": a.get("url", ""),
                    "seendate": a.get("publishedAt", ""),
                    "domain": a.get("source", {}).get("name", ""),
                    "source": "NewsAPI",
                }
                for a in articles
            ]
        except requests.exceptions.RequestException as exc:
            print(f"[ExternalSignalFetcher] NewsAPI error: {exc}")
            return []
        except Exception as exc:
            print(f"[ExternalSignalFetcher] NewsAPI parse error: {exc}")
            return []

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def get_brazil_weather(self, days: int = 7) -> pd.DataFrame:
        """Fetch São Paulo weather forecast."""
        return self.fetch_weather(SAO_PAULO_LAT, SAO_PAULO_LON, days=days)

    def fetch_brazil_retail_news(self, days_back: int = 7) -> List[Dict]:
        """Fetch GDELT news relevant to Brazilian retail."""
        articles: List[Dict] = []
        queries = [
            "Brazil retail ecommerce",
            "Brazil supply chain logistics",
            "Brazil consumer demand",
        ]
        for q in queries:
            articles.extend(self.fetch_gdelt_news(q, days_back=days_back))
        # Deduplicate by URL
        seen_urls: set = set()
        unique: List[Dict] = []
        for a in articles:
            if a["url"] not in seen_urls:
                seen_urls.add(a["url"])
                unique.append(a)
        return unique
