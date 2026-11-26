"""SQLite persistence layer.

Everything the platform produces — climate features, risk scores, alerts,
prediction logs — lands in a single queryable file so the dashboard, the API
and any downstream BI tool read from the same source of truth.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..utils import get_logger

log = get_logger("adr.data.store")

SCHEMA = """
CREATE TABLE IF NOT EXISTS climate_features (
    region TEXT NOT NULL,
    country TEXT,
    date TEXT NOT NULL,
    iso_week_start TEXT,
    year INTEGER,
    month INTEGER,
    tmean REAL, tmax REAL, tmin REAL,
    prcp REAL, rh REAL, gdd REAL, wetdays REAL, vpd REAL, et0 REAL,
    PRIMARY KEY (region, date)
);
CREATE TABLE IF NOT EXISTS risk_scores (
    region TEXT NOT NULL,
    country TEXT,
    date TEXT NOT NULL,
    crop TEXT NOT NULL,
    disease TEXT NOT NULL,
    disease_label TEXT,
    risk_score REAL,
    risk_raw REAL,
    host_susceptibility REAL,
    season_factor REAL,
    temp_fit REAL,
    humidity_fit REAL,
    wetness_fit REAL,
    source TEXT DEFAULT 'archive',
    PRIMARY KEY (region, date, crop, disease, source)
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    region TEXT, country TEXT, date TEXT,
    crop TEXT, disease TEXT, disease_label TEXT, risk_score REAL, alert_level TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT DEFAULT (datetime('now')),
    model_id TEXT,
    top_class TEXT, top_crop TEXT, top_confidence REAL,
    diseased_probability REAL,
    top3_json TEXT,
    latency_ms REAL,
    source_ip TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    stage TEXT, started_at TEXT, git_sha TEXT, seed INTEGER,
    metrics_json TEXT
);
CREATE TABLE IF NOT EXISTS provenance (
    name TEXT PRIMARY KEY, url TEXT, sha256 TEXT, bytes INTEGER,
    downloaded_at TEXT, dataset TEXT
);
"""


class Store:
    """Thin, dependency-free wrapper around sqlite3."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # ---------------------------------------------------------------- writes
    def write_climate(self, df: pd.DataFrame) -> int:
        cols = [
            "region", "country", "date", "iso_week_start", "year", "month",
            "tmean", "tmax", "tmin", "prcp", "rh", "gdd", "wetdays", "vpd", "et0",
        ]
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        if "iso_week_start" in frame.columns:
            frame["iso_week_start"] = pd.to_datetime(frame["iso_week_start"]).dt.strftime("%Y-%m-%d")
        for src, dst in [("tmean_30d", "tmean"), ("tmax_30d", "tmax"), ("temperature_2m_min", "tmin"),
                         ("prcp_30d", "prcp"), ("rh_30d", "rh"), ("gdd_30d", "gdd"),
                         ("wetdays_30d", "wetdays"), ("vpd_30d", "vpd"), ("et0_30d", "et0")]:
            if src in frame.columns:
                frame[dst] = frame[src]
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        rows = frame[cols].where(pd.notna(frame[cols]), None).values.tolist()
        self.conn.executemany(
            f"INSERT OR REPLACE INTO climate_features ({','.join(cols)}) "
            f"VALUES ({','.join('?' * len(cols))})", rows,
        )
        self.conn.commit()
        return len(rows)

    def write_risk(self, df: pd.DataFrame, source: str = "archive") -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame["source"] = source
        cols = ["region", "country", "date", "crop", "disease", "disease_label", "risk_score", "risk_raw",
                "host_susceptibility", "season_factor", "temp_fit", "humidity_fit",
                "wetness_fit", "source"]
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        rows = frame[cols].where(pd.notna(frame[cols]), None).values.tolist()
        self.conn.executemany(
            f"INSERT OR REPLACE INTO risk_scores ({','.join(cols)}) "
            f"VALUES ({','.join('?' * len(cols))})", rows,
        )
        self.conn.commit()
        return len(rows)

    def write_alerts(self, df: pd.DataFrame, source: str = "archive") -> int:
        if df.empty:
            return 0
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame["source"] = source
        cols = ["region", "country", "date", "crop", "disease", "disease_label", "risk_score", "alert_level", "source"]
        for c in cols:
            if c not in frame.columns:
                frame[c] = None
        rows = frame[cols].where(pd.notna(frame[cols]), None).values.tolist()
        self.conn.executemany(
            f"INSERT INTO alerts ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows
        )
        self.conn.commit()
        return len(rows)

    def write_prediction(self, payload: dict[str, Any]) -> int:
        import json

        cur = self.conn.execute(
            "INSERT INTO predictions (model_id, top_class, top_crop, top_confidence, "
            "diseased_probability, top3_json, latency_ms, source_ip) VALUES (?,?,?,?,?,?,?,?)",
            (
                payload.get("model_id"), payload.get("top_class"), payload.get("top_crop"),
                payload.get("top_confidence"), payload.get("diseased_probability"),
                json.dumps(payload.get("top3", [])), payload.get("latency_ms"),
                payload.get("source_ip"),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def write_provenance(self, entries: Iterable[dict[str, Any]]) -> int:
        rows = [
            (e.get("name"), e.get("url"), e.get("sha256"), e.get("bytes"),
             e.get("downloaded_at"), e.get("dataset"))
            for e in entries
        ]
        self.conn.executemany(
            "INSERT OR REPLACE INTO provenance (name, url, sha256, bytes, downloaded_at, dataset) "
            "VALUES (?,?,?,?,?,?)", rows,
        )
        self.conn.commit()
        return len(rows)

    # ----------------------------------------------------------------- reads
    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    def alerts(self, region: str | None = None, crop: str | None = None,
               limit: int = 100, source: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM alerts WHERE 1=1"
        params: list[Any] = []
        if region:
            sql += " AND region = ?"
            params.append(region)
        if crop:
            sql += " AND crop = ?"
            params.append(crop)
        if source:
            sql += " AND source = ?"
            params.append(source)
        sql += " ORDER BY risk_score DESC, date DESC LIMIT ?"
        params.append(limit)
        return self.query(sql, tuple(params))

    def risk_series(self, region: str, crop: str, disease: str | None = None,
                    source: str | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM risk_scores WHERE region = ? AND crop = ?"
        params: list[Any] = [region, crop]
        if disease:
            sql += " AND disease = ?"
            params.append(disease)
        if source:
            sql += " AND source = ?"
            params.append(source)
        sql += " ORDER BY date"
        return self.query(sql, tuple(params))

    def prediction_stats(self) -> dict[str, Any]:
        df = self.query(
            "SELECT COUNT(*) AS n, AVG(latency_ms) AS avg_latency_ms, "
            "AVG(top_confidence) AS avg_confidence, "
            "AVG(diseased_probability) AS avg_diseased_prob "
            "FROM predictions"
        )
        return df.iloc[0].to_dict() if len(df) else {}

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
