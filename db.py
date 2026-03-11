"""SQLite data warehouse for logging all API calls."""
import aiosqlite
from config import DB_PATH

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_id INTEGER NOT NULL,
    persona TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    replication_n INTEGER NOT NULL,
    temperature REAL NOT NULL,
    timestamp TEXT NOT NULL,
    latency_ms INTEGER,
    http_status INTEGER,
    retry_type TEXT,
    retry_attempt_n INTEGER DEFAULT 0,
    raw_output TEXT,
    parsed_acceptance_probability INTEGER,
    parsed_driver_category TEXT,
    parsed_primary_driver TEXT,
    is_valid_json INTEGER DEFAULT 0,
    is_baseline INTEGER DEFAULT 0,
    baseline_type TEXT,
    discount_percent INTEGER,
    competitor_pricing TEXT,
    company_positioning TEXT,
    contract_age TEXT,
    financing TEXT,
    market_condition TEXT
);
"""

INSERT_ROW = """
INSERT INTO results (
    scenario_id, persona, prompt_version, model, replication_n,
    temperature, timestamp, latency_ms, http_status,
    retry_type, retry_attempt_n, raw_output,
    parsed_acceptance_probability, parsed_driver_category, parsed_primary_driver,
    is_valid_json, is_baseline, baseline_type,
    discount_percent, competitor_pricing, company_positioning,
    contract_age, financing, market_condition
) VALUES (
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?
);
"""


async def init_db():
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(CREATE_TABLE)
        await conn.commit()


async def insert_result(row: dict):
    async with aiosqlite.connect(DB_PATH) as conn:
        await conn.execute(INSERT_ROW, (
            row["scenario_id"], row["persona"], row["prompt_version"],
            row["model"], row["replication_n"],
            row["temperature"], row["timestamp"], row["latency_ms"],
            row["http_status"],
            row.get("retry_type"), row.get("retry_attempt_n", 0),
            row.get("raw_output"),
            row.get("parsed_acceptance_probability"),
            row.get("parsed_driver_category"),
            row.get("parsed_primary_driver"),
            row.get("is_valid_json", 0),
            row.get("is_baseline", 0), row.get("baseline_type"),
            row.get("discount_percent"), row.get("competitor_pricing"),
            row.get("company_positioning"), row.get("contract_age"),
            row.get("financing"), row.get("market_condition"),
        ))
        await conn.commit()
