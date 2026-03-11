"""Async API router with retry logic and circuit breaker."""
import asyncio
import json
import re
import time
from datetime import datetime, timezone

import httpx

from typing import Optional, List, Dict

from config import (
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
    TEMPERATURE, MAX_TOKENS, TIMEOUT_SECONDS, CONCURRENCY_PER_MODEL,
)
from models import VALID_DRIVER_CATEGORIES


class CircuitBreaker:
    def __init__(self, max_failures=10, pause_seconds=60, max_trips=3):
        self.max_failures = max_failures
        self.pause_seconds = pause_seconds
        self.max_trips = max_trips
        self.consecutive_failures = 0
        self.trip_count = 0
        self.halted = False

    async def record_failure(self):
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_failures:
            self.trip_count += 1
            self.consecutive_failures = 0
            if self.trip_count >= self.max_trips:
                self.halted = True
                print(f"    [CIRCUIT BREAKER] HALTED after {self.max_trips} trips")
                return
            print(f"    [CIRCUIT BREAKER] Trip #{self.trip_count}, pausing {self.pause_seconds}s")
            await asyncio.sleep(self.pause_seconds)

    def record_success(self):
        self.consecutive_failures = 0


def parse_llm_json(raw: str) -> Optional[dict]:
    """Extract and validate JSON from LLM output."""
    # Try direct parse
    try:
        obj = json.loads(raw.strip())
        return _validate_output(obj)
    except (json.JSONDecodeError, ValueError):
        pass

    # Try extracting JSON from markdown code block or embedded in text
    match = re.search(r'\{[^{}]*"Acceptance_Probability"[^{}]*\}', raw, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            return _validate_output(obj)
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _validate_output(obj: dict) -> Optional[dict]:
    """Validate the parsed JSON matches our schema."""
    prob = obj.get("Acceptance_Probability")
    driver_cat = obj.get("Driver_Category")
    primary = obj.get("Primary_Driver")

    if prob is None or driver_cat is None or primary is None:
        return None
    prob = int(prob)
    if not (0 <= prob <= 100):
        return None
    if driver_cat not in VALID_DRIVER_CATEGORIES:
        return None
    return {
        "Acceptance_Probability": prob,
        "Driver_Category": driver_cat,
        "Primary_Driver": str(primary)[:80],
    }


async def call_model(
    client: httpx.AsyncClient,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
) -> dict:
    """
    Make a single API call. Returns a dict with:
    raw_output, parsed result (or None), http_status, latency_ms, retry_type
    """
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    start = time.monotonic()
    try:
        resp = await client.post(
            OPENROUTER_BASE_URL,
            json=payload,
            headers=headers,
            timeout=TIMEOUT_SECONDS,
        )
        latency_ms = int((time.monotonic() - start) * 1000)
        status = resp.status_code

        if status == 429:
            return {"raw_output": resp.text, "parsed": None, "http_status": status,
                    "latency_ms": latency_ms, "retry_type": "rate_limit"}

        if status != 200:
            body = resp.text
            # Check for refusal
            if "refusal" in body.lower() or "content_filter" in body.lower():
                return {"raw_output": body, "parsed": None, "http_status": status,
                        "latency_ms": latency_ms, "retry_type": "refusal"}
            return {"raw_output": body, "parsed": None, "http_status": status,
                    "latency_ms": latency_ms, "retry_type": "malformed"}

        data = resp.json()
        raw = data["choices"][0]["message"]["content"]
        parsed = parse_llm_json(raw)

        if parsed is None:
            return {"raw_output": raw, "parsed": None, "http_status": status,
                    "latency_ms": latency_ms, "retry_type": "malformed"}

        return {"raw_output": raw, "parsed": parsed, "http_status": status,
                "latency_ms": latency_ms, "retry_type": None}

    except httpx.TimeoutException:
        latency_ms = int((time.monotonic() - start) * 1000)
        return {"raw_output": None, "parsed": None, "http_status": None,
                "latency_ms": latency_ms, "retry_type": "timeout"}
    except Exception as e:
        latency_ms = int((time.monotonic() - start) * 1000)
        return {"raw_output": str(e), "parsed": None, "http_status": None,
                "latency_ms": latency_ms, "retry_type": "malformed"}


async def call_with_retries(
    client: httpx.AsyncClient,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    breaker: CircuitBreaker,
) -> list[dict]:
    """Call model with retry logic per Section 8.2. Returns list of attempt dicts."""
    if breaker.halted:
        return [{"raw_output": "CIRCUIT_BREAKER_HALTED", "parsed": None,
                 "http_status": None, "latency_ms": 0, "retry_type": "refusal",
                 "attempt": 0}]

    attempts = []
    result = await call_model(client, model_id, system_prompt, user_prompt)
    result["attempt"] = 0
    attempts.append(result)

    retry_type = result["retry_type"]

    if retry_type is None:
        breaker.record_success()
        return attempts

    if retry_type == "refusal":
        await breaker.record_failure()
        return attempts

    if retry_type == "timeout":
        # Retry once
        result2 = await call_model(client, model_id, system_prompt, user_prompt)
        result2["attempt"] = 1
        attempts.append(result2)
        if result2["retry_type"]:
            await breaker.record_failure()
        else:
            breaker.record_success()
        return attempts

    if retry_type == "rate_limit":
        for i in range(1, 6):
            delay = 2 ** i  # 2, 4, 8, 16, 32
            await asyncio.sleep(delay)
            result_r = await call_model(client, model_id, system_prompt, user_prompt)
            result_r["attempt"] = i
            attempts.append(result_r)
            if result_r["retry_type"] != "rate_limit":
                if result_r["retry_type"] is None:
                    breaker.record_success()
                return attempts
        await breaker.record_failure()
        return attempts

    if retry_type == "malformed":
        for i in range(1, 3):  # up to 2 retries
            result_m = await call_model(client, model_id, system_prompt, user_prompt)
            result_m["attempt"] = i
            attempts.append(result_m)
            if result_m["retry_type"] is None:
                breaker.record_success()
                return attempts
        await breaker.record_failure()
        return attempts

    return attempts
