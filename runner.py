"""Main orchestration: runs scenarios through models and logs results."""
import asyncio
from datetime import datetime, timezone

import httpx

from config import MODELS, TEMPERATURE, REPLICATIONS, CONCURRENCY_PER_MODEL
from models import Scenario
from prompt_compiler import compile_prompt
from api_router import call_with_retries, CircuitBreaker
from db import init_db, insert_result


async def run_scenario_batch(
    scenarios: list[Scenario],
    prompt_versions: list[str] = ("A", "B"),
    replications: int = REPLICATIONS,
    models: dict = None,
):
    """Run all scenarios × prompts × models × replications."""
    if models is None:
        models = MODELS

    await init_db()

    total_calls = len(scenarios) * len(prompt_versions) * len(models) * replications
    print(f"Starting run: {len(scenarios)} scenarios × {len(prompt_versions)} prompts × {len(models)} models × {replications} reps = {total_calls} calls")

    completed = 0
    failed = 0

    async with httpx.AsyncClient() as client:
        for model_name, model_id in models.items():
            breaker = CircuitBreaker()
            semaphore = asyncio.Semaphore(CONCURRENCY_PER_MODEL)
            model_completed = 0
            model_failed = 0

            print(f"\n--- {model_name} ({model_id}) ---")

            async def process_one(scenario, pv, rep):
                nonlocal model_completed, model_failed
                async with semaphore:
                    system, user = compile_prompt(scenario, pv)
                    attempts = await call_with_retries(
                        client, model_id, system, user, breaker
                    )

                    # Log all attempts
                    for attempt in attempts:
                        parsed = attempt.get("parsed")
                        row = {
                            "scenario_id": scenario.scenario_id,
                            "persona": scenario.persona_key,
                            "prompt_version": pv,
                            "model": model_name,
                            "replication_n": rep,
                            "temperature": TEMPERATURE,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "latency_ms": attempt["latency_ms"],
                            "http_status": attempt["http_status"],
                            "retry_type": attempt["retry_type"],
                            "retry_attempt_n": attempt["attempt"],
                            "raw_output": attempt["raw_output"],
                            "parsed_acceptance_probability": parsed["Acceptance_Probability"] if parsed else None,
                            "parsed_driver_category": parsed["Driver_Category"] if parsed else None,
                            "parsed_primary_driver": parsed["Primary_Driver"] if parsed else None,
                            "is_valid_json": 1 if parsed else 0,
                            "is_baseline": 1 if scenario.is_baseline else 0,
                            "baseline_type": scenario.baseline_type,
                            "discount_percent": scenario.discount_percent,
                            "competitor_pricing": scenario.competitor_pricing,
                            "company_positioning": scenario.company_positioning,
                            "contract_age": scenario.contract_age,
                            "financing": scenario.financing,
                            "market_condition": scenario.market_condition,
                        }
                        await insert_result(row)

                    # Count final result
                    final = attempts[-1]
                    if final.get("parsed"):
                        model_completed += 1
                    else:
                        model_failed += 1

            # Build all tasks for this model
            tasks = []
            for scenario in scenarios:
                for pv in prompt_versions:
                    for rep in range(1, replications + 1):
                        tasks.append(process_one(scenario, pv, rep))

            # Run with progress
            batch_size = 50
            for i in range(0, len(tasks), batch_size):
                batch = tasks[i:i + batch_size]
                await asyncio.gather(*batch)
                done = min(i + batch_size, len(tasks))
                print(f"  [{model_name}] {done}/{len(tasks)} calls done")

            completed += model_completed
            failed += model_failed
            print(f"  [{model_name}] Complete: {model_completed} ok, {model_failed} failed")

    print(f"\n=== DONE === {completed} successful, {failed} failed out of {total_calls} target calls")


async def run_baselines_only(
    baselines: list[Scenario],
    replications: int = REPLICATIONS,
    models: dict = None,
):
    """Run only baseline scenarios as a gate check."""
    print("=" * 60)
    print("BASELINE SANITY CHECK (gate)")
    print("=" * 60)
    await run_scenario_batch(
        scenarios=baselines,
        prompt_versions=["A", "B"],
        replications=replications,
        models=models,
    )
