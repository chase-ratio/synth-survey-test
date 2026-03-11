# Build Plan: LLM Persona Sensitivity Test

## Final Outcome
- **Model:** GPT 5.4 only (3 others eliminated after pilot benchmarking)
- **Prompt:** B4 (persona framing + hard monotonicity constraint + firm-size lens)
- **Scale:** 324 scenarios × 1 prompt × 1 model × 5 reps = 1,650 calls (full run)
- **Total API calls across all iterations:** 5,370
- **Total cost:** ~$12
- **Result:** 1,650-row dataset with perfect monotonicity (ρ=1.00), usable for ML training

---

## Build Checklist

### Phase 1: Foundation
- [x] **1.1** Project scaffolding (requirements.txt, directory structure, config loader for local.env)
- [x] **1.2** Data models — Persona definitions, deal variable enums, scenario dataclass
- [x] **1.3** State generator — Fractional factorial design (full 324 + pilot 36 subset)
- [x] **1.4** Baseline sanity check scenarios (HIGH + LOW from Section 3.4)

### Phase 2: Prompt & API
- [x] **2.1** Prompt compiler — System prompts A/B, user context template, revenue formatting
- [x] **2.2** API router — OpenRouter integration, async dispatch, per-model concurrency limits
- [x] **2.3** Retry logic — Malformed JSON (2x), rate limit (exponential backoff), refusal (log only), timeout (1x)
- [x] **2.4** Circuit breaker — 10 consecutive failures → 60s pause, 3 trips → halt model

### Phase 3: Data Layer
- [x] **3.1** SQLite schema matching Section 8.3 logging spec
- [x] **3.2** JSON parser & validator — Schema check, Driver_Category enum validation
- [x] **3.3** Replication engine — Orchestrates N reps per scenario/model/prompt

### Phase 4: Pilot Runs
- [x] **4.1** Run baseline sanity checks — 4 models (240 calls) — all passed HIGH, most failed LOW
- [x] **4.2** Run V1 pilot — 4 models × 2 prompts (1,440 calls) — all models failed monotonicity
- [x] **4.3** Run V2 pilot — 4 models × 2 prompts (1,680 calls) — GPT & Grok pass monotonicity
- [x] **4.4** Model elimination — dropped Gemini, Claude, Grok; proceeded with GPT 5.4 only
- [x] **4.5** Run B3 pilot — GPT 5.4 only (210 calls) — persona spread improved but monotonicity regressed
- [x] **4.6** Run B4 pilot — GPT 5.4 only (210 calls) — best balance of monotonicity + persona sensitivity

### Phase 5: Analysis
- [x] **5.1** Intra-model variance (SD across reps) — PASS (median SD=4.4)
- [x] **5.2** Monotonicity check (Spearman ρ) — PASS (ρ=1.00 all personas)
- [x] **5.3** Persona sensitivity (MAD) — FAIL (5.0 vs ≥8 threshold, but 10x improvement over V1)
- [x] **5.4** Interaction validation (financing offset) — PARTIAL (1/3 personas)
- [x] **5.5** A/B prompt comparison — B (persona) beat A (objective) on variance
- [x] **5.6** Driver category analysis — diverse distribution (Competitor 32%, Relationship 30%, Price 29%)
- [x] **5.7** MoE viability comparison — concluded single model preferred over ensemble
- [x] **5.8** Visualization outputs — baseline, pilot, V1/V2, and final dashboards generated

### Phase 6: Full Run
- [x] **6.1** Full run: 324 scenarios × B4 × GPT 5.4 × 5 reps = 1,650 calls
- [x] **6.2** Full analysis suite — all PRD criteria evaluated
- [x] **6.3** Final deliverable artifacts — FINAL_REPORT.md + dashboard_final.png

---

## Key Config (Final)
- Model: GPT 5.4 (`openai/gpt-5.4`) via OpenRouter
- Prompt: B4 (persona framing + hard monotonicity + firm-size lens)
- Temperature: 0.1
- Max tokens: 2048
- Concurrency: 10
- Timeout: 60s per call
- API key source: `local.env` → `OPEN_ROUTER_API_KEY`
