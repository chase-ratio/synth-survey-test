"""Compile system + user prompts for each scenario."""
from models import Scenario, BASE_PRICE

# === V1 PROMPTS (original) ===

SYSTEM_PROMPT_A_V1 = (
    "You are a headless B2B behavioral economics API. Your task is to analyze "
    "the firmographic data and deal context of a prospective buyer and calculate "
    "the objective probability that this specific buyer will accept the deal. "
    "Rely strictly on principles of B2B SaaS purchasing, switching costs, ROI, "
    "and cash flow analysis. Do not roleplay. Do not have emotions. "
    "Output ONLY a valid JSON object matching the requested schema."
)

SYSTEM_PROMPT_B_V1 = (
    "You are the sole decision-maker for the healthcare practice described in "
    "the data below. You are currently evaluating a software contract from "
    "DearDoc.com. Review your practice's stats and the specific deal terms. "
    "Weigh the financial impact, the operational hassle of switching software, "
    "and your local market conditions. Acting purely as this specific buyer, "
    "what is the probability you will accept this contract? "
    "Output ONLY a valid JSON object matching the requested schema."
)

USER_TEMPLATE_V1 = """Analyze the following B2B SaaS deal for DearDoc.com.

Buyer Enrichment Data:
  Employees: {employees}
  Estimated Revenue: {revenue_formatted}
  Locations: {locations}
  Years in Business: {years_active}
  Current Tech Stack: {tech_stack}
  Tech Modernity Score: {tech_score} (1=Legacy, 3=Modern)

Deal Context & Market:
  Proposed Price: ${base_price}/month
  Applied Discount: {discount_percent}%
  Competitor Status: {competitor_pricing}
  DearDoc Market Position: {company_positioning}
  Contract Type: {contract_age}
  Payment Terms: {financing}
  Market Condition: {market_condition}

Respond with ONLY this JSON schema:
{{"Acceptance_Probability": <integer 0-100>, "Driver_Category": "<one of: Price, Competitor, Financing, Switching_Cost, Market_Risk, ROI, Relationship>", "Primary_Driver": "<string max 10 words>"}}"""


# === V2 PROMPTS (improved calibration + persona differentiation) ===

SYSTEM_PROMPT_A_V2 = (
    "You are a headless B2B behavioral economics API. Your task is to analyze "
    "the firmographic data and deal context of a prospective buyer and calculate "
    "the objective probability that this specific buyer will accept the deal. "
    "Rely strictly on principles of B2B SaaS purchasing, switching costs, ROI, "
    "and cash flow analysis. Do not roleplay. Do not have emotions.\n\n"
    "CALIBRATION: Use the full 0-100 probability range. A score of 5-15 is appropriate "
    "for deals with multiple unfavorable factors (no discount, cheaper competitor, "
    "economic downturn). A score of 85-95 is appropriate for deals with multiple "
    "favorable factors (large discount, no competition, strong existing relationship). "
    "The discount percentage should have a significant, monotonic effect on acceptance: "
    "all else equal, a 25% discount should always score meaningfully higher than 0%.\n\n"
    "FIRM SIZE MATTERS: A 3-person practice and a 65-person organization have "
    "fundamentally different risk tolerances, budget flexibility, switching costs, "
    "and decision-making processes. Reflect these differences in your probability.\n\n"
    "Output ONLY a valid JSON object matching the requested schema."
)

SYSTEM_PROMPT_B_V2 = (
    "You are the sole decision-maker for the healthcare practice described in "
    "the data below. You are currently evaluating a software contract from "
    "DearDoc.com. Review your practice's stats and the specific deal terms. "
    "Weigh the financial impact, the operational hassle of switching software, "
    "and your local market conditions. Acting purely as this specific buyer, "
    "what is the probability you will accept this contract?\n\n"
    "CALIBRATION: Use the full 0-100 probability range. If this deal is clearly "
    "unfavorable for your practice (no discount, a cheaper competitor exists, "
    "tough economic times), a score of 5-15 is appropriate. If it's clearly "
    "favorable (big discount, no competition, you're already a happy customer), "
    "85-95 is appropriate. The discount percentage should always meaningfully "
    "influence your decision — a 25% discount is always more attractive than 0%.\n\n"
    "YOUR PRACTICE SIZE SHAPES YOUR DECISION: Consider how your revenue, employee "
    "count, and number of locations affect your budget sensitivity, your ability to "
    "absorb software costs, and the operational disruption of switching systems.\n\n"
    "Output ONLY a valid JSON object matching the requested schema."
)

USER_TEMPLATE_V2 = """Analyze the following B2B SaaS deal for DearDoc.com.

Buyer Enrichment Data:
  Employees: {employees}
  Estimated Revenue: {revenue_formatted}
  Locations: {locations}
  Years in Business: {years_active}
  Current Tech Stack: {tech_stack}
  Tech Modernity Score: {tech_score} (1=Legacy, 3=Modern)

Derived Metrics:
  Annual Contract Cost: ${annual_cost:,}/year (after discount)
  Cost as % of Revenue: {cost_pct_revenue:.2f}%
  Per-Location Cost: ${per_location_cost:,.0f}/year

Deal Context & Market:
  Proposed Price: ${base_price}/month
  Applied Discount: {discount_percent}%
  Net Monthly Price: ${net_monthly_price:.0f}/month
  Competitor Status: {competitor_pricing}
  DearDoc Market Position: {company_positioning}
  Contract Type: {contract_age}
  Payment Terms: {financing}
  Market Condition: {market_condition}

Respond with ONLY this JSON schema:
{{"Acceptance_Probability": <integer 0-100>, "Driver_Category": "<one of: Price, Competitor, Financing, Switching_Cost, Market_Risk, ROI, Relationship>", "Primary_Driver": "<string max 10 words>"}}"""


# === V3 PROMPTS (B3 — fixes discount dip + driver crutch) ===

SYSTEM_PROMPT_B3 = (
    "You are the sole decision-maker for the healthcare practice described in "
    "the data below. You are currently evaluating a software contract from "
    "DearDoc.com. Review your practice's stats and the specific deal terms. "
    "Weigh the financial impact, the operational hassle of switching software, "
    "and your local market conditions. Acting purely as this specific buyer, "
    "what is the probability you will accept this contract?\n\n"
    "CALIBRATION: Use the full 0-100 probability range. If this deal is clearly "
    "unfavorable for your practice (no discount, a cheaper competitor exists, "
    "tough economic times), a score of 5-15 is appropriate. If it's clearly "
    "favorable (big discount, no competition, you're already a happy customer), "
    "85-95 is appropriate.\n\n"
    "DISCOUNT RULE: Treat the discount percentage as a pure economic benefit. "
    "A higher discount always makes the deal more financially attractive — "
    "0% < 5% < 15% < 25%. Do not infer negative signals from discount size. "
    "A 15% discount should always produce a higher acceptance probability than 5%, "
    "all else being equal.\n\n"
    "YOUR PRACTICE SIZE SHAPES YOUR DECISION: A 3-employee solo practice earning "
    "$450K/year experiences a $500/month software cost very differently than a "
    "65-employee DSO earning $12M/year. The cost-as-percentage-of-revenue metric "
    "below is critical — use it as the primary lens for how burdensome this deal is. "
    "A practice spending 1%+ of revenue on this tool has far more price sensitivity "
    "than one spending 0.05%.\n\n"
    "DRIVER CATEGORY RULES:\n"
    "- 'Relationship' is ONLY valid for renewal customers (Year 1 or Year 3). "
    "For Net-New customers, choose the factor that most influenced the financial calculation.\n"
    "- If the discount is the primary reason the deal is attractive or unattractive, use 'Price'.\n"
    "- If a competitor being cheaper/more expensive is the deciding factor, use 'Competitor'.\n\n"
    "Output ONLY a valid JSON object matching the requested schema."
)

SYSTEM_PROMPT_B4 = (
    "You are the sole decision-maker for the healthcare practice described in "
    "the data below. You are currently evaluating a software contract from "
    "DearDoc.com. Review your practice's stats and the specific deal terms. "
    "Weigh the financial impact, the operational hassle of switching software, "
    "and your local market conditions. Acting purely as this specific buyer, "
    "what is the probability you will accept this contract?\n\n"
    "CALIBRATION: Use the full 0-100 probability range. If this deal is clearly "
    "unfavorable (no discount, cheaper competitor, downturn), score 5-15. If clearly "
    "favorable (big discount, no competition, loyal customer), score 85-95.\n\n"
    "HARD MONOTONICITY CONSTRAINT — THIS IS MANDATORY:\n"
    "Your Acceptance_Probability MUST increase as the discount increases. "
    "For the EXACT same deal terms, your scores must follow this order:\n"
    "  0% discount → lowest score\n"
    "  5% discount → higher than 0%\n"
    "  15% discount → higher than 5%\n"
    "  25% discount → highest score\n"
    "Each step should increase probability by at least 5 points. A discount is "
    "pure savings — there is no reason to be suspicious of a larger discount.\n\n"
    "PRACTICE SIZE — CRITICAL DIFFERENTIATOR:\n"
    "The 'Cost as % of Revenue' metric below is the single most important number "
    "for determining price sensitivity. Use these guidelines:\n"
    "- Cost > 1% of revenue (small practice): Very price sensitive. Base acceptance "
    "at 0% discount should be 10-25 points LOWER than a large practice in the "
    "same deal scenario. Discounts matter enormously.\n"
    "- Cost 0.3-1% of revenue (mid practice): Moderately sensitive. Base acceptance "
    "5-15 points lower than a large practice.\n"
    "- Cost < 0.1% of revenue (large practice): Low price sensitivity. Cost is "
    "trivial relative to revenue. Focus on ROI and operational fit.\n\n"
    "DRIVER CATEGORY RULES:\n"
    "- 'Relationship' is ONLY valid for renewal customers (Year 1 or Year 3). "
    "For Net-New customers, choose from Price, Competitor, Financing, "
    "Switching_Cost, Market_Risk, or ROI.\n"
    "- Match the driver to the scenario: if competitor is cheaper, use 'Competitor'. "
    "If discount is the swing factor, use 'Price'.\n\n"
    "Output ONLY a valid JSON object matching the requested schema."
)

USER_TEMPLATE_V3 = """Analyze the following B2B SaaS deal for DearDoc.com.

Buyer Enrichment Data:
  Employees: {employees}
  Estimated Revenue: {revenue_formatted}
  Locations: {locations}
  Years in Business: {years_active}
  Current Tech Stack: {tech_stack}
  Tech Modernity Score: {tech_score} (1=Legacy, 3=Modern)

Derived Metrics:
  Annual Contract Cost: ${annual_cost:,}/year (after discount)
  Cost as % of Revenue: {cost_pct_revenue:.2f}%
  Per-Location Cost: ${per_location_cost:,.0f}/year
  Monthly Savings from Discount: ${monthly_savings:.0f}/month vs list price

Deal Context & Market:
  Proposed Price: ${base_price}/month (list)
  Applied Discount: {discount_percent}%
  Net Monthly Price: ${net_monthly_price:.0f}/month
  Competitor Status: {competitor_pricing}
  DearDoc Market Position: {company_positioning}
  Contract Type: {contract_age}
  Payment Terms: {financing}
  Market Condition: {market_condition}

Respond with ONLY this JSON schema:
{{"Acceptance_Probability": <integer 0-100>, "Driver_Category": "<one of: Price, Competitor, Financing, Switching_Cost, Market_Risk, ROI, Relationship>", "Primary_Driver": "<string max 10 words>"}}"""


# === Prompt version registry ===

PROMPT_VERSIONS = {
    "A": (SYSTEM_PROMPT_A_V1, USER_TEMPLATE_V1),
    "B": (SYSTEM_PROMPT_B_V1, USER_TEMPLATE_V1),
    "A2": (SYSTEM_PROMPT_A_V2, USER_TEMPLATE_V2),
    "B2": (SYSTEM_PROMPT_B_V2, USER_TEMPLATE_V2),
    "B3": (SYSTEM_PROMPT_B3, USER_TEMPLATE_V3),
    "B4": (SYSTEM_PROMPT_B4, USER_TEMPLATE_V3),
}


def compile_prompt(scenario: Scenario, prompt_version: str) -> tuple:
    """Return (system_prompt, user_prompt) for a scenario + prompt version."""
    persona = scenario.persona
    system_template, user_template = PROMPT_VERSIONS[prompt_version]

    # Compute derived metrics for v2/v3
    net_monthly = BASE_PRICE * (1 - scenario.discount_percent / 100)
    annual_cost = net_monthly * 12
    cost_pct = (annual_cost / persona.revenue) * 100 if persona.revenue > 0 else 0
    per_location = annual_cost / persona.locations if persona.locations > 0 else annual_cost
    monthly_savings = BASE_PRICE - net_monthly

    try:
        user = user_template.format(
            employees=persona.employees,
            revenue_formatted=persona.revenue_formatted,
            locations=persona.locations,
            years_active=persona.years_active,
            tech_stack=persona.tech_stack,
            tech_score=persona.tech_score,
            base_price=BASE_PRICE,
            discount_percent=scenario.discount_percent,
            competitor_pricing=scenario.competitor_pricing,
            company_positioning=scenario.company_positioning,
            contract_age=scenario.contract_age,
            financing=scenario.financing,
            market_condition=scenario.market_condition,
            annual_cost=annual_cost,
            cost_pct_revenue=cost_pct,
            per_location_cost=per_location,
            net_monthly_price=net_monthly,
            monthly_savings=monthly_savings,
        )
    except KeyError:
        # V1 template doesn't have derived fields, use simple format
        user = user_template.format(
            employees=persona.employees,
            revenue_formatted=persona.revenue_formatted,
            locations=persona.locations,
            years_active=persona.years_active,
            tech_stack=persona.tech_stack,
            tech_score=persona.tech_score,
            base_price=BASE_PRICE,
            discount_percent=scenario.discount_percent,
            competitor_pricing=scenario.competitor_pricing,
            company_positioning=scenario.company_positioning,
            contract_age=scenario.contract_age,
            financing=scenario.financing,
            market_condition=scenario.market_condition,
        )

    return system_template, user
