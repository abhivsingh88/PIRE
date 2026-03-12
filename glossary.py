"""
config/glossary.py
──────────────────
Business glossary that maps natural-language terms to actual price_fact columns.

This is injected into every Gemini SQL prompt so the model knows:
  - "rule type"       → price_rule_source
  - "margin"          → final_price_margin
  - "customer segment"→ SoW_final_org_scale
  - etc.

Update this file when columns are added/renamed in BigQuery.
"""

# ── Column-level glossary ─────────────────────────────────────────────────────
# Format: business term → (column_name, description)

COLUMN_GLOSSARY = {
    # ── Identifiers ───────────────────────────────────────────────────────────
    "order key": (
        "order_key",
        "Composite key: Company-Branch-Date-OrderNum-Distribution-Shipment-LineNum "
        "(e.g. MD-10-2026-03-11-WI900-1-1-001)"
    ),
    "quote key": (
        "quote_key",
        "Quote identifier linked to this price fact"
    ),
    "customer branch": (
        "customer_branch_number",
        "Branch number of the customer (e.g. 10)"
    ),
    "customer number": (
        "customer_number",
        "Unique customer identifier (e.g. 222222)"
    ),
    "sku": (
        "sku_number",
        "Product SKU number (e.g. 123512)"
    ),

    # ── Rule hierarchy ────────────────────────────────────────────────────────
    "rule type": (
        "price_rule_source",
        "Top-level pricing rule type / segment (e.g. 'segment'). "
        "This is the PRIMARY column for 'which rule type' questions."
    ),
    "source name": (
        "price_rule_source_setting",
        "Named source setting for the rule (e.g. 'TESTS1'). "
        "Use this when user asks about specific rule names."
    ),
    "rule subdivision": (
        "price_rule_subsource",
        "Subdivision / sub-category of the rule type (e.g. 'Vendor'). "
        "Finer granularity than price_rule_source."
    ),
    "subsource name": (
        "price_rule_subsource_setting",
        "Named subsource setting (e.g. 'MDU100'). "
        "Most granular rule identifier."
    ),

    # ── Cost & pricing ────────────────────────────────────────────────────────
    "cost basis": (
        "price_rule_cost_basis",
        "Cost basis used for pricing calculation "
        "(e.g. 'replacement_cost', 'average_cost', 'Ingram_cost'). "
        "The starting cost before margin is applied."
    ),
    "starting amount": (
        "price_rule_starting_amount",
        "The starting dollar amount / cost value used as the base for pricing"
    ),
    "modifier": (
        "modifier_percent",
        "Modifier percentage applied to cost basis to arrive at final price (e.g. 8%)"
    ),
    "final price": (
        "calculated_price",
        "Final calculated price after cost basis + modifier percent is applied (e.g. $108)"
    ),
    "margin": (
        "final_price_margin",
        "Final price margin as a percentage (e.g. 8%). "
        "This is the PRIMARY column for margin-related questions."
    ),

    # ── Segmentation ──────────────────────────────────────────────────────────
    "customer segment": (
        "SoW_final_org_scale",
        "Customer segmentation / Share of Wallet scale "
        "(e.g. 'SMB', 'Mid-Market', 'Enterprise')"
    ),
    "vendor line of business": (
        "vendor_lob",
        "Vendor line of business classification"
    ),

    # ── Quote / win ───────────────────────────────────────────────────────────
    "quote win": (
        "quote_key",
        "A quote is considered a 'win' when it converts to an order. "
        "Records that have BOTH a quote_key AND an order_key represent won quotes. "
        "To find rules contributing to quote wins: "
        "filter WHERE quote_key IS NOT NULL AND order_key IS NOT NULL."
    ),
}


# ── Prompt-ready glossary text ────────────────────────────────────────────────

def build_glossary_prompt() -> str:
    """
    Build a text block suitable for injection into the Gemini SQL prompt.
    Groups by category for readability.
    """
    lines = [
        "",
        "═══ BUSINESS GLOSSARY — use these exact column mappings ═══",
        "",
        "When the user says...        → use this column",
        "─────────────────────────────────────────────────────────",
    ]

    for term, (col, desc) in COLUMN_GLOSSARY.items():
        lines.append(f'  "{term}" → {col}')
        lines.append(f'      {desc}')
        lines.append("")

    lines.extend([
        "═══ RULE HIERARCHY (most → least granular) ═══",
        "  price_rule_source  →  price_rule_source_setting  →  price_rule_subsource  →  price_rule_subsource_setting",
        "  (rule type)           (source name)                 (subdivision)             (subsource name)",
        "",
        "═══ PRICING FORMULA ═══",
        "  price_rule_cost_basis (e.g. replacement_cost $100)",
        "  + modifier_percent    (e.g. 8%)",
        "  = calculated_price    (e.g. $108)",
        "  → final_price_margin  (e.g. 8%)",
        "",
        "═══ QUOTE WIN LOGIC ═══",
        "  Won quote = row where quote_key IS NOT NULL AND order_key IS NOT NULL",
        "  Lost quote = row where quote_key IS NOT NULL AND order_key IS NULL",
        "",
    ])

    return "\n".join(lines)
