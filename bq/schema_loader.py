"""
bq/schema_loader.py
───────────────────
Dynamically loads the schema from the BigQuery pricing table at runtime.

Steps:
  1. Query INFORMATION_SCHEMA.COLUMNS  → column names + types
  2. Batch-sample STRING columns       → one UNION ALL query for all columns
  3. Fetch example rows                → 2 concrete rows
  4. Infer business rules              → flags, timestamps, margins, etc.
  5. Append business glossary          → maps business terms to actual columns
  6. Build rich text schema            → injected into every Gemini SQL prompt

Performance: batched sampling runs ~45 STRING columns in 1 query (~3s)
instead of 45 sequential queries (~90s).
"""

import logging
from typing import Optional

from glossary import build_glossary_prompt
from config import GCP_PROJECT_ID, BQ_DATASET_NAME, BQ_TABLE_NAME, BQ_FULL_TABLE

logger = logging.getLogger(__name__)

# STRING columns where we skip sampling (too many distinct values)
_SKIP_SAMPLE = {
    "id", "price_fact_key", "price_fact_guid", "quote_guid", "quote_key",
    "order_key", "order_line_id", "quote_line_id", "customer_number",
    "sku_number", "mpn", "digital_sku_number", "comment", "bump_rule_details",
    "tag_id", "explain_plan_id", "created_by", "modified_by",
}

_SAMPLE_LIMIT = 8


class SchemaLoader:
    """
    Introspects a BigQuery table and builds a rich schema description
    that Gemini can use to write accurate SQL.
    """

    def __init__(self, bq_client=None):
        self.project = GCP_PROJECT_ID
        self.dataset = BQ_DATASET_NAME
        self.table   = BQ_TABLE_NAME
        self._bq_client = bq_client
        self._schema: Optional[str] = None

    @property
    def full_table(self) -> str:
        return f"`{self.project}.{self.dataset}.{self.table}`"

    def _get_bq_client(self):
        if self._bq_client is None:
            from google.cloud import bigquery
            self._bq_client = bigquery.Client(project=self.project)
        return self._bq_client

    def _run(self, sql: str) -> list[dict]:
        """Execute SQL and return list[dict]."""
        client = self._get_bq_client()
        job = client.query(sql)
        return [dict(row) for row in job.result()]

    # ── Step 1: Column metadata ───────────────────────────────────────────────

    def _get_columns(self) -> list[dict]:
        sql = f"""
            SELECT column_name, data_type, is_nullable
            FROM `{self.project}.{self.dataset}.INFORMATION_SCHEMA.COLUMNS`
            WHERE table_name = '{self.table}'
            ORDER BY ordinal_position
        """
        rows = self._run(sql)
        logger.info("[Schema] Loaded %d columns from INFORMATION_SCHEMA", len(rows))
        return rows

    # ── Step 2: Batch-sample STRING columns ───────────────────────────────────

    def _sample_columns_batch(self, string_cols: list[str]) -> dict[str, list[str]]:
        """
        Sample distinct values for ALL STRING columns in ONE BigQuery query.
        Builds a UNION ALL of SELECT DISTINCT per column.
        """
        cols_to_sample = [c for c in string_cols if c.lower() not in _SKIP_SAMPLE]
        if not cols_to_sample:
            return {}

        parts = []
        for col in cols_to_sample:
            parts.append(
                f"SELECT '{col}' AS col_name, v FROM ("
                f"  SELECT DISTINCT CAST(`{col}` AS STRING) AS v"
                f"  FROM {self.full_table}"
                f"  WHERE `{col}` IS NOT NULL"
                f"  LIMIT {_SAMPLE_LIMIT}"
                f")"
            )

        sql = "\nUNION ALL\n".join(parts)
        try:
            rows = self._run(sql)
        except Exception as e:
            logger.warning("[Schema] Batch sampling failed: %s", e)
            return {}

        samples: dict[str, list[str]] = {}
        for row in rows:
            col = row.get("col_name")
            val = row.get("v")
            if col and val is not None:
                samples.setdefault(col, []).append(val)

        logger.info(
            "[Schema] Batch-sampled %d columns in 1 query (%d total values)",
            len(samples), len(rows),
        )
        return samples

    # ── Step 3: Example rows ──────────────────────────────────────────────────

    def _get_example_rows(self, n: int = 2) -> list[dict]:
        sql = f"SELECT * FROM {self.full_table} LIMIT {n}"
        try:
            return self._run(sql)
        except Exception as e:
            logger.debug("[Schema] Could not fetch example rows: %s", e)
            return []

    # ── Step 4: Infer business rules ──────────────────────────────────────────

    def _infer_business_rules(self, columns: list[dict]) -> list[str]:
        rules = []
        col_names = [c["column_name"].lower() for c in columns]

        # SCD2 pattern
        if "db_rec_del_flag" in col_names and "db_rec_close_date" in col_names:
            rules.append(
                "REQUIRED filter for current records (SCD2 table): "
                "WHERE db_rec_del_flag = 'N' AND db_rec_close_date = '9999-12-31'"
            )
        else:
            rules.append(
                "NO SCD2 COLUMNS EXIST — NEVER use db_rec_del_flag or db_rec_close_date. "
                "These columns do not exist in this table. Do not add any SCD2 filter."
            )

        # Boolean vs string flags
        bool_cols = [c["column_name"] for c in columns if c["data_type"] == "BOOL"]
        str_flag_cols = [
            c["column_name"] for c in columns
            if c["data_type"] == "STRING" and any(
                h in c["column_name"].lower() for h in ["flag", "reciprocal"]
            )
        ]
        if bool_cols:
            rules.append(f"Boolean columns (use TRUE/FALSE, NOT 'Y'/'N'): {', '.join(bool_cols)}")
        if str_flag_cols:
            rules.append(f"String flag columns (use 'Y'/'N'): {', '.join(str_flag_cols)}")

        # Time column
        ts_cols = [c["column_name"] for c in columns if "TIMESTAMP" in c["data_type"]]
        if ts_cols:
            rules.append(
                f"Time filtering — use TIMESTAMP column: {ts_cols[0]}  "
                f"e.g. WHERE {ts_cols[0]} >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 90 DAY)"
            )

        # No-rule detection
        if "price_rule_source" in col_names:
            rules.append("Default / no-rule pricing: price_rule_source IS NULL")
        elif "pricing_rule" in col_names:
            rules.append("Default / no-rule pricing: pricing_rule IS NULL")

        # Revenue / margin proxies
        price_cols = [n for n in col_names if "calculated_price" in n or "final_price" in n]
        margin_cols = [n for n in col_names if "margin" in n]
        if price_cols:
            rules.append(f"Revenue proxy column: {price_cols[0]}")
        if margin_cols:
            rules.append(f"Margin column: {margin_cols[0]}")

        # CAST rules
        if "final_cost" in col_names:
            rules.append("final_cost is STRING — CAST(final_cost AS FLOAT64) before arithmetic")
        if "currency_exchange_rate" in col_names:
            rules.append("currency_exchange_rate is STRING — CAST(currency_exchange_rate AS FLOAT64)")

        # Segment / LOB
        if "sow_final_org_scale" in col_names:
            rules.append("Customer segment column: SoW_final_org_scale")
        if "vendor_lob" in col_names:
            rules.append("Vendor LOB column: vendor_lob")

        rules.append("Always use SAFE_DIVIDE(a, b) instead of a / b")
        rules.append("ROUND monetary/percentage columns to 2 decimal places")
        rules.append("Add LIMIT 200 unless the question asks for all rows")

        return rules

    # ── Step 5 + 6: Build schema text with glossary ───────────────────────────

    def build(self, force: bool = False) -> str:
        if self._schema and not force:
            return self._schema

        logger.info("[Schema] Building schema for %s", self.full_table)

        columns = self._get_columns()
        if not columns:
            raise RuntimeError(f"No columns found for {self.full_table}")

        # Batch-sample STRING columns
        logger.info("[Schema] Batch-sampling STRING columns...")
        string_cols = [col["column_name"] for col in columns if col["data_type"] == "STRING"]
        samples = self._sample_columns_batch(string_cols)

        # Example rows
        logger.info("[Schema] Fetching example rows...")
        example_rows = self._get_example_rows(n=2)

        # Build schema text
        lines = [
            f"Table: {self.full_table}",
            f"Total columns: {len(columns)}",
            "",
            "Columns (name  TYPE  [nullable]  e.g. sample_values):",
        ]

        for col in columns:
            name     = col["column_name"]
            dtype    = col["data_type"]
            nullable = " [nullable]" if col.get("is_nullable") == "YES" else ""
            sample   = ""
            if name in samples:
                sv = ", ".join(repr(v) for v in samples[name][:6])
                sample = f"  e.g. {sv}"
            lines.append(f"  {name:<40} {dtype}{nullable}{sample}")

        # Business rules
        rules = self._infer_business_rules(columns)
        lines.append("")
        lines.append("Business rules for correct SQL:")
        for rule in rules:
            lines.append(f"  * {rule}")

        # Business glossary
        lines.append("")
        lines.append(build_glossary_prompt())

        # Example rows
        if example_rows:
            lines.append("")
            lines.append("Example data rows (first 2):")
            for i, row in enumerate(example_rows, 1):
                non_null = {k: v for k, v in row.items() if v is not None and v != ""}
                preview = dict(list(non_null.items())[:15])
                lines.append(f"  Row {i}: {preview}")

        self._schema = "\n".join(lines)
        logger.info("[Schema] Schema built — %d columns, %d chars", len(columns), len(self._schema))
        return self._schema

    def refresh(self) -> str:
        self._schema = None
        return self.build(force=True)

    def column_names(self) -> list[str]:
        return [c["column_name"] for c in self._get_columns()]


# ── Module-level singleton ────────────────────────────────────────────────────

_instance: Optional[SchemaLoader] = None

def get_schema_loader() -> SchemaLoader:
    global _instance
    if _instance is None:
        _instance = SchemaLoader()
    return _instance
