"""
bq/sql_generator.py
───────────────────
Generates and executes BigQuery SQL from natural language using Gemini.

Flow:
  question (str)
    → generate_with_retry(question)
    → SchemaLoader.build()           ← live schema + glossary
    → Gemini: schema + glossary + question → SQL
    → BigQuery executes SQL
    → on error: Gemini fixes SQL → retry

Auth: Vertex AI via ADC (same credentials as BigQuery)
"""

import re
import logging
from typing import Optional

from config import (
    GCP_PROJECT_ID, VERTEX_REGION, GEMINI_MODEL,
    SQL_MAX_ROWS, SQL_MAX_RETRIES, BQ_FULL_TABLE,
)

logger = logging.getLogger(__name__)


# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM = """You are a BigQuery SQL expert for a pricing data warehouse.
Given a live table schema (with a BUSINESS GLOSSARY) and a natural language question,
return exactly ONE valid GoogleSQL SELECT statement.

Rules:
- Use the fully-qualified table name exactly as shown in the schema
- BigQuery / GoogleSQL dialect only
- SELECT only — never INSERT, UPDATE, DELETE, DROP, CREATE, TRUNCATE
- Read the business rules AND the BUSINESS GLOSSARY carefully
- The glossary maps business terms to exact column names — ALWAYS use those mappings
- If schema says "NO SCD2 COLUMNS EXIST" — do NOT use db_rec_del_flag or db_rec_close_date
- Default time window: use the TIMESTAMP column with INTERVAL 90 DAY
- SAFE_DIVIDE(a, b) instead of a / b
- final_cost and currency_exchange_rate are STRING — CAST to FLOAT64 before arithmetic
- Flag columns (cost_override_flag, etc.) are BOOL — use = TRUE not = 'Y'
- ROUND monetary/percentage values to 2 decimal places
- LIMIT 200 unless the question asks for all rows
- For "rule type" questions → GROUP BY price_rule_source
- For "margin" questions → use final_price_margin
- For "quote win" questions → WHERE quote_key IS NOT NULL AND order_key IS NOT NULL
- Output ONLY the SQL — no markdown fences, no explanation, no comments"""

_PROMPT = """{schema}

Question: {question}

SQL:"""

_RETRY = """This SQL failed on BigQuery. Fix it. Return ONLY the corrected SQL.

Failed SQL:
{sql}

Error:
{error}

Schema (use exact column names — pay attention to the BUSINESS GLOSSARY):
{schema}

Corrected SQL:"""


# ── Generator ─────────────────────────────────────────────────────────────────

class DynamicSQLGenerator:

    def __init__(self, schema_loader):
        self.schema_loader = schema_loader
        self._client       = None

    def _get_client(self):
        if self._client:
            return self._client
        from google import genai
        logger.info(
            "[SQLGen] Vertex AI — project=%s location=%s model=%s",
            GCP_PROJECT_ID, VERTEX_REGION, GEMINI_MODEL,
        )
        self._client = genai.Client(
            vertexai=True, project=GCP_PROJECT_ID, location=VERTEX_REGION,
        )
        return self._client

    def _call_gemini(self, prompt: str) -> str:
        from google.genai import types as gt
        response = self._get_client().models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=gt.GenerateContentConfig(
                system_instruction=_SYSTEM,
                temperature=0.0,
            ),
        )
        raw = response.text.strip()
        raw = re.sub(r"^```(?:sql)?", "", raw, flags=re.IGNORECASE).strip()
        raw = re.sub(r"```$", "", raw).strip()
        return raw

    def generate_sql(self, question: str) -> str:
        schema = self.schema_loader.build()
        prompt = _PROMPT.format(schema=schema, question=question)
        logger.info("[SQLGen] Generating SQL for: %r", question[:100])
        sql = self._call_gemini(prompt)
        logger.info("[SQLGen] SQL (%d chars):\n%s", len(sql), sql[:600])
        return sql

    def _fix_sql(self, failed_sql: str, error: str) -> str:
        schema = self.schema_loader.build()
        prompt = _RETRY.format(sql=failed_sql, error=error, schema=schema)
        logger.info("[SQLGen] Fixing SQL — error: %s", error[:200])
        return self._call_gemini(prompt)

    def _execute_sql(self, sql: str) -> list[dict]:
        """Execute SQL via BigQuery and return list[dict]."""
        from google.cloud import bigquery
        import decimal, datetime

        def _sanitize(value):
            if isinstance(value, decimal.Decimal):
                return float(value)
            if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
                return value.isoformat()
            if isinstance(value, bytes):
                return value.hex()
            if isinstance(value, list):
                return [_sanitize(v) for v in value]
            if isinstance(value, dict):
                return {k: _sanitize(v) for k, v in value.items()}
            return value

        client = bigquery.Client(project=GCP_PROJECT_ID)
        job = client.query(sql)
        rows = [{k: _sanitize(v) for k, v in dict(row).items()} for row in job.result()]
        logger.info("[SQLGen] Query returned %d rows", len(rows))
        return rows

    def generate_and_run(self, question: str) -> dict:
        sql = self.generate_sql(question)
        try:
            rows = self._execute_sql(sql)
            return {
                "question":      question,
                "generated_sql": sql,
                "row_count":     len(rows),
                "results":       rows[:SQL_MAX_ROWS],
                "truncated":     len(rows) > SQL_MAX_ROWS,
                "retries":       0,
            }
        except Exception as e:
            logger.warning("[SQLGen] Query failed: %s", str(e)[:300])
            return {
                "question":      question,
                "generated_sql": sql,
                "error":         str(e),
                "row_count":     0,
                "results":       [],
            }

    def generate_with_retry(self, question: str) -> dict:
        result = self.generate_and_run(question)
        if "error" not in result:
            return result

        for attempt in range(1, SQL_MAX_RETRIES + 1):
            logger.info("[SQLGen] Retry %d/%d", attempt, SQL_MAX_RETRIES)
            fixed_sql = self._fix_sql(result["generated_sql"], result["error"])
            try:
                rows = self._execute_sql(fixed_sql)
                logger.info("[SQLGen] Retry %d OK — %d rows", attempt, len(rows))
                return {
                    "question":      question,
                    "generated_sql": fixed_sql,
                    "row_count":     len(rows),
                    "results":       rows[:SQL_MAX_ROWS],
                    "truncated":     len(rows) > SQL_MAX_ROWS,
                    "retries":       attempt,
                }
            except Exception as e:
                logger.warning("[SQLGen] Retry %d failed: %s", attempt, str(e)[:200])
                result["generated_sql"] = fixed_sql
                result["error"]         = str(e)

        logger.error("[SQLGen] All retries exhausted for: %r", question[:100])
        return result


# ── Module-level singleton ────────────────────────────────────────────────────

_instance: Optional[DynamicSQLGenerator] = None

def get_sql_generator() -> DynamicSQLGenerator:
    global _instance
    if _instance is None:
        from bq.schema_loader import get_schema_loader
        _instance = DynamicSQLGenerator(get_schema_loader())
    return _instance
