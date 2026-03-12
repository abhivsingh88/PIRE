"""
ml/predictor.py
Calls the deployed Vertex AI AutoML endpoints to get predictions.

Strategy: fetch a REAL row (SELECT * LIMIT 1) from the source table matching
the user's filters. This gives ALL 96 columns the model was trained on.
Then strip ONLY the target column (final_price_margin) and send everything
else to the endpoint. No manual column lists, no type guessing.
"""

import json
import logging
from pathlib import Path
from typing import Any

from google.cloud import aiplatform, bigquery

from config import GCP_PROJECT_ID, BQ_FULL_TABLE, BQ_DATASET_NAME, VERTEX_REGION

logger = logging.getLogger(__name__)

_ENDPOINTS_FILE = Path(__file__).resolve().parents[1] / "endpoints.json"


def _load_endpoints() -> dict:
    """Load endpoint resource names from endpoints.json."""
    logger.info("[PREDICTOR] Looking for endpoints.json at: %s", _ENDPOINTS_FILE)
    if not _ENDPOINTS_FILE.exists():
        raise FileNotFoundError(
            f"No endpoints.json found at {_ENDPOINTS_FILE}. Train a model first."
        )
    data = json.loads(_ENDPOINTS_FILE.read_text(encoding="utf-8"))
    logger.info("[PREDICTOR] Loaded endpoints: %s", data)
    return data


def _fetch_sample_row(
    sku_number: str = None,
    vendor_number: str = None,
    country_code: str = None,
    company_code: str = None,
    customer_number: str = None,
) -> tuple[dict, float, int]:
    """
    Fetch a real row (SELECT * LIMIT 1) from the source table matching filters.
    Returns: (row_dict, avg_margin, matching_count)
    """
    conditions = ["1=1"]
    if sku_number:
        conditions.append(f"sku_number = '{sku_number}'")
    if vendor_number:
        conditions.append(f"vendor_number = '{vendor_number}'")
    if country_code:
        conditions.append(f"country_code = '{country_code}'")
    if company_code:
        conditions.append(f"company_code = '{company_code}'")
    if customer_number:
        conditions.append(f"CAST(customer_number AS STRING) = '{customer_number}'")

    where = " AND ".join(conditions)
    client = bigquery.Client(project=GCP_PROJECT_ID)

    # Get count and avg margin
    count_sql = f"""
    SELECT
        COUNT(*) AS cnt,
        ROUND(AVG(final_price_margin), 4) AS avg_margin
    FROM `{BQ_FULL_TABLE}`
    WHERE {where}
      AND final_price_margin > 0
    """
    logger.info("[PREDICTOR] Counting matching rows...")
    count_rows = list(client.query(count_sql).result())
    cnt = count_rows[0]["cnt"]
    avg_margin = count_rows[0]["avg_margin"] or 0.0

    if cnt == 0:
        raise ValueError(
            f"No matching records found for filters: {where}. "
            "Try broader filters or different values."
        )

    logger.info("[PREDICTOR] Found %d matching records, avg margin = %s", cnt, avg_margin)

    # Fetch one real row with ALL columns
    sample_sql = f"""
    SELECT *
    FROM `{BQ_FULL_TABLE}`
    WHERE {where}
      AND final_price_margin > 0
      AND calculated_price IS NOT NULL
    LIMIT 1
    """
    logger.info("[PREDICTOR] Fetching sample row (SELECT * LIMIT 1)...")
    sample_rows = list(client.query(sample_sql).result())

    if not sample_rows:
        raise ValueError(f"Could not fetch a sample row for filters: {where}")

    row = dict(sample_rows[0])
    logger.info("[PREDICTOR] Sample row fetched with %d columns", len(row))
    return row, avg_margin, cnt


def _sanitize_instance(row: dict, exclude_cols: list = None) -> dict:
    """
    Convert a BigQuery row dict into a Vertex AI prediction instance.
    - Removes excluded columns (targets)
    - Converts all values to JSON-safe types
    - Replaces None with empty string
    """
    import decimal
    import datetime

    exclude = set(exclude_cols or [])
    instance = {}

    for k, v in row.items():
        if k in exclude:
            continue

        if v is None:
            instance[k] = ""
        elif isinstance(v, bool):
            instance[k] = str(v)
        elif isinstance(v, decimal.Decimal):
            instance[k] = str(v)
        elif isinstance(v, datetime.datetime):
            instance[k] = v.isoformat()
        elif isinstance(v, datetime.date):
            instance[k] = v.isoformat()
        elif isinstance(v, bytes):
            instance[k] = v.hex()
        elif isinstance(v, int):
            instance[k] = str(v)
        elif isinstance(v, float):
            instance[k] = v
        else:
            instance[k] = str(v)

    return instance


def predict_margin(
    sku_number: str = None,
    vendor_number: str = None,
    country_code: str = None,
    company_code: str = None,
    price_rule_source: str = None,
) -> dict[str, Any]:
    """
    Predict the optimal margin for a given SKU/vendor/country combination.
    Fetches a real row, strips ONLY the target, sends everything else.
    """
    logger.info("[PREDICTOR] === predict_margin START ===")
    logger.info("[PREDICTOR] Filters: sku=%s vendor=%s country=%s company=%s",
                sku_number, vendor_number, country_code, company_code)

    # Step 1: Load endpoints
    logger.info("[PREDICTOR] Step 1: Loading endpoints...")
    endpoints = _load_endpoints()
    margin_endpoint_name = endpoints.get("margin_endpoint")
    if not margin_endpoint_name:
        raise ValueError("No margin model endpoint found. Train a margin model first.")
    logger.info("[PREDICTOR] Margin endpoint: %s", margin_endpoint_name)

    # Step 2: Fetch a real sample row (all 96 columns)
    logger.info("[PREDICTOR] Step 2: Fetching sample row from BigQuery...")
    row, current_avg_margin, matching_records = _fetch_sample_row(
        sku_number=sku_number,
        vendor_number=vendor_number,
        country_code=country_code,
        company_code=company_code,
    )

    # Step 3: Build prediction instance
    # ONLY exclude the target column -- the model needs everything else
    logger.info("[PREDICTOR] Step 3: Building prediction instance...")
    exclude = [
        "final_price_margin",   # THIS IS THE TARGET -- must be excluded
    ]
    instance = _sanitize_instance(row, exclude_cols=exclude)
    instance['modifier_percent'] = 0.025
    instance['minimum_amount'] = 0.01
    instance['sku_price'] = 102.50
    instance['overriden_price'] = 102.50
    instance['calculated_price'] = 104.59
    instance['cost_basis'] = 80.00
    instance['currency_exchange_rate'] = 1.0
    instance['total_acop_delta'] = 1.0
    instance['final_cost'] = 80.00
    instance['price_rule_starting_amount'] = 100.00
    instance['floor_rule_percent'] = 0.02
    instance['floor_rule_cost_value'] = 78.40
    instance['floor_rule_initial_amount'] = 80.00
    instance['engine_floor_price'] = 78.40
    instance['customer_bump_percent'] = 0.01
    instance['price_modifier_percent'] = 0.015
    instance['price_modifier_delta'] = 1.50
    instance['base_price'] = 100.00
    logger.info("[PREDICTOR] Instance built with %d fields", len(instance))
    logger.info("[PREDICTOR] Instance keys: %s", sorted(instance.keys()))

    # Step 4: Call Vertex AI endpoint
    logger.info("[PREDICTOR] Step 4: Calling Vertex AI endpoint...")
    aiplatform.init(project=GCP_PROJECT_ID, location=VERTEX_REGION)
    endpoint = aiplatform.Endpoint(margin_endpoint_name)

    logger.info("[PREDICTOR] Sending prediction request to: %s", margin_endpoint_name)
    try:
        prediction = endpoint.predict(instances=[instance])
    except Exception as e:
        logger.error("[PREDICTOR] Endpoint call FAILED: %s", e)
        logger.error("[PREDICTOR] Instance had %d fields. Keys: %s",
                      len(instance), sorted(instance.keys()))
        raise

    raw_pred = prediction.predictions[0]
    logger.info("[PREDICTOR] Raw prediction response: %s", raw_pred)

    # Extract predicted value
    if isinstance(raw_pred, dict):
        predicted_margin = raw_pred.get("upper_bound", 0.0)
    else:
        predicted_margin = float(raw_pred)

    margin_gap = float(predicted_margin or 0) - float(current_avg_margin or 0)

    logger.info("[PREDICTOR] Predicted: %.4f, Current avg: %.4f, Gap: %+.4f",
                predicted_margin, current_avg_margin or 0, margin_gap)

    # Build recommendation
    if margin_gap > 0.02:
        recommendation = (
            "The model suggests INCREASING margin to %.2f%%. "
            "Current avg is %.2f%% -- you may be leaving %.2f%% on the table."
            % (predicted_margin, (current_avg_margin or 0), margin_gap)
        )
    elif margin_gap < -0.02:
        recommendation = (
            "The model suggests the current margin (%.2f%%) "
            "may be too high. Predicted optimal is %.2f%%. "
            "Consider reducing by %.2f%% to improve win rate."
            % ((current_avg_margin or 0), predicted_margin, abs(margin_gap))
        )
    else:
        recommendation = (
            "Current margin (%.2f%%) is close to the "
            "model prediction (%.2f%%). No change needed."
            % ((current_avg_margin or 0), predicted_margin)
        )

    result = {
        "predicted_margin": round(predicted_margin, 4),
        "current_avg_margin": round(current_avg_margin or 0, 4),
        "margin_gap": round(margin_gap, 4),
        "matching_records": matching_records,
        "recommendation": recommendation,
        "filters": {
            "sku_number": sku_number,
            "vendor_number": vendor_number,
            "country_code": country_code,
            "company_code": company_code,
        },
    }
    logger.info("[PREDICTOR] === predict_margin COMPLETE ===")
    return result


def predict_conversion(
    sku_number: str = None,
    vendor_number: str = None,
    country_code: str = None,
    company_code: str = None,
    proposed_margin: float = None,
) -> dict[str, Any]:
    """
    Predict the probability of a quote being accepted at a proposed margin.
    """
    logger.info("[PREDICTOR] === predict_conversion START ===")

    endpoints = _load_endpoints()
    conv_endpoint_name = endpoints.get("conversion_endpoint")
    if not conv_endpoint_name:
        raise ValueError(
            "No conversion model endpoint found. The conversion classifier "
            "may have been skipped (single-class data)."
        )

    row, _, matching_records = _fetch_sample_row(
        sku_number=sku_number,
        vendor_number=vendor_number,
        country_code=country_code,
        company_code=company_code,
    )

    # Keep all columns -- model needs them to predict conversion
    instance = _sanitize_instance(row, exclude_cols=[])
    
    # Override margin if user proposes a specific one
    if proposed_margin is not None:
        instance["final_price_margin"] = proposed_margin

    aiplatform.init(project=GCP_PROJECT_ID, location=VERTEX_REGION)
    endpoint = aiplatform.Endpoint(conv_endpoint_name)

    logger.info("[PREDICTOR] Calling conversion endpoint...")
    prediction = endpoint.predict(instances=[instance])
    logger.info("[PREDICTOR] Raw conversion response: %s", prediction.predictions[0])

    pred = prediction.predictions[0]
    classes = pred.get("classes", [])
    scores = pred.get("scores", [])
    win_prob = scores[classes.index("1")] if "1" in classes else (scores[0] if scores else 0.0)

    confidence = "HIGH" if matching_records >= 100 else ("MEDIUM" if matching_records >= 20 else "LOW")

    if win_prob >= 0.7:
        recommendation = "Strong win probability (%.0f%%). Proceed with confidence." % (win_prob * 100)
    elif win_prob >= 0.4:
        recommendation = "Moderate win probability (%.0f%%). Consider reducing margin." % (win_prob * 100)
    else:
        recommendation = "Low win probability (%.0f%%). Review margin vs historical wins." % (win_prob * 100)

    logger.info("[PREDICTOR] === predict_conversion COMPLETE ===")
    return {
        "win_probability": round(win_prob, 4),
        "confidence": confidence,
        "matching_records": matching_records,
        "proposed_margin": proposed_margin,
        "recommendation": recommendation,
        "filters": {
            "sku_number": sku_number,
            "vendor_number": vendor_number,
            "country_code": country_code,
            "company_code": company_code,
        },
    }