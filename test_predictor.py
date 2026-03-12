"""
test_prediction.py
Run from project root: python test_prediction.py

Tests the prediction pipeline end-to-end:
  1. Checks endpoints.json exists
  2. Loads the margin endpoint
  3. Fetches features from BigQuery for a sample SKU/vendor/country
  4. Calls the Vertex AI endpoint
  5. Prints the prediction result
"""

import json
import sys
import os
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

# Set Vertex AI env vars (same as main.py does)
import config
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "1")
os.environ.setdefault("GOOGLE_CLOUD_PROJECT", config.GCP_PROJECT_ID)
os.environ.setdefault("GOOGLE_CLOUD_LOCATION", config.VERTEX_REGION)


def main():
    print("=" * 60)
    print("  Prediction Test")
    print("=" * 60)

    # Step 1: Check endpoints.json
    endpoints_file = Path("endpoints.json")
    if not endpoints_file.exists():
        print("\n[ERROR] endpoints.json not found!")
        print("  Train a model first, then try again.")
        return

    endpoints = json.loads(endpoints_file.read_text())
    print(f"\n[1] endpoints.json found:")
    print(f"    Margin endpoint:     {endpoints.get('margin_endpoint', 'N/A')}")
    print(f"    Conversion endpoint: {endpoints.get('conversion_endpoint', 'N/A')}")

    # Step 2: Get a sample SKU/vendor/country from BQ to test with
    print(f"\n[2] Fetching a sample record from BigQuery...")
    from google.cloud import bigquery
    client = bigquery.Client(project=config.GCP_PROJECT_ID)

    sample_sql = f"""
        SELECT
            sku_number,
            vendor_number,
            country_code,
            company_code,
            ROUND(AVG(final_price_margin), 4) AS avg_margin,
            COUNT(*) AS record_count
        FROM `{config.BQ_FULL_TABLE}`
        WHERE created >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 90 DAY)
          AND final_price_margin > 0
          AND sku_number IS NOT NULL
          AND vendor_number IS NOT NULL
        GROUP BY sku_number, vendor_number, country_code, company_code
        HAVING record_count >= 10
        ORDER BY record_count DESC
        LIMIT 5
    """
    rows = list(client.query(sample_sql).result())
    if not rows:
        print("  [ERROR] No sample records found with enough history")
        return

    print(f"  Found {len(rows)} candidates. Using top one:")
    sample = dict(rows[0])
    print(f"    SKU:     {sample['sku_number']}")
    print(f"    Vendor:  {sample['vendor_number']}")
    print(f"    Country: {sample['country_code']}")
    print(f"    Company: {sample['company_code']}")
    print(f"    Avg margin (actual): {sample['avg_margin']}")
    print(f"    Records: {sample['record_count']}")

    # Step 3: Test margin prediction
    print(f"\n[3] Testing margin prediction...")
    try:
        from ml.predictor import predict_margin
        result = predict_margin(
            sku_number=str(sample['sku_number']),
            vendor_number=str(sample['vendor_number']),
            country_code=str(sample['country_code']),
            company_code=str(sample['company_code']),
        )
        print(f"    Predicted margin: {result['predicted_margin']:.4f}")
        print(f"    Current avg:     {result['current_avg_margin']:.4f}")
        print(f"    Gap:             {result['margin_gap']:+.4f}")
        print(f"    Records matched: {result['matching_records']}")
        print(f"    Recommendation:  {result['recommendation']}")
        print(f"\n    [OK] Margin prediction WORKS!")
    except Exception as e:
        print(f"    [ERROR] Margin prediction failed: {e}")
        import traceback
        traceback.print_exc()

    # Step 4: Test conversion prediction (only if endpoint exists)
    if endpoints.get("conversion_endpoint"):
        print(f"\n[4] Testing conversion prediction...")
        try:
            from ml.predictor import predict_conversion
            result = predict_conversion(
                sku_number=str(sample['sku_number']),
                vendor_number=str(sample['vendor_number']),
                country_code=str(sample['country_code']),
                proposed_margin=float(sample['avg_margin']),
            )
            print(f"    Win probability: {result['win_probability']:.2%}")
            print(f"    Confidence:      {result['confidence']}")
            print(f"    Recommendation:  {result['recommendation']}")
            print(f"\n    [OK] Conversion prediction WORKS!")
        except Exception as e:
            print(f"    [ERROR] Conversion prediction failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\n[4] Skipping conversion prediction (no endpoint - single-class data)")

    print("\n" + "=" * 60)
    print("  Test complete")
    print("=" * 60)


if __name__ == "__main__":
    main()