-- SQL Audit & Analytical Queries for Smart Farming Supply-Chain Analytics
-- Each query is named with a `-- name: <query_name>` header so Python can execute
-- and verify every query individually.

-- name: check_standardization_whitespace
SELECT
    COUNT(*) AS non_trimmed_rows
FROM fact_soil_crop_observations
WHERE district_name != TRIM(district_name)
   OR soil_color != TRIM(soil_color)
   OR crop != TRIM(crop)
   OR fertilizer != TRIM(fertilizer);

-- name: check_agronomic_range_violations
SELECT
    COUNT(*) AS range_violation_rows
FROM fact_soil_crop_observations
WHERE ph < 3.5 OR ph > 9.5
   OR nitrogen < 0 OR phosphorus < 0 OR potassium < 0
   OR rainfall_mm < 0
   OR temperature_c < -10 OR temperature_c > 55;

-- name: check_exact_duplicates
SELECT
    district_name,
    soil_color,
    nitrogen,
    phosphorus,
    potassium,
    ph,
    rainfall_mm,
    temperature_c,
    crop,
    fertilizer,
    COUNT(*) AS duplicate_count
FROM fact_soil_crop_observations
GROUP BY
    district_name,
    soil_color,
    nitrogen,
    phosphorus,
    potassium,
    ph,
    rainfall_mm,
    temperature_c,
    crop,
    fertilizer
HAVING COUNT(*) > 1;

-- name: outlier_summary_by_crop
SELECT
    crop,
    COUNT(*) AS total_rows,
    SUM(is_iqr_outlier) AS iqr_outlier_rows,
    ROUND(SUM(is_iqr_outlier) * 100.0 / COUNT(*), 2) AS iqr_outlier_pct,
    SUM(is_zscore_outlier) AS zscore_outlier_rows
FROM fact_soil_crop_observations
GROUP BY crop
ORDER BY iqr_outlier_rows DESC, total_rows DESC;

-- name: district_agronomic_profile
SELECT
    district_name,
    COUNT(*) AS observation_count,
    ROUND(AVG(nitrogen), 2) AS avg_nitrogen,
    ROUND(AVG(phosphorus), 2) AS avg_phosphorus,
    ROUND(AVG(potassium), 2) AS avg_potassium,
    ROUND(AVG(ph), 2) AS avg_ph,
    ROUND(AVG(rainfall_mm), 2) AS avg_rainfall_mm,
    ROUND(AVG(temperature_c), 2) AS avg_temperature_c,
    ROUND(AVG(npk_total), 2) AS avg_npk_total
FROM fact_soil_crop_observations
GROUP BY district_name
ORDER BY observation_count DESC;

-- name: district_crop_rank_window
WITH district_crop_counts AS (
    SELECT
        district_name,
        crop,
        COUNT(*) AS obs_count,
        ROUND(AVG(npk_total), 2) AS avg_npk_total,
        ROUND(AVG(rainfall_mm), 2) AS avg_rainfall_mm
    FROM fact_soil_crop_observations
    GROUP BY district_name, crop
)
SELECT
    district_name,
    crop,
    obs_count,
    ROUND(obs_count * 100.0 / SUM(obs_count) OVER (PARTITION BY district_name), 2) AS district_share_pct,
    RANK() OVER (PARTITION BY district_name ORDER BY obs_count DESC) AS crop_rank_in_district,
    avg_npk_total,
    avg_rainfall_mm
FROM district_crop_counts
ORDER BY district_name, crop_rank_in_district;

-- name: fertilizer_demand_cumulative_window
WITH fert_counts AS (
    SELECT
        fertilizer,
        COUNT(*) AS demand_count,
        ROUND(AVG(nitrogen), 2) AS avg_n,
        ROUND(AVG(phosphorus), 2) AS avg_p,
        ROUND(AVG(potassium), 2) AS avg_k
    FROM fact_soil_crop_observations
    GROUP BY fertilizer
)
SELECT
    fertilizer,
    demand_count,
    ROUND(demand_count * 100.0 / SUM(demand_count) OVER (), 2) AS share_pct,
    ROUND(
        SUM(demand_count) OVER (
            ORDER BY demand_count DESC, fertilizer ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) * 100.0 / SUM(demand_count) OVER (),
        2
    ) AS cumulative_share_pct,
    avg_n,
    avg_p,
    avg_k
FROM fert_counts
ORDER BY demand_count DESC, fertilizer ASC;
