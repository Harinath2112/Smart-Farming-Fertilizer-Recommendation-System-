-- Relational Schema for Smart Farming & Agricultural Input Analytics
-- Compatible with SQLite 3 and standard ANSI SQL / PostgreSQL conventions.

DROP TABLE IF EXISTS fact_soil_crop_observations;
DROP TABLE IF EXISTS dim_districts;
DROP TABLE IF EXISTS dim_soil_types;
DROP TABLE IF EXISTS dim_crops;
DROP TABLE IF EXISTS dim_fertilizers;
DROP TABLE IF EXISTS data_quality_audit_log;

CREATE TABLE dim_districts (
    district_id INTEGER PRIMARY KEY AUTOINCREMENT,
    district_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_soil_types (
    soil_id INTEGER PRIMARY KEY AUTOINCREMENT,
    soil_color TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_crops (
    crop_id INTEGER PRIMARY KEY AUTOINCREMENT,
    crop_name TEXT NOT NULL UNIQUE
);

CREATE TABLE dim_fertilizers (
    fertilizer_id INTEGER PRIMARY KEY AUTOINCREMENT,
    fertilizer_name TEXT NOT NULL UNIQUE
);

CREATE TABLE fact_soil_crop_observations (
    record_id INTEGER PRIMARY KEY,
    ingest_date TEXT NOT NULL,
    district_name TEXT NOT NULL,
    soil_color TEXT NOT NULL,
    nitrogen REAL NOT NULL CHECK (nitrogen >= 0),
    phosphorus REAL NOT NULL CHECK (phosphorus >= 0),
    potassium REAL NOT NULL CHECK (potassium >= 0),
    ph REAL NOT NULL CHECK (ph >= 0 AND ph <= 14),
    rainfall_mm REAL NOT NULL CHECK (rainfall_mm >= 0),
    temperature_c REAL NOT NULL,
    crop TEXT NOT NULL,
    fertilizer TEXT NOT NULL,
    npk_total REAL NOT NULL,
    n_p_ratio REAL NOT NULL,
    n_k_ratio REAL NOT NULL,
    is_iqr_outlier INTEGER NOT NULL CHECK (is_iqr_outlier IN (0, 1)),
    is_zscore_outlier INTEGER NOT NULL CHECK (is_zscore_outlier IN (0, 1)),
    outlier_columns TEXT
);

CREATE INDEX idx_fact_district ON fact_soil_crop_observations (district_name);
CREATE INDEX idx_fact_crop ON fact_soil_crop_observations (crop);
CREATE INDEX idx_fact_fertilizer ON fact_soil_crop_observations (fertilizer);

CREATE TABLE data_quality_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_date TEXT NOT NULL,
    raw_row_count INTEGER NOT NULL,
    cleaned_row_count INTEGER NOT NULL,
    duplicates_removed INTEGER NOT NULL,
    nulls_found INTEGER NOT NULL,
    whitespace_standardized INTEGER NOT NULL,
    iqr_outlier_rows INTEGER NOT NULL,
    zscore_outlier_rows INTEGER NOT NULL
);
