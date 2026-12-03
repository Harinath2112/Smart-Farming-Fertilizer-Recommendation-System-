# Weekly Agricultural & Supply Note — Western Maharashtra Input & Crop Outlook

**Prepared for:** Consolidated Food Co (CFCO) — Supply Chain & Market Analytics  
**Report Date:** `2026-12-03`  
**Coverage:** 5 Districts (`Kolhapur`, `Satara`, `Sangli`, `Solapur`, `Pune`), 4,513 standardized soil-climate-crop observations (`data/processed/smart_farming_cleaned.csv`)

---

## 1. Executive Summary & Observed Supply Signals
- **High Regional Concentration in Water- & Nutrient-Intensive Crops:** Across the 4,513 standardized field observations, **Sugarcane (1,010 rows, 22.38%)**, **Wheat (859 rows, 19.03%)**, and **Cotton (650 rows, 14.40%)** account for **55.82%** of all recorded crop allocations.
- **Fertilizer Demand Concentration (Procurement Risk):** The top 3 inputs—**Urea (30.22%, n=1,364)**, **DAP (14.78%, n=667)**, and **MOP (12.65%, n=571)**—drive **57.66%** of total fertilizer recommendations, and the top 5 (adding **19:19:19 NPK** at 10.64% and **SSP** at 9.24%) account for **77.53%** of total demand.

## 2. Key Drivers Observed in the Data
1. **Rainfall & Moisture Gradient Across Districts:**
   - **Pune** records the highest mean rainfall (**1,026.51 mm**, avg temp **27.18 °C**) and is heavily skewed toward **Sugarcane** (**51.15%** of Pune observations, avg NPK **340.00**, avg rainfall **1,242.86 mm**).
   - **Satara** follows at **903.30 mm** mean rainfall, led by **Sugarcane (34.30%)** and **Rice (22.50%, avg rainfall 1,240.00 mm)**.
   - **Solapur** is the driest and most alkaline district (**697.88 mm** avg rainfall, **7.12** avg pH), with lower average total NPK (**187.14**) and higher share of drought-tolerant **Cotton (17.68%)** and **Wheat (17.68%)** alongside **Sugarcane (24.75%)**.
   - **Kolhapur** (largest sample, **n=1,430**) is led by **Cotton (33.57%)** and **Wheat (30.70%)**, while **Sangli** (**n=897**) shows a balanced mix of **Maize (19.51%)**, **Sugarcane (19.51%)**, **Grapes (13.94%)**, **Jowar (13.94%)**, and **Wheat (13.94%)**.
2. **Nutrient Intensity & Input Logistics:**
   - **Sugarcane** and **Grapes** exhibit the highest total NPK requirements (e.g., Satara Sugarcane avg NPK **345.00**, Pune Sugarcane **340.00**, Sangli Grapes **270.00**), creating localized peak demand for **Urea**, **DAP**, and **MOP** ahead of monsoon/planting windows.
   - **504 rows (11.17%)** were flagged as IQR statistical outliers (primarily high Potassium/Rainfall observations in Sugarcane and Grapes), which represent genuine high-input agronomic regimes rather than data errors, but warrant buffer-stock planning for specialty potash/water-intensive corridors.

## 3. What Remains Uncertain (Explicit Limitations & Risks)
- **No Native Time-Series / Yield Volume Column:** The underlying dataset is cross-sectional (soil N-P-K, pH, rainfall, temperature, crop, fertilizer) without transaction timestamps, harvested tonnage, or farmgate/wholesale prices. Observed shares reflect **observation counts in the dataset**, not verified regional acreage or tonnage.
- **Seasonal & Monsoon Timing Risk:** Mean rainfall figures do not capture intra-seasonal dry spells or delayed monsoon onset, which can shift planting from Sugarcane/Rice toward Jowar/Maize or alter top-dressing Urea schedules.
- **Out-of-Region Generalization:** In our unshuffled sequential 80/20 holdout test, model accuracy dropped sharply compared to stratified 80/20 (Crop: **50.06%** vs. **99.67%**; Fertilizer: **39.98%** vs. **83.61%**), confirming strong district/batch distribution shift. Models trained on these 5 districts should **not** be extrapolated to new geographies without local soil-climate calibration.
- **Price & Logistics Volatility:** Global DAP/MOP import parity prices, domestic fertilizer subsidy timing, and rural last-mile transport bottlenecks are external to this dataset and must be monitored alongside agronomic demand signals.
