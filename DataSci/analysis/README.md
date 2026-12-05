# CCTV Insights from Scraped Data

Open `Test_parquet.ipynb`, select the **`dsde`** kernel, and click **Run All** to explore the enriched dataset, aggregation tables, visualizations, and insights presented in Thai.

The dataset analyzed in this run is `image_counts.parquet`, provided on November 28, 2026. It contains **60,230 images from 100 cameras**, collected between August 25–31, 2026, with 10 original source columns.

The enriched output contains **51 columns**, preserving all original columns and their values without modification.

## Re-running the Analysis

Run the following command in PowerShell from the project root directory.

The environment requires `pandas`, `numpy`, `pyarrow`, and `matplotlib`, along with the files in `data/external_data/processed`, `data/cctv_info.csv`, and `data/bronze_data/manifest.parquet`. The notebook also requires IPython/ipykernel.

```powershell
& "C:\Users\Victus\miniconda3\envs\dsde\python.exe" DataSci\analysis\scraped_insights.py --counts "C:\Users\Victus\Downloads\image_counts.parquet"
```

Alternatively, you can use the original dataset copy stored in the output directory:

```powershell
& "C:\Users\Victus\miniconda3\envs\dsde\python.exe" DataSci\analysis\scraped_insights.py --counts DataSci\analysis\outputs\cctv_20261128\input_image_counts.parquet
```

Use `--out <folder>` to save a new run in a separate directory.

The script validates the six-object-type schema and data joins. If required columns or external data are incomplete, the process stops and reports the reason.

## Output Files

All outputs are stored in `outputs/cctv_20261128/`.

| File | Purpose |
|---|---|
| `image_counts_enriched.parquet` | Image-level dataset with 51 columns for further analysis |
| `input_image_counts.parquet` | Original dataset copy with unchanged values |
| `data_dictionary.csv` | Formulas, definitions, data types, and null counts for all columns |
| `agg_daily.csv`, `agg_day_type.csv`, `agg_hourly.csv`, `agg_time_period.csv` | Daily and time-period comparisons |
| `agg_cameras.csv`, `agg_camera_day.csv`, `agg_camera_hour.csv` | Camera comparisons and daily/hourly details |
| `agg_rain.csv`, `agg_rain_band.csv`, `agg_roads.csv` | Rainfall and surrounding road analysis |
| `agg_rain_matched.csv`, `agg_weekend_matched.csv` | Matched-group comparisons, with at least 3 images per condition |
| `agg_coverage_daily.csv`, `agg_coverage_camera.csv`, `agg_coverage_camera_hour.csv` | Available and missing counting results compared with the Bronze image inventory |
| `agg_weather_grid_hour.csv`, `agg_weather_observed_daily.csv` | Weather summaries without double-counting rainfall |
| `agg_class_composition.csv`, `agg_bem_monthly.csv` | Object-type composition and monthly BEM travel context |
| `insights_th.txt`, `overview.png` | Key findings in Thai and summary visualization |
| `quality_report.json` | Row counts, total validation checks, and SHA-256 hash of the original dataset |

## Columns for Further Analysis

- `motor_vehicles_total = car + motor + truck + bus`: Total count of the four motorized vehicle types. The original `vehicles_total` formula remains `car + motor` to preserve the meaning of existing code.
- `motor_share_all`, `heavy_vehicle_share`: Motorcycle and heavy-vehicle (truck/bus) proportions. Values are set to `null` when no vehicles are detected because the denominator is zero.
- `time_period`, `is_commute_window`, `weekday_number`, `clock_day_night`: Time-based features using Thailand local time. Time-period boundaries are documented in the data dictionary.
- `rain_group`, `rain_band`: Rainfall categories based on precipitation during the image's corresponding hour. The `rain_band` intervals are predefined for analytical purposes.
- `relative_to_camera_mean`: Vehicle count relative to the average for the same camera. This is intended for retrospective EDA and is not a prediction-ready feature.
- Camera names and coordinates, calendar data, weather conditions, surrounding roads, and accident reports are integrated using join functions in `analyze_cctv.py`, which validate many-to-one relationships and preserve the original row count.

## Aggregate Interpretation

`mean_motor_vehicles = sum(motor_vehicles_total) / number of images`.

Aggregated proportions are calculated as the sum of numerators divided by the sum of denominators, rather than averaging image-level proportions directly.

Tables include image counts, camera counts, day counts, median, and P90 to provide additional context for interpretation.

Matched comparisons calculate the average for each condition within each group, then average the differences while assigning equal weight to every group.

- Rainfall comparisons match by camera + hour + day type.
- Weekday/weekend comparisons match by camera + hour.

Both methods describe associations, not causal relationships.

According to [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api), precipitation represents the accumulated rainfall during the hour preceding the timestamp. Therefore, an image captured at 07:35 uses the rainfall value at 08:00, while temperature uses the 07:00 value (definitions verified on November 28, 2026).

Rainfall is aggregated only once per grid-hour combination and summarized only for hours with available images, rather than representing 24-hour rainfall.

Vehicles appearing in multiple images may be the same vehicle. Therefore, total detections should not be interpreted as the number of vehicles passing through.

The results should not be used to rank traffic congestion because camera angles and fields of view differ. Detection accuracy also cannot be established from the image counts alone.

The `day_night` label is based on brightness, whereas analytical time periods are derived from timestamps.

Coverage is compared only against images collected through scraping. It does not verify whether scraping occurred continuously according to a complete schedule.

Images without counting results do not necessarily mean that no vehicles are present. Missing-data causes require further investigation using Silver-layer data and logs.

Additional external data sources and limitations are documented in `insights_th.txt` and `../../DataEngineer/README_external_data.md`.

The Excel outputs in `outputs/cctv_aug2026/` belong to the previous dataset and are not the results of this 60,230-image analysis.

## Code Validation

Run the following command to execute the unit tests:

```powershell
& "C:\Users\Victus\miniconda3\envs\dsde\python.exe" -m unittest discover -s DataSci\analysis -p "test_scraped_insights.py" -v
```

The test suite covers:

- Object-type aggregation.
- Division-by-zero handling.
- Aggregated proportion calculations.
- Time and rainfall boundaries.
- Matched-group comparisons.
- Missing images.
- Duplicate or incomplete lookup joins.

The actual execution also validates aggregate totals across all image-level tables and reads the Parquet output back to verify that the original values remain unchanged.