"""
SmartFarm Kenya: build a county-year dataset for the supplied maize records.

Required files in the same folder as this script:
  - maize_production.csv.csv
  - kenya-rainfall-by-admin-monthly-series.csv

Optional file:
  - kenya-climate-heat-indices-by-admin.csv
    (saved as a separate climate-normal reference table; it is NOT treated as
    2022/2023 annual temperature observations).

Downloads:
  - Annual county rainfall: sum of 12 monthly CHIRPS county estimates.
  - County interior representative points: geoBoundaries Kenya ADM1 GeoJSON.
  - Annual temperature: NASA POWER daily T2M at each representative point.
  - National fertilizer indicator: World Bank AG.CON.FERT.ZS.

Install:
  python -m pip install pandas requests shapely

Run from the project folder:
  python build_smartfarm_dataset_fixed.py

Important limitations:
  - CHIRPS county rainfall is a gridded estimate, not a rain-gauge reading.
  - NASA POWER temperature is sampled at one representative point per county,
    not an area-weighted county average.
  - Fertilizer is a NATIONAL indicator and is repeated across counties for a
    given year. It is not county-level fertilizer use.
  - Do not use actual production or harvested area as predictors for a
    pre-harvest yield prediction; that would cause target leakage.
"""

from pathlib import Path
import os

# Set numerical-library thread limits before pandas/numpy are imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import time
import requests
import pandas as pd
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
MAIZE_FILE = HERE / "maize_production.csv.csv"
RAIN_FILE = HERE / "kenya-rainfall-by-admin-monthly-series.csv"
CLIMATE_FILE = HERE / "kenya-climate-heat-indices-by-admin.csv"

YEARS = [2022, 2023]
GEOBOUNDARIES_API = "https://www.geoboundaries.org/api/current/gbOpen/KEN/ADM1/"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
WB_URL = (
    "https://api.worldbank.org/v2/country/KEN/indicator/AG.CON.FERT.ZS"
    "?date=2022:2023&format=json&per_page=100"
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "SmartFarm-Kenya-student-research/1.1"})


def clean_county(values):
    return (
        values.astype(str).str.strip().str.lower()
        .str.replace("&", "and", regex=False)
        .str.replace(r"\s+", " ", regex=True)
    )


def load_maize():
    if not MAIZE_FILE.exists():
        raise FileNotFoundError(
            f"Missing {MAIZE_FILE.name}. Put it beside this script: {HERE}"
        )
    maize = pd.read_csv(MAIZE_FILE)
    required = {
        "county", "year", "area_harvested_ha",
        "production_tonnes", "yield_tonnes_per_ha"
    }
    missing = required - set(maize.columns)
    if missing:
        raise ValueError(f"Maize file is missing columns: {sorted(missing)}")
    maize["year"] = pd.to_numeric(maize["year"], errors="raise").astype(int)
    maize = maize[maize["year"].isin(YEARS)].copy()
    maize["county_key"] = clean_county(maize["county"])
    if maize.duplicated(["county_key", "year"]).any():
        raise ValueError("Duplicate county-year rows found in maize file.")
    if maize.empty:
        raise ValueError(f"No maize rows found for years {YEARS}.")
    return maize


def get_county_rainfall(maize):
    if not RAIN_FILE.exists():
        raise FileNotFoundError(
            f"Missing {RAIN_FILE.name}. Put your downloaded CHIRPS CSV beside this script."
        )

    print("Reading CHIRPS monthly county rainfall ...")
    raw = pd.read_csv(RAIN_FILE)
    needed = {"level", "layer", "name", "year", "month", "precip_mm"}
    if not needed.issubset(raw.columns):
        raise ValueError(
            "Rainfall CSV schema differs from expected fields. "
            f"Found columns: {list(raw.columns)}"
        )

    county_rows = raw[
        (raw["level"].astype(str).str.strip() == "1") &
        (raw["layer"].astype(str).str.lower().str.strip() == "adm1_counties")
    ].copy()
    if county_rows.empty:
        raise ValueError(
            "No county rows matched level=1 and layer=adm1_counties. "
            f"Observed levels: {raw['level'].dropna().unique().tolist()}; "
            f"layers: {raw['layer'].dropna().unique().tolist()}"
        )

    county_rows["year"] = pd.to_numeric(county_rows["year"], errors="coerce")
    county_rows["month"] = pd.to_numeric(county_rows["month"], errors="coerce")
    county_rows["precip_mm"] = pd.to_numeric(
        county_rows["precip_mm"], errors="coerce"
    )
    county_rows = county_rows[county_rows["year"].isin(YEARS)].copy()

    # Require exactly one valid value for each of the 12 months.
    grouped = county_rows.groupby(["name", "year"], dropna=False)
    result = grouped.agg(
        rainfall_mm=("precip_mm", lambda x: x.sum(min_count=12)),
        months_available=("month", "nunique"),
        valid_month_values=("precip_mm", "count"),
        records=("month", "size")
    ).reset_index()
    result = result[
        (result["months_available"] == 12) &
        (result["valid_month_values"] == 12) &
        (result["records"] == 12)
    ].copy()

    result = result.rename(columns={"name": "county"})
    result["county_key"] = clean_county(result["county"])
    result = result[["county", "county_key", "year", "rainfall_mm"]]

    expected = maize[["county", "county_key", "year"]].drop_duplicates()
    check = expected.merge(result, on=["county_key", "year"], how="left")
    missing = check[check["rainfall_mm"].isna()]
    if not missing.empty:
        print("WARNING: rainfall missing for these maize county-years:")
        print(missing[["county", "year"]].to_string(index=False))

    result.to_csv(HERE / "county_annual_rainfall_2022_2023.csv", index=False)
    print(f"Rainfall rows prepared: {len(result)}")
    return result


def load_county_points(maize):
    """
    Obtain Kenya ADM1 boundary geometries from geoBoundaries and calculate
    a point inside each county. Use centroid when it falls inside the polygon;
    otherwise use an interior representative point.
    """
    print("Downloading Kenya ADM1 boundaries from geoBoundaries ...")
    meta_response = SESSION.get(GEOBOUNDARIES_API, timeout=90)
    meta_response.raise_for_status()
    metadata = meta_response.json()
    geojson_url = metadata.get("simplifiedGeometryGeoJSON") or metadata.get("gjDownloadURL")
    if not geojson_url:
        raise RuntimeError(
            "geoBoundaries API response did not include a GeoJSON download URL."
        )

    geo_response = SESSION.get(geojson_url, timeout=180)
    geo_response.raise_for_status()
    geojson = geo_response.json()

    features = geojson.get("features", [])
    if not features:
        raise RuntimeError("geoBoundaries GeoJSON contains no features.")

    point_rows = []
    for feature in features:
        props = feature.get("properties", {})
        county_name = (
            props.get("shapeName") or props.get("shape_name") or
            props.get("name") or props.get("NAME_1")
        )
        geometry = feature.get("geometry")
        if not county_name or not geometry:
            continue

        polygon = shape(geometry)
        if polygon.is_empty:
            continue
        point = polygon.centroid
        if not polygon.contains(point):
            point = polygon.representative_point()

        point_rows.append({
            "county": str(county_name),
            "county_key": clean_county(pd.Series([county_name])).iloc[0],
            "latitude": float(point.y),
            "longitude": float(point.x),
            "coordinate_method": "geoBoundaries ADM1 interior point"
        })

    points = pd.DataFrame(point_rows)
    if points.empty:
        raise RuntimeError(
            "Could not read county names/geometries from geoBoundaries GeoJSON. "
            "Inspect its feature properties."
        )
    points = points.drop_duplicates("county_key")
    points = points[["county_key", "latitude", "longitude", "coordinate_method"]]

    wanted = maize[["county", "county_key"]].drop_duplicates()
    matched = wanted.merge(points, on="county_key", how="left")
    missing = matched[matched["latitude"].isna()]
    if not missing.empty:
        print("WARNING: no county boundary match for:")
        print(missing["county"].to_string(index=False))
    matched = matched.dropna(subset=["latitude", "longitude"]).copy()
    if matched.empty:
        raise RuntimeError("No maize counties matched geoBoundaries coordinates.")

    matched["county"] = matched["county"]
    matched.to_csv(HERE / "county_coordinate_points.csv", index=False)
    print(f"County coordinate points matched: {len(matched)}")
    return matched


def fetch_nasa_power_annual_mean(lat, lon, year):
    params = {
        "parameters": "T2M",
        "community": "AG",
        "longitude": float(lon),
        "latitude": float(lat),
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }
    response = SESSION.get(NASA_POWER_URL, params=params, timeout=180)
    response.raise_for_status()
    payload = response.json()
    try:
        values = payload["properties"]["parameter"]["T2M"]
    except (KeyError, TypeError):
        raise RuntimeError(
            f"NASA POWER response did not contain T2M for {lat}, {lon}, {year}: "
            f"{str(payload)[:500]}"
        )
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    series = series[series > -900]  # NASA POWER missing-data sentinel
    if series.empty:
        return None, 0
    return float(series.mean()), int(series.count())


def get_county_temperature(maize):
    # Reuse the completed NASA POWER download on reruns, so a temporary
    # World Bank outage does not force all 64 daily-data requests again.
    cache_file = HERE / "county_annual_temperature_2022_2023.csv"
    if cache_file.exists():
        cached = pd.read_csv(cache_file)
        required = {
            "county_key", "year", "mean_temperature_c",
            "valid_daily_values", "latitude", "longitude", "temperature_method"
        }
        expected = maize[["county_key", "year"]].drop_duplicates()
        if required.issubset(cached.columns):
            cached["year"] = pd.to_numeric(cached["year"], errors="coerce")
            check = expected.merge(
                cached[["county_key", "year"]].drop_duplicates(),
                on=["county_key", "year"], how="left", indicator=True
            )
            if (check["_merge"] == "both").all():
                print(
                    f"Using existing temperature file ({len(cached)} rows); "
                    "skipping repeat NASA POWER requests."
                )
                return cached

    points = load_county_points(maize)
    rows = []
    for _, row in points.iterrows():
        for year in YEARS:
            print(f"NASA POWER daily T2M: {row['county']} {year}")
            mean_c, n_days = fetch_nasa_power_annual_mean(
                row["latitude"], row["longitude"], year
            )
            rows.append({
                "county": row["county"],
                "county_key": row["county_key"],
                "year": year,
                "mean_temperature_c": mean_c,
                "valid_daily_values": n_days,
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "temperature_method": "NASA POWER daily T2M at county interior point"
            })
            time.sleep(0.25)

    temp = pd.DataFrame(rows)
    temp.to_csv(cache_file, index=False)
    print(f"Temperature rows prepared: {len(temp)}")
    return temp


def get_fertilizer():
    print("Downloading World Bank national fertilizer indicator ...")
    cache_file = HERE / "kenya_national_fertilizer_2022_2023.csv"

    # A previous successful download can be reused if it contains both years.
    if cache_file.exists():
        cached = pd.read_csv(cache_file)
        if {"year", "fertilizer_consumption_kg_per_ha_arable_land"}.issubset(cached.columns):
            cached["year"] = pd.to_numeric(cached["year"], errors="coerce")
            cached = cached[cached["year"].isin(YEARS)].copy()
            if set(cached["year"].astype(int)) == set(YEARS):
                print("Using existing World Bank fertilizer CSV; skipping API request.")
                return cached

    # HTTP 502 is usually a temporary gateway/service issue. Retry with
    # exponential backoff before reporting a clear error.
    urls = [
        WB_URL,
        "https://api.worldbank.org/v2/country/KEN/indicator/AG.CON.FERT.ZS"
        "?format=json&date=2022:2023&per_page=100",
    ]
    last_error = None
    payload = None

    for url in urls:
        for attempt in range(1, 6):
            try:
                response = SESSION.get(
                    url,
                    timeout=(20, 120),
                    headers={"Accept": "application/json"}
                )
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, list) or len(payload) < 2:
                    raise RuntimeError(
                        "World Bank returned an unexpected response format."
                    )
                if payload[1] is None:
                    raise RuntimeError(
                        "World Bank returned no fertilizer observations."
                    )
                last_error = None
                break
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                print(
                    f"World Bank request attempt {attempt}/5 failed: {exc}"
                )
                if attempt < 5:
                    time.sleep(min(5 * (2 ** (attempt - 1)), 60))
        if payload is not None:
            break

    if payload is None:
        raise RuntimeError(
            "Could not retrieve World Bank fertilizer data after retries. "
            "Your rainfall and temperature CSVs have already been saved. "
            "Try running this script again later; it will reuse the saved "
            "temperature CSV and retry only the fertilizer download. "
            f"Last error: {last_error}"
        )

    rows = []
    for rec in payload[1]:
        if rec.get("value") is not None:
            rows.append({
                "year": int(rec["date"]),
                "fertilizer_consumption_kg_per_ha_arable_land": float(rec["value"]),
                "indicator_code": "AG.CON.FERT.ZS",
                "geographic_level": "National"
            })

    fert = pd.DataFrame(rows)
    if fert.empty:
        raise RuntimeError("World Bank fertilizer indicator has no non-null values.")
    fert = fert[fert["year"].isin(YEARS)].sort_values("year")
    if set(fert["year"].astype(int)) != set(YEARS):
        raise RuntimeError(
            "World Bank did not return both 2022 and 2023. "
            f"Returned years: {fert['year'].tolist()}"
        )
    fert.to_csv(cache_file, index=False)
    return fert


def save_climate_normals_reference():
    """
    Preserve the supplied county climate-index file as a separate reference.
    Its tas_c_mean is not treated as a 2022 or 2023 annual observation.
    """
    if not CLIMATE_FILE.exists():
        print(f"Optional climate reference not found: {CLIMATE_FILE.name}")
        return
    climate = pd.read_csv(CLIMATE_FILE)
    if {"level", "layer", "name"}.issubset(climate.columns):
        climate = climate[
            (climate["level"].astype(str).str.strip() == "1") &
            (climate["layer"].astype(str).str.lower().str.strip() == "adm1_counties")
        ].copy()
    climate.to_csv(HERE / "county_climate_indices_reference.csv", index=False)
    print(
        "Saved county_climate_indices_reference.csv separately; "
        "these climate statistics are not annual 2022/2023 temperatures."
    )


def main():
    maize = load_maize()
    print(
        f"Maize input: {len(maize)} rows, {maize['county'].nunique()} counties, "
        f"years {sorted(maize['year'].unique().tolist())}"
    )

    save_climate_normals_reference()
    rainfall = get_county_rainfall(maize)
    temperature = get_county_temperature(maize)
    fertilizer = get_fertilizer()

    combined = maize.merge(
        rainfall[["county_key", "year", "rainfall_mm"]],
        on=["county_key", "year"], how="left", validate="one_to_one"
    )
    combined = combined.merge(
        temperature[[
            "county_key", "year", "mean_temperature_c",
            "valid_daily_values", "latitude", "longitude", "temperature_method"
        ]],
        on=["county_key", "year"], how="left", validate="one_to_one"
    )
    combined = combined.merge(
        fertilizer[["year", "fertilizer_consumption_kg_per_ha_arable_land"]],
        on="year", how="left", validate="many_to_one"
    )
    combined["fertilizer_geographic_level"] = "National; repeated by year"

    # Keep original columns and add environmental features.
    combined.drop(columns=["county_key"], inplace=True)
    output_file = HERE / "smartfarm_final_dataset_2022_2023.csv"
    combined.to_csv(output_file, index=False)

    audit = pd.DataFrame({
        "column": combined.columns,
        "missing_values": [combined[c].isna().sum() for c in combined.columns],
        "data_type": [str(combined[c].dtype) for c in combined.columns]
    })
    audit.to_csv(HERE / "download_audit.csv", index=False)

    print("\nFinished.")
    print(f"Final dataset saved to: {output_file}")
    print(f"Rows: {len(combined)}")
    print("\nPreview:")
    print(combined.head().to_string(index=False))
    print("\nMissing values:")
    print(combined.isna().sum().to_string())


if __name__ == "__main__":
    main()
