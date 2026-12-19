"""Turn the raw downloads into two tidy tables.

* data/processed/sites.parquet   one row per counting station, with location features
* data/processed/hourly.parquet  one row per station and hour, with count and weather

Usage:
    python -m bikecast.assemble [--skip-weather]
"""

from __future__ import annotations

import argparse

import geopandas as gpd
import pandas as pd

from bikecast import config, weather
from bikecast.download import monthly_files

BELGIAN_LAMBERT = "EPSG:31370"


# ---------------------------------------------------------------- counts
def read_month(path) -> pd.DataFrame:
    """Read one AWV month file and aggregate 15-minute readings to hours.

    Both directions are added together. An hour is only kept when none of its
    readings is missing. A plain sum would turn an offline counter into
    "0 cyclists", which is wrong and biases the model towards zero.
    """
    raw = pd.read_csv(
        path,
        header=None,
        names=["site_id", "direction", "type", "start", "end", "count"],
        usecols=["site_id", "type", "start", "count"],
        parse_dates=["start"],
    )
    raw = raw[raw["type"] == "FIETSERS"]
    raw["timing"] = raw["start"].dt.floor("h")
    raw["missing"] = raw["count"].isna()
    hourly = raw.groupby(["site_id", "timing"], as_index=False).agg(
        bicycle_count=("count", "sum"), n_missing=("missing", "sum")
    )
    return hourly[hourly["n_missing"] == 0].drop(columns="n_missing")


def load_counts(first: str, last: str) -> pd.DataFrame:
    parts = []
    for name in monthly_files(first, last):
        print(f"  {name}")
        parts.append(read_month(config.RAW_DIR / name))
    counts = pd.concat(parts, ignore_index=True)
    return counts.drop_duplicates(["site_id", "timing"]).sort_values(["site_id", "timing"]).reset_index(drop=True)


# ---------------------------------------------------------------- sites
def load_sites() -> gpd.GeoDataFrame:
    sites = pd.read_csv(
        config.RAW_DIR / "sites.csv",
        header=None,
        names=["site_id", "site_nr", "lon", "lat", "name", "domain", "road", "district", "municipality", "interval", "active_from"],
    )
    sites = sites[["site_id", "lat", "lon", "name", "municipality"]].drop_duplicates("site_id")
    return gpd.GeoDataFrame(
        sites, geometry=gpd.points_from_xy(sites["lon"], sites["lat"]), crs="EPSG:4326"
    ).to_crs(BELGIAN_LAMBERT)


def _nearest_distance(sites: gpd.GeoDataFrame, points: gpd.GeoDataFrame) -> pd.Series:
    joined = gpd.sjoin_nearest(sites[["geometry"]], points[["geometry"]], how="left", distance_col="d")
    return joined.groupby(level=0)["d"].min().reindex(sites.index)


def _count_within(sites: gpd.GeoDataFrame, points: gpd.GeoDataFrame, radius: float) -> pd.Series:
    buffers = sites[["geometry"]].copy()
    buffers["geometry"] = buffers.buffer(radius)
    joined = gpd.sjoin(points[["geometry"]], buffers, predicate="within", how="inner")
    return joined.groupby("index_right").size().reindex(sites.index, fill_value=0).astype(int)


def site_features(sites: gpd.GeoDataFrame) -> pd.DataFrame:
    schools = pd.read_csv(config.RAW_DIR / "schools.csv", sep=";", usecols=["schoolnummer", "lx", "ly"])
    schools = schools.dropna().drop_duplicates("schoolnummer")
    schools = gpd.GeoDataFrame(schools, geometry=gpd.points_from_xy(schools["lx"], schools["ly"]), crs=BELGIAN_LAMBERT)

    stations = pd.read_csv(config.RAW_DIR / "stations.csv", usecols=["longitude", "latitude"]).drop_duplicates()
    stations = gpd.GeoDataFrame(
        stations, geometry=gpd.points_from_xy(stations["longitude"], stations["latitude"]), crs="EPSG:4326"
    ).to_crs(BELGIAN_LAMBERT)

    sectors = gpd.read_file(config.RAW_DIR / "sectors.geojson")[["cd_sector", "geometry"]].to_crs(BELGIAN_LAMBERT)
    pop = pd.read_excel(
        config.RAW_DIR / "population_sectors.xlsx",
        usecols=["CD_SECTOR", "TOTAL", "OPPERVLAKKTE IN HM²"],
        dtype={"CD_SECTOR": str},
    ).rename(columns={"CD_SECTOR": "cd_sector", "TOTAL": "population", "OPPERVLAKKTE IN HM²": "area_hm2"})
    pop["pop_density_km2"] = pop["population"] / (pop["area_hm2"] * 0.01)

    out = sites.copy()
    out["distance_to_nearest_school"] = _nearest_distance(out, schools)
    for r in (250, 500, 1000):
        out[f"number_of_schools_within_{r}m"] = _count_within(out, schools, r)
    out["distance_to_nearest_station"] = _nearest_distance(out, stations)
    for r in (1000, 2000):
        out[f"number_of_stations_within_{r}m"] = _count_within(out, stations, r)

    out = gpd.sjoin(out, sectors, how="left", predicate="within").drop(columns="index_right")
    out = out.merge(pop[["cd_sector", "pop_density_km2"]], on="cd_sector", how="left")
    return pd.DataFrame(out.drop(columns=["geometry", "cd_sector"]))


# ---------------------------------------------------------------- weather
def add_weather(counts: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    parts = []
    span = counts.groupby("site_id")["timing"].agg(["min", "max"])
    for site_id, row in sites.set_index("site_id").loc[span.index].iterrows():
        parts.append(weather.site_history(site_id, row["lat"], row["lon"], span.loc[site_id, "min"], span.loc[site_id, "max"]))
    w = weather.align_to_counts(pd.concat(parts, ignore_index=True))
    return counts.merge(w, on=["site_id", "timing"], how="left")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", default=config.FIRST_MONTH)
    p.add_argument("--last", default=config.LAST_MONTH)
    p.add_argument("--skip-weather", action="store_true", help="for quick tests without the API")
    p.add_argument("--legacy-weather-cache", help="folder with the course project's weather_cache CSV files")
    a = p.parse_args()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if a.legacy_weather_cache:
        print(f"Imported cached weather for {weather.import_legacy_cache(a.legacy_weather_cache)} stations")

    print("Sites and location features")
    sites = site_features(load_sites())

    print("Counts")
    counts = load_counts(a.first, a.last)
    sites = sites[sites["site_id"].isin(counts["site_id"].unique())]  # drop stations without any counts
    sites.to_parquet(config.SITES_TABLE, index=False)

    if not a.skip_weather:
        print("Weather")
        counts = add_weather(counts, sites)
    counts.to_parquet(config.HOURLY_TABLE, index=False)
    print(f"Saved {len(counts):,} station-hours for {counts['site_id'].nunique()} stations")


if __name__ == "__main__":
    main()
