import time
from pathlib import Path
import pandas as pd
import requests

OUT_DIR = Path("data/raw/climate")
OUT_DIR.mkdir(parents=True, exist_ok=True)

REQUIRED_COLS = [
    "T2M",
    "WS50M",
    "ALLSKY_SFC_SW_DWN",
    "PRECTOTCORR",
    "RH2M",
    "PS",
    "T2MDEW",
]
PARAMS = ",".join(REQUIRED_COLS)

YEARS = [
    (2020, "20200101", "20201231"),
    (2021, "20210101", "20211231"),
    (2022, "20220101", "20221231"),
    (2023, "20230101", "20231231"),
    (2024, "20240101", "20241231"),
    (2025, "20250101", "20251231"),
    (2026, "20260101", "20261223"),
]

# 20 nodes: 14 Europe (ENTSO-E) + 4 Brazil (ONS/CCEE) + 2 OOD (US_TX, AU_NSW)
# 20 nodes: 14 Europe (ENTSO-E) + 4 Brazil (ONS/CCEE) + 2 OOD (US_TX, AU_NSW)
NODES = {
    # --- Europe (ENTSO-E: 14 nodes) ---
    "DE_LU": (51.1657, 10.4515),    # Germany / Luxembourg
    "FR": (46.2276, 2.2137),        # France
    "ES": (40.4637, -3.7492),       # Spain
    "NO_2": (58.97, 5.7331),        # Norway (southern zone, NO2)
    "PT": (39.3999, -8.2245),       # Portugal
    "IT_NORD": (45.4642, 9.19),     # Italy (North)
    "NL": (52.1326, 5.2913),        # Netherlands
    "BE": (50.5039, 4.4699),        # Belgium
    "PL": (51.9194, 19.1451),       # Poland
    "DK_1": (56.1629, 9.5018),      # Denmark (West, DK1)
    "AT": (47.5162, 14.5501),       # Austria
    "CH": (46.8182, 8.2275),        # Switzerland
    "SE_3": (59.3293, 18.0686),     # Sweden (Stockholm, SE3)
    "CZ": (49.8175, 15.473),        # Czech Republic

    # --- Brazil (ONS/CCEE: 4 subsystems) ---
    "BR_SE": (-22.9068, -43.1729),  # Brazil - Southeast / Centre-West
    "BR_S": (-25.4284, -49.2733),   # Brazil - South
    "BR_NE": (-8.0476, -34.877),    # Brazil - Northeast
    "BR_N": (-1.4558, -48.4902),    # Brazil - North

    # --- Out-of-distribution / OOD (2 nodes) ---
    "US_TX": (31.9686, -99.9018),   # United States - Texas (ERCOT)
    "AU_NSW": (-33.8688, 151.2093), # Australia - New South Wales (AEMO/NEM)
}


def fetch_nasa_power(node_id: str, lat: float, lon: float) -> pd.DataFrame:
    dfs = []
    for year, start, end in YEARS:
        url = (
            "https://power.larc.nasa.gov/api/temporal/hourly/point"
            f"?parameters={PARAMS}"
            f"&community=RE"
            f"&longitude={lon}&latitude={lat}"
            f"&start={start}&end={end}"
            f"&format=JSON&time-standard=UTC"
        )
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(
                f"{node_id} ({year}) -> HTTP {r.status_code}: {r.text[:200]}"
            )
        data = r.json()["properties"]["parameter"]
        df_y = pd.DataFrame(data)
        df_y.index = pd.to_datetime(df_y.index, format="%Y%m%d%H", utc=True)
        df_y.index.name = "timestamp_utc"
        dfs.append(df_y)
        time.sleep(0.5)  # avoid the API rate limit

    df = pd.concat(dfs).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df


def main():
    for node_id, (lat, lon) in NODES.items():
        out_file = OUT_DIR / f"{node_id}_2020_2026.parquet"

        if out_file.exists():
            try:
                existing = pd.read_parquet(out_file)
                if all(col in existing.columns for col in REQUIRED_COLS):
                    print(f"[OK] {node_id} already complete ({len(existing)} hours), skipping...")
                    continue
                else:
                    print(f"[UPDATE] {node_id} exists but lacks new variables. Downloading again...")
            except Exception:
                print(f"[UPDATE] {node_id} is corrupted. Downloading again...")

        print(f"Downloading {node_id} (lat={lat}, lon={lon})...")
        try:
            df = fetch_nasa_power(node_id, lat, lon)
            df.to_parquet(out_file)
            print(f"  [SAVED] {out_file} ({len(df)} hours)")
        except Exception as e:
            print(f"  [ERROR] {node_id}: {e}")


if __name__ == "__main__":
    main()
