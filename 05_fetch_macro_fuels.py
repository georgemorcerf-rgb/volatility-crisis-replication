import time
from pathlib import Path
import requests
import pandas as pd

START_DATE = "2020-01-01"
END_DATE = "2026-12-24"

OUT_DIR = Path("data/raw/macro")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_yfinance_series() -> pd.DataFrame:
    """Download daily fuel prices, a carbon proxy and exchange rates with yfinance.
    Install with: pip install yfinance
    """
    out_file = OUT_DIR / "macro_fuels_fx_yfinance.parquet"
    if out_file.exists():
        print(f"[OK] {out_file.name} already exists, skipping...")
        return pd.read_parquet(out_file)

    try:
        import yfinance as yf
    except ImportError:
        print(
            "\n[WARNING] The 'yfinance' library is not installed.\n"
            "Run in the terminal: pip install yfinance\n"
            "Then run this script again."
        )
        return pd.DataFrame()

    tickers = {
        "brent_usd": "BZ=F",        # Brent crude (futures)
        "henry_hub_usd": "NG=F",    # US natural gas (Henry Hub)
        "ttf_eur": "TTF=F",         # European natural gas (TTF)
        "eu_ets_proxy": "KRBN",     # ETF used as a global / EU ETS carbon-credit proxy
        "eur_usd": "EURUSD=X",      # EUR -> USD exchange rate
        "brl_usd": "BRL=X",         # USD/BRL (note: inverse of BRL/USD, handled below)
        "aud_usd": "AUDUSD=X",      # AUD -> USD exchange rate (for Australia, AEMO)
        "vix_index": "^VIX",        # global financial stress index
    }

    series_dict = {}
    for col_name, ticker in tickers.items():
        print(f"  [yfinance] Downloading {col_name} ({ticker})...")
        try:
            df_t = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                progress=False,
                auto_adjust=True,
            )
            if df_t.empty:
                print(f"    [WARNING] No data returned for {ticker}")
                continue
            close = df_t["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close.index = pd.to_datetime(close.index, utc=True)
            close.index.name = "timestamp_utc"
            series_dict[col_name] = close
            time.sleep(0.5)
        except Exception as e:
            print(f"    [ERROR] {ticker}: {e}")

    if not series_dict:
        return pd.DataFrame()

    df_yf = pd.concat(series_dict, axis=1).sort_index()
    # make sure brl_usd is really USD per 1 BRL if preferred, keeping usd_brl explicit
    if "brl_usd" in df_yf.columns:
        df_yf = df_yf.rename(columns={"brl_usd": "usd_brl"})
        df_yf["brl_usd"] = 1.0 / df_yf["usd_brl"]

    df_yf.to_parquet(out_file)
    print(f"[SAVED] {out_file} ({len(df_yf)} days | {len(df_yf.columns)} series)")
    return df_yf


def fetch_bcb_sgs(series_code: int, col_name: str) -> pd.Series:
    """Download a daily official series from the Central Bank of Brazil (SGS); no key needed.
    Examples: 1 = PTAX dollar (ask), 11 = Selic rate (% per day)
    """
    start_br = pd.to_datetime(START_DATE).strftime("%d/%m/%Y")
    end_br = pd.to_datetime(END_DATE).strftime("%d/%m/%Y")
    url = (
        f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{series_code}/dados"
        f"?formato=json&dataInicial={start_br}&dataFinal={end_br}"
    )
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data = response.json()
    if not data:
        return pd.Series(dtype="float64", name=col_name)

    df = pd.DataFrame(data)
    df["timestamp_utc"] = pd.to_datetime(df["data"], format="%d/%m/%Y", utc=True)
    df[col_name] = pd.to_numeric(df["valor"].str.replace(",", "."), errors="coerce")
    return df.set_index("timestamp_utc")[col_name].sort_index()


def fetch_bcb_macro() -> pd.DataFrame:
    out_file = OUT_DIR / "macro_bcb_brazil.parquet"
    if out_file.exists():
        print(f"[OK] {out_file.name} already exists, skipping...")
        return pd.read_parquet(out_file)

    bcb_series = {
        "bcb_usd_brl_ptax": 1,   # PTAX dollar, ask
        "bcb_selic_daily": 11,   # daily Selic rate
    }

    parts = []
    for name, code in bcb_series.items():
        print(f"  [BCB SGS] Downloading {name} (code {code})...")
        try:
            s = fetch_bcb_sgs(code, name)
            if not s.empty:
                parts.append(s)
            time.sleep(0.5)
        except Exception as e:
            print(f"    [BCB ERROR] {name}: {e}")

    if not parts:
        return pd.DataFrame()

    df_bcb = pd.concat(parts, axis=1).sort_index()
    df_bcb.to_parquet(out_file)
    print(f"[SAVED] {out_file} ({len(df_bcb)} days | {len(df_bcb.columns)} series)")
    return df_bcb


if __name__ == "__main__":
    print("=== Collecting fuels, carbon, FX and VIX (yfinance) ===")
    df_yf = fetch_yfinance_series()

    print("\n=== Collecting Brazilian macro controls (BCB SGS) ===")
    df_bcb = fetch_bcb_macro()

    # merge everything into one daily UTC table (ready for merge_asof / ffill in the panel script)
    dfs = [d for d in (df_yf, df_bcb) if not d.empty]
    if dfs:
        df_all = pd.concat(dfs, axis=1).sort_index()
        df_all = df_all.ffill()  # fill holidays and weekends with the last valid close
        consolidated = OUT_DIR / "macro_fuels_all_2020_2026.parquet"
        df_all.to_parquet(consolidated)
        print(f"\n[MERGED] {consolidated} ({len(df_all)} days | {len(df_all.columns)} variables)")
