from urllib.parse import urlparse

import pandas as pd


def format_loading_message(section: str, count: int) -> str:
    """Create a consistent loading message for dashboard sections."""
    noun = "stock" if count == 1 else "stocks"
    return f"Loading {section} for {count} selected {noun}..."


def format_loaded_message(section: str, count: int) -> str:
    """Create a consistent completion message for dashboard sections."""
    noun = "stock" if count == 1 else "stocks"
    return f"Loaded {section} for {count} selected {noun}."


def validate_selected_symbols(selected: list[str]) -> list[str]:
    """Keep all user-selected symbols while filtering obviously invalid entries."""
    return [
        s for s in selected
        if 1 <= len(s) <= 10 and s.replace("-", "").replace(".", "").isalnum()
    ]


def extract_base_url(url: str) -> str | None:
    """Return a normalized scheme+host base URL for a full URL or hostname."""
    if not isinstance(url, str):
        return None

    text = url.strip()
    if not text:
        return None

    if "://" not in text:
        text = f"https://{text.lstrip('/')}"

    parsed = urlparse(text)
    if not parsed.netloc:
        return None

    scheme = parsed.scheme or "https"
    return f"{scheme.lower()}://{parsed.netloc.lower()}"


def merge_resource_urls(existing: list[str] | None, candidates: list[str]) -> list[str]:
    """Merge resource URLs, keeping only unique normalized base URLs in order."""
    merged = list(existing or [])
    seen = set(merged)

    for candidate in candidates:
        base_url = extract_base_url(candidate)
        if base_url and base_url not in seen:
            merged.append(base_url)
            seen.add(base_url)

    return merged


def build_resource_about_markdown(resource_urls: list[str] | None) -> str:
    """Build markdown for the Streamlit 3-dot menu About dialog."""
    urls = [extract_base_url(url) or str(url).strip() for url in (resource_urls or [])]
    urls = [url for url in urls if url]

    if not urls:
        return (
            "### Resources Used\n"
            "Base URLs consumed during this dashboard session.\n\n"
            "No external resources recorded yet. Load one of the data tabs first."
        )

    links = "\n".join(f"- [{url}]({url})" for url in urls)
    return (
        "### Resources Used\n"
        "Base URLs consumed during this dashboard session.\n\n"
        f"{links}"
    )


def normalize_congress_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize congress-pressure columns across cached/older dataframe shapes."""
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    rename_map = {}
    if "Signal" not in out.columns and "Net Signal" in out.columns:
        rename_map["Net Signal"] = "Signal"
    if "Latest Date" in out.columns and "Latest Trade Date" not in out.columns:
        rename_map["Latest Date"] = "Latest Trade Date"
    if rename_map:
        out = out.rename(columns=rename_map)

    if "Signal" not in out.columns and {"Buys", "Sells"}.issubset(out.columns):
        net = out["Buys"].fillna(0).astype(int) - out["Sells"].fillna(0).astype(int)
        out["Signal"] = net.map(
            lambda n: "BUY PRESSURE" if n > 0 else "SELL PRESSURE" if n < 0 else "NEUTRAL"
        )

    defaults = {
        "Ticker": "",
        "Buys": 0,
        "Sells": 0,
        "Signal": "No Data",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    return out
