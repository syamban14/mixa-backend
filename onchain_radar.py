import logging
import threading
import time
from typing import Optional

import requests

_cache_lock = threading.Lock()
_macro_cache = {"ts": 0.0, "data": None}
_coin_cache = {}

CHAIN_MAP = {
    "ETH": "Ethereum",
    "SOL": "Solana",
    "BNB": "BSC",
    "TRX": "Tron",
    "AVAX": "Avalanche",
    "MATIC": "Polygon",
    "POL": "Polygon",
    "ADA": "Cardano",
    "SUI": "Sui",
    "TON": "TON",
    "ARB": "Arbitrum",
    "OP": "Optimism",
    "NEAR": "Near",
    "FTM": "Fantom",
}

WRAPPED_EQUIV = {
    "ETH": {"ETH", "WETH"},
    "BTC": {"BTC", "WBTC", "CBBTC"},
    "SOL": {"SOL", "WSOL"},
    "BNB": {"BNB", "WBNB"},
    "MATIC": {"MATIC", "WMATIC"},
    "POL": {"POL", "WPOL", "MATIC", "WMATIC"},
    "AVAX": {"AVAX", "WAVAX"},
}

TRACKED_CHAINS = set(CHAIN_MAP.values())


def _safe_ratio(buys: float, sells: float) -> float:
    if sells > 0:
        return round(buys / sells, 2)
    return 2.0 if buys > 0 else 1.0


def get_macro_onchain_snapshot(
    ttl_sec: int = 900,
    cached_only: bool = False,
    force_refresh: bool = False,
) -> dict:
    """
    Mengambil data on-chain makro (read-only, tanpa private key):
    - Alternative.me Crypto Fear & Greed Index
    - Mempool.space BTC Network Fee & Unconfirmed Tx Count
    - DefiLlama Chains TVL untuk jaringan utama
    """
    now = time.time()
    with _cache_lock:
        cached = _macro_cache.get("data")
        if cached is not None and not force_refresh:
            if cached_only or (now - _macro_cache.get("ts", 0.0)) < ttl_sec:
                return dict(cached)
        if cached_only and cached is None:
            return {
                "fear_greed_value": 50,
                "fear_greed_label": "Neutral",
                "btc_fastest_fee_sat": 0,
                "btc_mempool_tx_count": 0,
                "chain_tvl_usd": {},
                "macro_bias": "NEUTRAL",
                "summary": "Data on-chain makro belum dimuat (menunggu sinkronisasi).",
                "fetched_at": 0.0,
                "is_cached": True,
            }

    fg_val = 50
    fg_label = "Neutral"
    btc_fee = 0
    btc_mempool_tx = 0
    chain_tvl_usd = {}

    try:
        res = requests.get("https://api.alternative.me/fng/?limit=1", timeout=6)
        if res.ok:
            arr = (res.json() or {}).get("data") or []
            if arr:
                fg_val = int(arr[0].get("value", 50))
                fg_label = str(arr[0].get("value_classification") or "Neutral")
    except Exception as e:
        logging.debug(f"OnChain Fear&Greed skip: {e}")

    try:
        res_fee = requests.get("https://mempool.space/api/v1/fees/recommended", timeout=6)
        if res_fee.ok:
            btc_fee = int((res_fee.json() or {}).get("fastestFee", 0) or 0)
    except Exception as e:
        logging.debug(f"OnChain Mempool fee skip: {e}")

    try:
        res_mp = requests.get("https://mempool.space/api/mempool", timeout=6)
        if res_mp.ok:
            btc_mempool_tx = int((res_mp.json() or {}).get("count", 0) or 0)
    except Exception as e:
        logging.debug(f"OnChain Mempool count skip: {e}")

    try:
        res_llama = requests.get("https://api.llama.fi/v2/chains", timeout=6)
        if res_llama.ok:
            chains = res_llama.json() or []
            for ch in chains:
                name = str(ch.get("name") or "")
                if name in TRACKED_CHAINS:
                    chain_tvl_usd[name] = round(float(ch.get("tvl") or 0.0), 0)
    except Exception as e:
        logging.debug(f"OnChain DefiLlama skip: {e}")

    if fg_val >= 55:
        macro_bias = "BULLISH"
        bias_note = macro_bias
    elif fg_val <= 20:
        macro_bias = "CONTRARIAN_OPPORTUNITY"
        bias_note = "CONTRARIAN_OPPORTUNITY (zona akumulasi contrarian bila harga/BTC memantul; gunakan size 0.65x-0.85x, jangan veto buta)"
    elif fg_val <= 35:
        macro_bias = "CAUTIOUS"
        bias_note = macro_bias
    else:
        macro_bias = "NEUTRAL"
        bias_note = macro_bias

    summary = (
        f"Fear&Greed: {fg_val} ({fg_label}) | "
        f"Mempool BTC: {btc_fee} sat/vB ({btc_mempool_tx:,} tx) | "
        f"Bias Makro: {bias_note}"
    )

    result = {
        "fear_greed_value": fg_val,
        "fear_greed_label": fg_label,
        "btc_fastest_fee_sat": btc_fee,
        "btc_mempool_tx_count": btc_mempool_tx,
        "chain_tvl_usd": chain_tvl_usd,
        "macro_bias": macro_bias,
        "summary": summary,
        "fetched_at": now,
        "is_cached": False,
    }

    with _cache_lock:
        _macro_cache["ts"] = now
        _macro_cache["data"] = dict(result)

    return result


def get_coin_onchain_signal(
    symbol: str,
    ttl_sec: int = 600,
    cached_only: bool = False,
) -> dict:
    """
    Mengambil sinyal on-chain per koin dari DexScreener (buy/sell tx pressure, volume DEX 24j, likuiditas)
    dan TVL ekosistem chain dari DefiLlama. Sepenuhnya read-only untuk riset sebelum beli di Indodax.
    """
    base = (symbol or "BTC/IDR").split("/")[0].strip().upper()
    now = time.time()

    with _cache_lock:
        entry = _coin_cache.get(base)
        if entry is not None:
            if cached_only or (now - entry.get("ts", 0.0)) < ttl_sec:
                return dict(entry["data"])
        if cached_only:
            return {
                "symbol": symbol,
                "base_coin": base,
                "dex_liquidity_usd": 0.0,
                "dex_volume_24h_usd": 0.0,
                "dex_buys_1h": 0,
                "dex_sells_1h": 0,
                "dex_buy_sell_ratio_1h": 1.0,
                "dex_buys_24h": 0,
                "dex_sells_24h": 0,
                "dex_buy_sell_ratio_24h": 1.0,
                "dex_price_change_1h": 0.0,
                "dex_price_change_24h": 0.0,
                "top_chain": CHAIN_MAP.get(base, "-"),
                "chain_tvl_usd": 0.0,
                "onchain_sentiment": "NEUTRAL",
                "summary": f"On-chain {base}: belum ada cache DEX.",
                "has_dex_data": False,
            }

    best_pair = None
    allowed_names = WRAPPED_EQUIV.get(base, {base})
    try:
        res = requests.get(f"https://api.dexscreener.com/latest/dex/search?q={base}", timeout=6)
        if res.ok:
            pairs = (res.json() or {}).get("pairs") or []
            best_liq = -1.0
            for pair in pairs:
                bt_sym = str(((pair.get("baseToken") or {}).get("symbol")) or "").strip().upper()
                if bt_sym not in allowed_names:
                    continue
                liq_usd = float(((pair.get("liquidity") or {}).get("usd")) or 0.0)
                if liq_usd >= 50000.0 and liq_usd > best_liq:
                    best_liq = liq_usd
                    best_pair = pair
    except Exception as e:
        logging.debug(f"OnChain DexScreener skip untuk {base}: {e}")

    liq_usd = 0.0
    vol_24h = 0.0
    buys_1h = 0
    sells_1h = 0
    buys_24h = 0
    sells_24h = 0
    chg_1h = 0.0
    chg_24h = 0.0
    top_chain = CHAIN_MAP.get(base, "-")
    has_dex = False

    if best_pair:
        has_dex = True
        liq_usd = round(float(((best_pair.get("liquidity") or {}).get("usd")) or 0.0), 0)
        vol_24h = round(float(((best_pair.get("volume") or {}).get("h24")) or 0.0), 0)
        txns = best_pair.get("txns") or {}
        h1 = txns.get("h1") or {}
        h24 = txns.get("h24") or {}
        buys_1h = int(h1.get("buys") or 0)
        sells_1h = int(h1.get("sells") or 0)
        buys_24h = int(h24.get("buys") or 0)
        sells_24h = int(h24.get("sells") or 0)
        pc = best_pair.get("priceChange") or {}
        chg_1h = round(float(pc.get("h1") or 0.0), 2)
        chg_24h = round(float(pc.get("h24") or 0.0), 2)
        top_chain = str(best_pair.get("chainId") or top_chain).capitalize()

    ratio_1h = _safe_ratio(buys_1h, sells_1h)
    ratio_24h = _safe_ratio(buys_24h, sells_24h)

    macro_cached = get_macro_onchain_snapshot(cached_only=True)
    chain_name = CHAIN_MAP.get(base)
    chain_tvl = float((macro_cached.get("chain_tvl_usd") or {}).get(chain_name, 0.0)) if chain_name else 0.0

    if has_dex and ratio_1h >= 1.25 and chg_1h >= 0.0:
        sentiment = "BULLISH"
    elif has_dex and ratio_1h <= 0.78 and chg_1h < 0.0:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"

    if has_dex:
        summary = (
            f"DEX {base} ({top_chain}): B/S 1J {ratio_1h:.2f}x ({buys_1h}B/{sells_1h}S) | "
            f"Vol 24J ${vol_24h:,.0f} | Chg 1J {chg_1h:+.2f}% | Sinyal: {sentiment}"
        )
    elif chain_tvl > 0:
        summary = f"Chain {chain_name} TVL ${chain_tvl:,.0f} | Sinyal: {sentiment}"
    else:
        summary = f"On-chain {base}: data pair DEX terverifikasi belum tersedia (netral)."

    result = {
        "symbol": symbol,
        "base_coin": base,
        "dex_liquidity_usd": liq_usd,
        "dex_volume_24h_usd": vol_24h,
        "dex_buys_1h": buys_1h,
        "dex_sells_1h": sells_1h,
        "dex_buy_sell_ratio_1h": ratio_1h,
        "dex_buys_24h": buys_24h,
        "dex_sells_24h": sells_24h,
        "dex_buy_sell_ratio_24h": ratio_24h,
        "dex_price_change_1h": chg_1h,
        "dex_price_change_24h": chg_24h,
        "top_chain": top_chain,
        "chain_tvl_usd": chain_tvl,
        "onchain_sentiment": sentiment,
        "summary": summary,
        "has_dex_data": has_dex,
    }

    with _cache_lock:
        _coin_cache[base] = {"ts": now, "data": dict(result)}

    return result


def format_onchain_for_prompt(
    symbol: str,
    macro: Optional[dict] = None,
    coin_sig: Optional[dict] = None,
) -> str:
    """Memformat ringkasan data on-chain blockchain untuk disuntikkan ke prompt agen AI."""
    m = macro or get_macro_onchain_snapshot(cached_only=True)
    lines = [
        "RADAR ON-CHAIN BLOCKCHAIN (Read-Only Riset, Eksekusi Tetap di Indodax):",
        f"- Makro Jaringan: {m.get('summary', 'Netral')}",
    ]
    if coin_sig:
        lines.append(f"- Arus DEX {symbol}: {coin_sig.get('summary', 'Netral')}")
        if coin_sig.get("chain_tvl_usd", 0) > 0:
            lines.append(f"- Ekosistem Chain TVL: ${coin_sig['chain_tvl_usd']:,.0f} ({coin_sig.get('top_chain', '-')})")
    return "\n".join(lines)
