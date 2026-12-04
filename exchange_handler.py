import ccxt
import pandas as pd
import logging
import requests
import time
import threading
import hashlib
import os
from contextlib import contextmanager

try:
    import fcntl
except ImportError:
    fcntl = None

_KEY_LOCKS_GUARD = threading.Lock()
_KEY_LOCKS = {}
_LAST_NONCES = {}
_BALANCE_CACHE = {}
_TICKERS_CACHE = {"ts": 0.0, "prices": {}}
_TICKERS_LOCK = threading.Lock()


def _key_hash(api_key: str) -> str:
    return hashlib.sha256((api_key or "").encode("utf-8")).hexdigest()[:16]


def _get_thread_lock(api_key: str) -> threading.RLock:
    with _KEY_LOCKS_GUARD:
        lock = _KEY_LOCKS.get(api_key)
        if lock is None:
            lock = threading.RLock()
            _KEY_LOCKS[api_key] = lock
        return lock


@contextmanager
def _indodax_private_lock(api_key: str):
    """Sinkronisasi lock per API Key antar thread dan antar proses (main.py & api.py)."""
    tlock = _get_thread_lock(api_key or "")
    tlock.acquire()
    flock_fd = None
    try:
        if fcntl is not None and api_key:
            lock_path = f"/tmp/mixa_indodax_{_key_hash(api_key)}.lock"
            try:
                flock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(flock_fd, fcntl.LOCK_EX)
            except Exception as lock_err:
                logging.debug(f"Skip file lock Indodax: {lock_err}")
                if flock_fd is not None:
                    try:
                        os.close(flock_fd)
                    except Exception:
                        pass
                    flock_fd = None
        yield
    finally:
        if flock_fd is not None:
            try:
                fcntl.flock(flock_fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(flock_fd)
            except Exception:
                pass
        tlock.release()


def _next_monotonic_nonce(api_key: str) -> int:
    """Hasilkan nonce milidetik yang selalu naik ketat per API Key (lintas thread & proses)."""
    key = api_key or ""
    now_ms = int(time.time() * 1000)
    with _KEY_LOCKS_GUARD:
        last = _LAST_NONCES.get(key, 0)
        if key:
            nonce_path = f"/tmp/mixa_indodax_{_key_hash(key)}.nonce"
            try:
                if os.path.exists(nonce_path):
                    with open(nonce_path, "r", encoding="utf-8") as f:
                        disk_last = int((f.read() or "0").strip() or 0)
                    if disk_last > last:
                        last = disk_last
            except Exception:
                pass
        nxt = now_ms if now_ms > last else last + 1
        _LAST_NONCES[key] = nxt
        if key:
            nonce_path = f"/tmp/mixa_indodax_{_key_hash(key)}.nonce"
            try:
                with open(nonce_path, "w", encoding="utf-8") as f:
                    f.write(str(nxt))
            except Exception:
                pass
        return nxt


def invalidate_balance_cache(api_key: str):
    key = api_key or ""
    with _KEY_LOCKS_GUARD:
        _BALANCE_CACHE.pop(key, None)


def get_all_tickers_idr(cache_ttl_sec: float = 30.0) -> dict:
    """Mengambil seluruh harga ticker pasangan *_idr dari endpoint publik Indodax."""
    now = time.time()
    with _TICKERS_LOCK:
        if _TICKERS_CACHE["prices"] and (now - _TICKERS_CACHE["ts"] < cache_ttl_sec):
            return dict(_TICKERS_CACHE["prices"])

    try:
        resp = requests.get("https://indodax.com/api/tickers", timeout=8)
        resp.raise_for_status()
        payload = resp.json() or {}
        tickers = payload.get("tickers") or {}
        prices = {}
        for pair_key, row in tickers.items():
            if not isinstance(row, dict) or not str(pair_key).endswith("_idr"):
                continue
            coin_sym = str(pair_key)[:-4].upper()
            try:
                last_p = float(row.get("last") or 0.0)
            except (TypeError, ValueError):
                last_p = 0.0
            if last_p > 0:
                prices[coin_sym] = last_p
        if prices:
            with _TICKERS_LOCK:
                _TICKERS_CACHE["ts"] = time.time()
                _TICKERS_CACHE["prices"] = prices
            return dict(prices)
    except Exception as e:
        logging.warning(f"Gagal mengambil public tickers Indodax: {e}")

    with _TICKERS_LOCK:
        return dict(_TICKERS_CACHE["prices"]) if _TICKERS_CACHE["prices"] else {}


def build_persisted_balances_payload(details: dict) -> dict:
    """Menyusun payload JSON saldo yang kompatibel ke BotState.balances beserta free/used/total."""
    if not isinstance(details, dict):
        return {}
    free_src = details.get("free") or {}
    used_src = details.get("used") or {}
    total_src = details.get("total") or {}

    payload = {}
    used_clean = {}
    total_clean = {}

    for sym, val in free_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            payload[s] = fval
    if "IDR" not in payload:
        payload["IDR"] = float(details.get("idr_free", 0.0) or 0.0)

    for sym, val in used_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            used_clean[s] = fval
    if "IDR" not in used_clean:
        used_clean["IDR"] = float(details.get("idr_used", 0.0) or 0.0)

    for sym, val in total_src.items():
        s = str(sym).upper()
        fval = float(val or 0.0)
        if s == "IDR" or fval > 0:
            total_clean[s] = fval
    if "IDR" not in total_clean:
        total_clean["IDR"] = max(float(details.get("idr_total", 0.0) or 0.0), payload["IDR"] + used_clean["IDR"])

    payload["_used"] = used_clean
    payload["_total"] = total_clean
    payload["_synced_at"] = float(details.get("fetched_at") or time.time())
    return payload

class BinanceHandler:
    def __init__(self):
        # Kita tidak butuh API Key untuk membaca data grafik publik dari Binance
        self.exchange = ccxt.binance({'enableRateLimit': True})
        logging.info("BinanceHandler initialized (Fungsi: Sensor Mata / Pengambil Grafik)")

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 200) -> pd.DataFrame:
        """Mengambil data candlestick historis dari Binance"""
        try:
            ohlcv = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df = df.assign(timestamp=pd.to_datetime(df['timestamp'], unit='ms'))
            return df
        except Exception as e:
            logging.error(f"Error mengambil data grafik dari Binance untuk {symbol}: {e}")
            return pd.DataFrame()


class IndodaxHandler:
    def __init__(self, api_key: str, secret_key: str, dry_run: bool = True):
        self.api_key = api_key or ""
        self.exchange = ccxt.indodax({
            'apiKey': api_key,
            'secret': secret_key,
            'enableRateLimit': True,
        })
        self.exchange.nonce = lambda: _next_monotonic_nonce(self.api_key)
        self.dry_run = dry_run
        logging.info(f"IndodaxHandler initialized (Fungsi: Tangan Eksekutor - Dry Run: {dry_run})")

    def fetch_hidden_ohlcv(self, symbol: str = "BTCIDR", tf: str = "15", limit: int = 50) -> pd.DataFrame:
        """Menarik data candlestick dari API rahasia Indodax dengan stealth mode (User-Agent)."""
        try:
            # Hitung timestamp UNIX
            to_ts = int(time.time())
            # tf=15 berarti 1 candle = 15 menit. Total detik = 15 * 60 * limit.
            from_ts = to_ts - (int(tf) * 60 * limit)
            
            url = f"https://indodax.com/tradingview/history_v2?symbol={symbol}&tf={tf}&from={from_ts}&to={to_ts}"
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*",
                "Referer": f"https://indodax.com/trade/{symbol}"
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                return pd.DataFrame()
                
            df = pd.DataFrame(data)
            # Standarisasi kolom mengikuti format Binance
            df = df.rename(columns={
                'Time': 'timestamp', 
                'Open': 'open', 
                'High': 'high', 
                'Low': 'low', 
                'Close': 'close', 
                'Volume': 'volume'
            })
            
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col])
                
            df = df.assign(timestamp=pd.to_datetime(df['timestamp'], unit='s') + pd.Timedelta(hours=7))
            return df
        except Exception as e:
            logging.error(f"Gagal menarik grafik dari API Rahasia Indodax: {e}")
            return pd.DataFrame()
    def get_balance_details(self, force_refresh: bool = False, cache_ttl_sec: float = 5.0) -> dict:
        """Mengambil rincian saldo nyata (free, used/hold, total) dari Indodax secara aman & tersinkron."""
        now = time.time()
        if not force_refresh and self.api_key:
            with _KEY_LOCKS_GUARD:
                cached = _BALANCE_CACHE.get(self.api_key)
                if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                    return {
                        **cached,
                        "free": dict(cached.get("free") or {}),
                        "used": dict(cached.get("used") or {}),
                        "total": dict(cached.get("total") or {}),
                    }

        with _indodax_private_lock(self.api_key):
            now = time.time()
            if not force_refresh and self.api_key:
                with _KEY_LOCKS_GUARD:
                    cached = _BALANCE_CACHE.get(self.api_key)
                    if cached and (now - float(cached.get("fetched_at") or 0.0) < cache_ttl_sec):
                        return {
                            **cached,
                            "free": dict(cached.get("free") or {}),
                            "used": dict(cached.get("used") or {}),
                            "total": dict(cached.get("total") or {}),
                        }

            last_err = None
            balance = None
            for attempt in range(2):
                try:
                    balance = self.exchange.fetch_balance()
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if attempt == 0 and "nonce" in str(e).lower():
                        time.sleep(0.2)
                        continue
                    break

            if last_err is not None or balance is None:
                logging.error(f"Error mengambil saldo akun Indodax: {last_err}")
                if self.dry_run:
                    logging.info("Menggunakan saldo simulasi (Rp 1.000.000) karena akses API gagal.")
                    sim_free = {"IDR": 1000000.0, "BTC": 0.0}
                    return {
                        "ok": True,
                        "free": dict(sim_free),
                        "used": {"IDR": 0.0},
                        "total": dict(sim_free),
                        "idr_free": 1000000.0,
                        "idr_used": 0.0,
                        "idr_total": 1000000.0,
                        "fetched_at": time.time(),
                    }
                return {
                    "ok": False,
                    "free": {},
                    "used": {},
                    "total": {},
                    "idr_free": 0.0,
                    "idr_used": 0.0,
                    "idr_total": 0.0,
                    "fetched_at": 0.0,
                    "error": str(last_err),
                }

            free_raw = balance.get('free') or {}
            used_raw = balance.get('used') or {}
            total_raw = balance.get('total') or {}

            free_map = {}
            for k, v in free_raw.items():
                sk = str(k).upper()
                try:
                    fv = float(v or 0.0)
                except (TypeError, ValueError):
                    fv = 0.0
                if sk == "IDR" or fv > 0:
                    free_map[sk] = fv
            if "IDR" not in free_map:
                free_map["IDR"] = 0.0

            used_map = {}
            for k, v in used_raw.items():
                sk = str(k).upper()
                try:
                    fv = float(v or 0.0)
                except (TypeError, ValueError):
                    fv = 0.0
                if sk == "IDR" or fv > 0:
                    used_map[sk] = fv
            if "IDR" not in used_map:
                used_map["IDR"] = 0.0

            all_keys = {str(k).upper() for k in free_map} | {str(k).upper() for k in used_map} | {str(k).upper() for k in total_raw}
            total_map = {}
            for sk in all_keys:
                try:
                    t_raw = float(total_raw.get(sk) or total_raw.get(sk.lower()) or 0.0)
                except (TypeError, ValueError):
                    t_raw = 0.0
                comb = float(free_map.get(sk, 0.0)) + float(used_map.get(sk, 0.0))
                tv = max(t_raw, comb)
                if sk == "IDR" or tv > 0:
                    total_map[sk] = tv
            if "IDR" not in total_map:
                total_map["IDR"] = float(free_map.get("IDR", 0.0)) + float(used_map.get("IDR", 0.0))

            result = {
                "ok": True,
                "free": free_map,
                "used": used_map,
                "total": total_map,
                "idr_free": float(free_map.get("IDR", 0.0) or 0.0),
                "idr_used": float(used_map.get("IDR", 0.0) or 0.0),
                "idr_total": float(total_map.get("IDR", 0.0) or 0.0),
                "fetched_at": time.time(),
            }
            if self.api_key:
                with _KEY_LOCKS_GUARD:
                    _BALANCE_CACHE[self.api_key] = {
                        **result,
                        "free": dict(free_map),
                        "used": dict(used_map),
                        "total": dict(total_map),
                    }
            return result

    def get_balance(self, force_refresh: bool = False) -> dict:
        """Mengambil informasi saldo bebas (free) Rupiah dan Kripto di akun Indodax."""
        details = self.get_balance_details(force_refresh=force_refresh)
        return dict(details.get("free") or {}) if details.get("ok") else {}
            
    def get_current_price(self, symbol: str) -> float:
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            return ticker['last']
        except Exception as e:
            logging.error(f"Error mengambil harga terkini Indodax untuk {symbol}: {e}")
            return 0.0

    def place_buy_order(self, symbol: str, amount_idr: float, limit_price: float = None) -> dict:
        """Mengeksekusi order Beli Smart Limit Order (menggunakan target_buy_price AI atau +0.3% anti-slippage)."""
        current_price = float(self.get_current_price(symbol) or 0.0)
        if limit_price is not None and float(limit_price) > 0:
            req_limit = float(limit_price)
            if current_price > 0:
                buy_price = max(current_price * 0.97, min(current_price * 1.003, req_limit))
            else:
                buy_price = req_limit
        else:
            buy_price = (current_price * 1.003) if current_price > 0 else 0.0

        if self.dry_run:
            logging.info(
                f"[DRY RUN] Eksekusi Beli Smart Limit {symbol} Rp {amount_idr:,.0f} @ Rp {buy_price:,.0f}"
            )
            return {"status": "dry_run", "side": "buy", "executed_limit_price": round(buy_price, 6)}

        try:
            if buy_price <= 0:
                return {}

            # Gunakan Raw POST Trade untuk menghindari bug intercept parameter CCXT
            market = self.exchange.market(symbol)
            market_id = market['id']
            price_str = self.exchange.price_to_precision(symbol, buy_price)

            params = {
                "pair": market_id,
                "type": "buy",
                "price": price_str,
                "idr": str(amount_idr), # V1 format
                "quote_quantity": str(amount_idr) # V2 format fallback
            }

            logging.info(f"Mengirim Raw POST Trade BUY ke Indodax: {params}")

            with _indodax_private_lock(self.api_key):
                # Call ccxt implicit private endpoint
                if hasattr(self.exchange, 'private_post_trade'):
                    order = self.exchange.private_post_trade(params)
                else:
                    order = self.exchange.privatePostTrade(params)

            invalidate_balance_cache(self.api_key)
            if isinstance(order, dict):
                order["executed_limit_price"] = float(buy_price)
            logging.info(f"BUY Order Indodax BERHASIL: {order}")
            return order
        except Exception as e:
            logging.error(f"Order Beli Indodax GAGAL: {e}")
            return {}

    def place_sell_order(self, symbol: str, amount_base: float) -> dict:
        """Mengeksekusi order Jual dengan pseudo-Market (Limit Order -1% slippage) di Indodax."""
        if self.dry_run:
            logging.info(f"[DRY RUN] Eksekusi Jual di Indodax {amount_base} koin {symbol}")
            return {"status": "dry_run", "side": "sell"}
            
        try:
            current_price = self.get_current_price(symbol)
            # Limit Order dengan harga jual -1% agar langsung Match (Pseudo-Market)
            sell_price = current_price * 0.99
            
            # Gunakan Raw POST Trade untuk menghindari bug CCXT
            market = self.exchange.market(symbol)
            market_id = market['id']
            base = market['base'].lower() # e.g., 'btc'
            
            price_str = self.exchange.price_to_precision(symbol, sell_price)
            amount_str = self.exchange.amount_to_precision(symbol, amount_base)
            
            params = {
                "pair": market_id,
                "type": "sell",
                "price": price_str,
                base: amount_str, # V1 format (e.g. btc: "0.001")
                "quote_quantity": str(amount_base * sell_price) # V2 fallback
            }
            
            logging.info(f"Mengirim Raw POST Trade SELL ke Indodax: {params}")

            with _indodax_private_lock(self.api_key):
                if hasattr(self.exchange, 'private_post_trade'):
                    order = self.exchange.private_post_trade(params)
                else:
                    order = self.exchange.privatePostTrade(params)

            invalidate_balance_cache(self.api_key)
            logging.info(f"SELL Order Indodax BERHASIL: {order}")
            return order
        except Exception as e:
            logging.error(f"Order Jual Indodax GAGAL: {e}")
            return {}

    def has_open_orders(self, symbol: str) -> bool:
        """Mengecek apakah koin ini memiliki order aktif (pending) di pasar."""
        if self.dry_run:
            return False
        try:
            with _indodax_private_lock(self.api_key):
                open_orders = self.exchange.fetch_open_orders(symbol)
            return len(open_orders) > 0
        except Exception as e:
            logging.error(f"Gagal mengecek open orders untuk {symbol}: {e}")
            # Jika gagal mengecek (misal error API/Rate Limit), kembalikan True sebagai tindakan pencegahan (failsafe)
            # agar bot tidak langsung menghapus memori harga beli.
            return True

    def cancel_all_open_orders(self, symbol: str):
        """Membatalkan semua open order (stuck Limit Order) untuk koin tertentu agar IDR/Koin tidak tertahan."""
        if self.dry_run:
            return
        try:
            with _indodax_private_lock(self.api_key):
                open_orders = self.exchange.fetch_open_orders(symbol)
                for order in open_orders:
                    logging.info(f"Membatalkan order {symbol} yang menggantung: ID {order['id']}")
                    self.exchange.cancel_order(order['id'], symbol)
            invalidate_balance_cache(self.api_key)
        except Exception as e:
            logging.error(f"Gagal membatalkan open orders untuk {symbol}: {e}")

    def get_orderbook_imbalance(self, symbol: str, depth_pct: float = 2.0) -> dict:
        """
        Membaca buku pesanan (orderbook) untuk mendeteksi tembok jual raksasa (Sell Wall).
        depth_pct: Seberapa jauh ke atas/bawah harga saat ini (dalam persen) yang ingin kita ukur volumenya.
        """
        try:
            orderbook = self.exchange.fetch_order_book(symbol)
            bids = orderbook['bids'] # List of [price, amount] (Yang mau beli)
            asks = orderbook['asks'] # List of [price, amount] (Yang mau jual)
            
            if not bids or not asks:
                return {"bid_vol": 0, "ask_vol": 0, "ratio": 1.0}
                
            current_price = (bids[0][0] + asks[0][0]) / 2.0
            
            upper_limit = current_price * (1 + (depth_pct / 100.0))
            lower_limit = current_price * (1 - (depth_pct / 100.0))
            
            ask_vol = 0.0
            for ask in asks:
                price, amount = ask[0], ask[1]
                if price <= upper_limit:
                    ask_vol += (price * amount) # Hitung dalam Rupiah
                else:
                    break # asks sudah diurutkan dari yang terendah
                    
            bid_vol = 0.0
            for bid in bids:
                price, amount = bid[0], bid[1]
                if price >= lower_limit:
                    bid_vol += (price * amount)
                else:
                    break # bids sudah diurutkan dari yang tertinggi
                    
            ratio = (ask_vol / bid_vol) if bid_vol > 0 else 999.0
            
            return {
                "bid_vol": bid_vol,
                "ask_vol": ask_vol,
                "ratio": ratio
            }
        except Exception as e:
            if "403" in str(e) or "Forbidden" in str(e):
                logging.warning(f"[{symbol}] Cloudflare memblokir akses ke Orderbook Publik. Whale Radar dilewati sementara (Ini AMAN dan tidak memblokir akun Anda).")
            else:
                logging.warning(f"[{symbol}] Gagal mengambil orderbook untuk Whale Radar: {e}. Dilewati sementara.")
            return {"bid_vol": 0, "ask_vol": 0, "ratio": 1.0}
