import ccxt
import pandas as pd
import logging
import requests
import time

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
        self.exchange = ccxt.indodax({
            'apiKey': api_key,
            'secret': secret_key,
            'enableRateLimit': True,
        })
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
    def get_balance(self) -> dict:
        """Mengambil informasi saldo nyata Rupiah dan Kripto di akun Indodax."""
        try:
            # Selalu coba tarik saldo asli meskipun dalam mode Dry Run
            balance = self.exchange.fetch_balance()
            return balance.get('free', {})
        except Exception as e:
            logging.error(f"Error mengambil saldo akun Indodax: {e}")
            if self.dry_run:
                logging.info("Menggunakan saldo simulasi (Rp 1.000.000) karena akses API gagal.")
                return {"IDR": 1000000.0, "BTC": 0.0} 
            return {}
            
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

            # Call ccxt implicit private endpoint
            if hasattr(self.exchange, 'private_post_trade'):
                order = self.exchange.private_post_trade(params)
            else:
                order = self.exchange.privatePostTrade(params)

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
            
            if hasattr(self.exchange, 'private_post_trade'):
                order = self.exchange.private_post_trade(params)
            else:
                order = self.exchange.privatePostTrade(params)
                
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
            open_orders = self.exchange.fetch_open_orders(symbol)
            for order in open_orders:
                logging.info(f"Membatalkan order {symbol} yang menggantung: ID {order['id']}")
                self.exchange.cancel_order(order['id'], symbol)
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
