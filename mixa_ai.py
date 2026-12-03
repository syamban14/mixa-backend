import json
import logging
import os
import re
import time
from typing import Optional

import requests

from database import AppConfig

DEFAULT_GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
DEFAULT_MODEL = "gemini-2.5-flash"


def load_user_ai_config(db_session, user_id: str) -> dict:
    """Membaca konfigurasi AI spesifik user dari tabel AppConfig (key-value)."""
    configs = db_session.query(AppConfig).filter_by(user_id=user_id).all()
    kv = {c.key: (c.value or "").strip() for c in configs}

    raw_provider = kv.get("AI_PROVIDER", "google").lower()
    provider = "openai_compatible" if raw_provider == "openai_compatible" else "google"
    base_url = kv.get("AI_BASE_URL", "")
    api_key = kv.get("AI_API_KEY", "")
    model = kv.get("GEMINI_MODEL") or kv.get("gemini_model") or DEFAULT_MODEL

    return {
        "provider": provider,
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
    }


def _strip_json_wrappers(raw: str) -> str:
    """Membersihkan blok <think> dan markdown code fence sebelum parsing JSON."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


class MixaAI:
    def __init__(self):
        # Mengambil API Key default dari .env sebagai fallback
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.default_google_api_key = self.api_key
        self.default_openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.default_google_base_url = DEFAULT_GOOGLE_BASE_URL
        self.base_url = DEFAULT_GOOGLE_BASE_URL

    def _resolve_config(self, model_name: str, ai_config: Optional[dict] = None) -> tuple:
        cfg = ai_config or {}
        raw_provider = str(cfg.get("provider") or "google").strip().lower()
        provider = "openai_compatible" if raw_provider == "openai_compatible" else "google"
        base_url = str(cfg.get("base_url") or "").strip()
        model = str(cfg.get("model") or model_name or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        api_key = str(cfg.get("api_key") or "").strip()

        if provider == "google":
            if not api_key:
                api_key = self.default_google_api_key or self.api_key
        else:
            is_local = any(h in base_url.lower() for h in ("localhost", "127.0.0.1", "host.docker.internal"))
            if not api_key and not is_local and self.default_openai_api_key:
                api_key = self.default_openai_api_key

        return provider, base_url, api_key, model

    @staticmethod
    def _build_openai_url(base_url: str) -> str:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            raise ValueError("Custom Endpoint URL wajib diisi untuk provider OpenAI-Compatible.")
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("Custom Endpoint URL harus diawali http:// atau https://.")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        return url

    def _build_google_url(self, base_url: str, model_name: str) -> str:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            return self.default_google_base_url.format(model_name)
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("Custom Endpoint URL harus diawali http:// atau https://.")
        if "{model}" in url:
            return url.replace("{model}", model_name)
        if "{}" in url:
            return url.format(model_name)
        if ":generateContent" in url:
            return url
        if url.endswith("/v1beta") or url.endswith("/v1"):
            return f"{url}/models/{model_name}:generateContent"
        return f"{url}/v1beta/models/{model_name}:generateContent"

    @staticmethod
    def _extract_openai_text(data: dict) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("text"):
                    parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(parts).strip()
        return str(content or "").strip()

    @staticmethod
    def _extract_google_text(data: dict) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip()

    def _call_llm(
        self,
        prompt: str,
        model_name: str = DEFAULT_MODEL,
        ai_config: Optional[dict] = None,
        timeout: int = 20,
        max_retries: int = 3,
    ) -> str:
        provider, base_url, api_key, model = self._resolve_config(model_name, ai_config)

        if provider == "openai_compatible":
            url = self._build_openai_url(base_url)
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
            }
            req_kwargs = {"headers": headers, "json": payload, "timeout": timeout}
        else:
            if not api_key:
                raise ValueError("API Key Google Gemini belum dikonfigurasi di Config maupun .env server.")
            url = self._build_google_url(base_url, model)
            headers = {"Content-Type": "application/json"}
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            req_kwargs = {"headers": headers, "params": {"key": api_key}, "json": payload, "timeout": timeout}

        last_err = "Tidak ada respons dari endpoint AI."
        for attempt in range(max_retries):
            response = None
            try:
                response = requests.post(url, **req_kwargs)
                if response.status_code in (429, 500, 502, 503, 504):
                    last_err = f"Server AI sibuk (HTTP {response.status_code})."
                    logging.warning(f"{last_err} Percobaan {attempt + 1}/{max_retries}...")
                    if attempt < max_retries - 1:
                        time.sleep(5)
                        continue
                    raise RuntimeError(last_err)

                if not response.ok:
                    snippet = (response.text or "")[:220].replace("\n", " ")
                    raise RuntimeError(f"Endpoint AI menolak permintaan (HTTP {response.status_code}): {snippet}")

                data = response.json()
                text = (
                    self._extract_openai_text(data)
                    if provider == "openai_compatible"
                    else self._extract_google_text(data)
                )
                if not text:
                    raise RuntimeError("Respons JSON endpoint AI tidak berisi teks output.")
                return text

            except ValueError as e:
                raise RuntimeError(f"Respons AI bukan JSON valid: {e}")
            except requests.exceptions.RequestException as e:
                last_err = f"Gagal menghubungi endpoint AI ({type(e).__name__})."
                logging.error(f"Error komunikasi MIXA AI [{provider}]: {type(e).__name__}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                raise RuntimeError(last_err)
            except RuntimeError:
                raise
            except Exception as e:
                last_err = f"Error komunikasi MIXA AI: {type(e).__name__}"
                logging.error(f"{last_err}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                raise RuntimeError(last_err)

        raise RuntimeError(last_err)

    def test_connection(
        self,
        model_name: str = DEFAULT_MODEL,
        provider: str = "google",
        base_url: str = "",
        api_key: str = "",
    ) -> dict:
        """Menguji koneksi ke endpoint AI (Google Gemini atau OpenAI-Compatible)."""
        cfg = {
            "provider": provider,
            "base_url": base_url,
            "api_key": api_key,
            "model": model_name,
        }
        norm_provider, norm_url, _, norm_model = self._resolve_config(model_name, cfg)
        try:
            resolved_url = (
                self._build_openai_url(norm_url)
                if norm_provider == "openai_compatible"
                else self._build_google_url(norm_url, norm_model)
            )
        except Exception as e:
            return {
                "ok": False,
                "provider": norm_provider,
                "resolved_url": norm_url,
                "model": norm_model,
                "latency_ms": 0,
                "reply": "",
                "error": str(e),
            }

        started = time.perf_counter()
        try:
            reply = self._call_llm(
                "Balas hanya dengan kata: OK",
                model_name=norm_model,
                ai_config=cfg,
                timeout=15,
                max_retries=1,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                "ok": True,
                "provider": norm_provider,
                "resolved_url": resolved_url,
                "model": norm_model,
                "latency_ms": elapsed_ms,
                "reply": reply[:120],
                "error": "",
            }
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "provider": norm_provider,
                "resolved_url": resolved_url,
                "model": norm_model,
                "latency_ms": elapsed_ms,
                "reply": "",
                "error": str(e),
            }

    def get_market_insight(
        self,
        price: float,
        ma_signal: str,
        rsi: float,
        model_name: str = DEFAULT_MODEL,
        news: list = None,
        ai_config: Optional[dict] = None,
    ) -> str:
        """Mengirim data teknikal & berita ke endpoint AI aktif dan mengembalikan opini ringkas."""
        news_str = "- " + "\n- ".join(news) if news else "Tidak ada berita penting."

        prompt = f"""
Anda adalah MIXA AI, sebuah kecerdasan buatan elit spesialis algoritmik trading kripto.
Tugas Anda adalah membaca data teknikal berikut dan memberikan opini ringkas kepada pemilik Anda.

DATA TEKNIKAL SAAT INI:
- Harga: Rp {price:,.0f}
- Sinyal Moving Average (Tren): {ma_signal}
- Level RSI (14): {rsi:.2f} (Ingat: <30 = Oversold, >70 = Overbought)

BERITA TERKINI (JIKA ADA):
{news_str}

TUGAS:
Berikan analisis pasar yang tajam, futuristik, dan sangat ringkas (maksimal 2 kalimat pendek). 
Berikan pandangan apakah trader harus waspada, optimis, atau menahan diri.
Dilarang keras memberikan disclaimer keamanan atau sapaan basa-basi.
"""
        try:
            insight = self._call_llm(prompt, model_name=model_name, ai_config=ai_config, timeout=15, max_retries=3)
            return insight.replace("**", "").strip()
        except Exception as e:
            logging.error(f"Gagal get_market_insight: {e}")
            return str(e) if "API Key" in str(e) else "Sinyal koneksi ke satelit MIXA AI terputus."

    def get_ai_trading_signal(
        self,
        df,
        current_pos: bool,
        model_name: str = DEFAULT_MODEL,
        news: list = None,
        ai_config: Optional[dict] = None,
    ) -> dict:
        """Mengevaluasi kondisi pasar dan mengembalikan keputusan BUY/SELL/HOLD dalam format JSON."""
        news_str = "- " + "\n- ".join(news) if news else "Tidak ada berita penting."

        recent_data = df.tail(10)[["timestamp", "open", "high", "low", "close", "volume"]]
        chart_str = recent_data.to_string(index=False)

        ref_row = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
        price = float(df.iloc[-1]["close"])
        rsi = float(ref_row.get("RSI_14", 50))

        pos_status = "Punya aset (Bisa JUAL atau HOLD)." if current_pos else "Tidak punya aset (Bisa BELI atau HOLD)."

        prompt = f"""
Anda adalah AI Algoritma Trading Kripto Kuantitatif.
Tugas Anda adalah membaca data teknikal dan menentukan keputusan trading: BUY, SELL, atau HOLD.

DATA HARGA TERAKHIR (10 Candle):
{chart_str}

INDIKATOR SAAT INI:
- Harga: Rp {price:,.0f}
- RSI (14): {rsi:.2f} (Oversold < 30, Overbought > 70)

STATUS POSISI TRADER:
{pos_status}

BERITA TERKINI:
{news_str}

INSTRUKSI WAJIB:
- Jika RSI oversold dan harga mulai mantul naik (bullish candlestick), pilih BUY.
- Jika RSI overbought dan tren mulai turun (bearish candlestick), pilih SELL.
- Jika bingung, tren tidak jelas, sideway kasar, atau tidak ada momentum, WAJIB pilih HOLD.
- Jika status posisi "Tidak punya aset", Anda TIDAK BOLEH memilih SELL.
- Jika status posisi "Punya aset", Anda TIDAK BOLEH memilih BUY.
- Balas HANYA dengan format JSON murni tanpa markdown block.
Contoh:
{{"signal": "BUY", "reason": "RSI sudah oversold (25) dan terjadi pembalikan harga (bullish engulfing) didukung berita positif."}}
"""
        try:
            raw_text = self._call_llm(prompt, model_name=model_name, ai_config=ai_config, timeout=20, max_retries=3)
            cleaned = _strip_json_wrappers(raw_text)
            try:
                result_json = json.loads(cleaned)
                sig = str(result_json.get("signal", "HOLD")).upper()
                if sig not in ("BUY", "SELL", "HOLD"):
                    sig = "HOLD"
                result_json["signal"] = sig
                return result_json
            except Exception:
                return {"signal": "HOLD", "reason": f"Gagal memparsing JSON dari AI. Output: {cleaned[:180]}"}
        except Exception as e:
            logging.error(f"Error AI Signal: {e}")
            return {"signal": "HOLD", "reason": str(e)}

    def get_office_consensus(
        self,
        context_text: str,
        question: str,
        role: str,
        model_name: str = DEFAULT_MODEL,
        ai_config: Optional[dict] = None,
    ) -> dict:
        """Menghasilkan laporan konsensus terstruktur untuk panel interaktif 3D Trading Office."""
        fallback = {
            "summary": "Tim Trading Office memantau kondisi portofolio & volatilitas secara real-time. Gunakan Trailing Stop dan Whale Radar sebelum mengambil posisi baru.",
            "sentiment": "NEUTRAL",
            "confidence": 65,
            "recommended_action": "Pantau level entry dan jaga manajemen risiko sesuai rencana.",
            "risk_note": "Pastikan stop loss & cooldown aktif agar tidak overtrading.",
            "agent_votes": {
                "technical_trader": "HOLD",
                "news_scout": "NEUTRAL",
                "risk_officer": "GUARDED",
            },
        }

        provider, _, api_key, _ = self._resolve_config(model_name, ai_config)
        if provider == "google" and not api_key:
            fallback["summary"] = "Mode analitik lokal aktif (API Key AI belum terisi). Data portofolio tetap dipantau secara real-time."
            return fallback

        prompt = f"""
Anda adalah {role} di dalam MIXA 3D Trading Office (tim analis kuantitatif kripto Indodax).
Jawab pertanyaan Fund Manager (pemilik) berdasarkan data portofolio live di bawah ini.

KONTEKS PORTOFOLIO & MARKET LIVE:
{context_text}

PERTANYAAN FUND MANAGER:
{question}

KELUARKAN HANYA JSON VALID TANPA MARKDOWN DENGAN FORMAT PERSIS INI:
{{
  "summary": "Laporan ringkas maksimal 2 kalimat tajam dalam Bahasa Indonesia.",
  "sentiment": "BULLISH",
  "confidence": 75,
  "recommended_action": "Saran aksi konkret maksimal 1 kalimat.",
  "risk_note": "Catatan manajemen risiko maksimal 1 kalimat.",
  "agent_votes": {{
    "technical_trader": "BUY",
    "news_scout": "NEUTRAL",
    "risk_officer": "SAFE"
  }}
}}
Nilai sentiment harus salah satu dari: BULLISH, BEARISH, NEUTRAL, CAUTION.
Nilai confidence berupa angka bulat 0 sampai 100.
"""
        try:
            raw_text = self._call_llm(prompt, model_name=model_name, ai_config=ai_config, timeout=18, max_retries=1)
            cleaned = _strip_json_wrappers(raw_text)
            parsed = json.loads(cleaned)
            sentiment = str(parsed.get("sentiment", "NEUTRAL")).upper()
            if sentiment not in ("BULLISH", "BEARISH", "NEUTRAL", "CAUTION"):
                sentiment = "NEUTRAL"
            conf = int(parsed.get("confidence", 70))
            conf = max(0, min(100, conf))
            votes = parsed.get("agent_votes") or {}
            return {
                "summary": str(parsed.get("summary") or fallback["summary"]),
                "sentiment": sentiment,
                "confidence": conf,
                "recommended_action": str(parsed.get("recommended_action") or fallback["recommended_action"]),
                "risk_note": str(parsed.get("risk_note") or fallback["risk_note"]),
                "agent_votes": {
                    "technical_trader": str(votes.get("technical_trader", "HOLD")).upper(),
                    "news_scout": str(votes.get("news_scout", "NEUTRAL")).upper(),
                    "risk_officer": str(votes.get("risk_officer", "SAFE")).upper(),
                },
            }
        except Exception as e:
            logging.warning(f"Fallback office consensus dipakai: {e}")

        return fallback
