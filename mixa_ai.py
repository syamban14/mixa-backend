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
    """Membersihkan blok <think>, markdown fence, dan teks pengantar sebelum parsing JSON."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        json.loads(cleaned)
        return cleaned
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, flags=re.IGNORECASE)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            cleaned = candidate

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1].strip()
            try:
                json.loads(candidate)
                return candidate
            except Exception:
                continue

    return cleaned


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
    def _validate_http_url(base_url: str, required_msg: str = "") -> str:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            if required_msg:
                raise ValueError(required_msg)
            return ""
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ValueError("Custom Endpoint URL harus diawali http:// atau https://.")
        return url

    @staticmethod
    def _build_openai_url(base_url: str) -> str:
        url = MixaAI._validate_http_url(
            base_url, "Custom Endpoint URL wajib diisi untuk provider OpenAI-Compatible."
        )
        if url.endswith("/chat/completions") or url.endswith("/responses"):
            return url
        return f"{url}/chat/completions"

    @staticmethod
    def _build_openai_models_url(base_url: str) -> str:
        url = MixaAI._validate_http_url(
            base_url, "Custom Endpoint URL wajib diisi untuk provider OpenAI-Compatible."
        )
        for suffix in ("/chat/completions", "/responses"):
            if url.endswith(suffix):
                return f"{url[:-len(suffix)]}/models"
        if url.endswith("/models"):
            return url
        return f"{url}/models"

    def _build_google_url(self, base_url: str, model_name: str) -> str:
        url = self._validate_http_url(base_url)
        if not url:
            return self.default_google_base_url.format(model_name)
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
    def _build_google_models_url(base_url: str) -> str:
        url = MixaAI._validate_http_url(base_url)
        if not url:
            return "https://generativelanguage.googleapis.com/v1beta/models"
        if "/models/" in url:
            prefix = url.split("/models/", 1)[0].rstrip("/")
            return f"{prefix}/models"
        if url.endswith("/models"):
            return url
        if url.endswith("/v1beta") or url.endswith("/v1"):
            return f"{url}/models"
        return f"{url}/v1beta/models"

    @staticmethod
    def _read_response_text(response) -> str:
        """Membaca body respons sebagai UTF-8 bila server tidak menyertakan charset eksplisit."""
        raw_bytes = getattr(response, "content", None)
        encoding = getattr(response, "encoding", None)
        if isinstance(raw_bytes, (bytes, bytearray)):
            if not raw_bytes:
                return ""
            if not encoding or str(encoding).upper() in ("ISO-8859-1", "LATIN-1", "LATIN1"):
                return bytes(raw_bytes).decode("utf-8", errors="replace")
            try:
                return bytes(raw_bytes).decode(encoding, errors="replace")
            except LookupError:
                return bytes(raw_bytes).decode("utf-8", errors="replace")
        raw_text = getattr(response, "text", "")
        return raw_text if isinstance(raw_text, str) else ""

    @staticmethod
    def _extract_error_message(data) -> str:
        """Mengekstrak pesan error in-band dari payload JSON proxy AI."""
        if not isinstance(data, dict):
            return ""
        err = data.get("error")
        if err:
            if isinstance(err, dict):
                msg = err.get("message") or err.get("detail") or err.get("code") or json.dumps(err, ensure_ascii=False)
            else:
                msg = str(err)
            return re.sub(r"\s+", " ", str(msg)).strip()[:220]
        if data.get("detail") and not any(
            k in data for k in ("choices", "candidates", "output", "output_text", "content", "message", "response")
        ):
            return re.sub(r"\s+", " ", str(data["detail"])).strip()[:220]
        return ""

    @staticmethod
    def _extract_response_error_snippet(response) -> str:
        raw_body = MixaAI._read_response_text(response).strip()
        if not raw_body:
            return ""
        try:
            err_msg = MixaAI._extract_error_message(json.loads(raw_body))
            if err_msg:
                return err_msg
        except Exception:
            pass
        return re.sub(r"\s+", " ", raw_body)[:220]

    @staticmethod
    def _extract_text_from_content(content) -> str:
        """Mengekstrak teks dari field content bertipe string atau list of blocks."""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    val = block.get("text") or block.get("content") or ""
                    if isinstance(val, str) and val:
                        parts.append(val)
                elif isinstance(block, str) and block:
                    parts.append(block)
            return "\n".join(parts).strip()
        return str(content or "").strip() if content is not None else ""

    @staticmethod
    def _extract_openai_text(data: dict) -> str:
        """Mengekstrak teks output dari format OpenAI Chat Completions, Responses API, Anthropic, atau Ollama."""
        err_msg = MixaAI._extract_error_message(data)
        if err_msg:
            raise RuntimeError(f"Endpoint AI mengembalikan error: {err_msg}")

        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            c0 = choices[0]
            message = c0.get("message") if isinstance(c0.get("message"), dict) else {}
            delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}

            for candidate in (
                MixaAI._extract_text_from_content(message.get("content")),
                MixaAI._extract_text_from_content(delta.get("content")),
                c0.get("text") if isinstance(c0.get("text"), str) else "",
                MixaAI._extract_text_from_content(message.get("reasoning_content")),
                MixaAI._extract_text_from_content(delta.get("reasoning_content")),
            ):
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()

        if isinstance(data.get("output_text"), str) and data["output_text"].strip():
            return data["output_text"].strip()

        output_items = data.get("output")
        if isinstance(output_items, list):
            out_parts = []
            for item in output_items:
                if isinstance(item, dict):
                    txt = MixaAI._extract_text_from_content(item.get("content"))
                    if not txt and isinstance(item.get("text"), str):
                        txt = item["text"].strip()
                    if txt:
                        out_parts.append(txt)
            if out_parts:
                return "\n".join(out_parts).strip()

        if isinstance(data.get("content"), list):
            txt = MixaAI._extract_text_from_content(data["content"])
            if txt:
                return txt

        if isinstance(data.get("message"), dict):
            txt = MixaAI._extract_text_from_content(data["message"].get("content"))
            if txt:
                return txt

        if isinstance(data.get("response"), str) and data["response"].strip():
            return data["response"].strip()

        return ""

    @staticmethod
    def _extract_google_text(data: dict) -> str:
        """Mengekstrak teks output dari format Google Gemini generateContent."""
        err_msg = MixaAI._extract_error_message(data)
        if err_msg:
            raise RuntimeError(f"Endpoint AI mengembalikan error: {err_msg}")
        candidates = data.get("candidates") or []
        if not candidates or not isinstance(candidates[0], dict):
            return ""
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")]
        return "\n".join(texts).strip()

    @staticmethod
    def _extract_chunk_fragments(chunk: dict, provider: str) -> tuple[str, str]:
        """Mengembalikan tuple (content_piece, reasoning_piece) tanpa strip untuk merangkai stream."""
        err_msg = MixaAI._extract_error_message(chunk)
        if err_msg:
            raise RuntimeError(f"Endpoint AI mengembalikan error (stream): {err_msg}")

        if provider == "google":
            candidates = chunk.get("candidates") or []
            if candidates and isinstance(candidates[0], dict):
                parts = (candidates[0].get("content") or {}).get("parts") or []
                return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict) and p.get("text")), ""
            return "", ""

        chunk_type = str(chunk.get("type") or "")
        if chunk_type == "response.output_text.delta" and isinstance(chunk.get("delta"), str):
            return chunk["delta"], ""
        if chunk_type == "response.completed" and isinstance(chunk.get("response"), dict):
            return MixaAI._extract_openai_text(chunk["response"]), ""

        choices = chunk.get("choices") or []
        if choices and isinstance(choices[0], dict):
            c0 = choices[0]
            delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
            message = c0.get("message") if isinstance(c0.get("message"), dict) else {}
            content_piece = delta.get("content")
            if content_piece is None:
                content_piece = message.get("content")
            if content_piece is None and isinstance(c0.get("text"), str):
                content_piece = c0.get("text")
            reasoning_piece = delta.get("reasoning_content") or message.get("reasoning_content") or ""
            content_str = content_piece if isinstance(content_piece, str) else ""
            reasoning_str = reasoning_piece if isinstance(reasoning_piece, str) else ""
            return content_str, reasoning_str

        if isinstance(chunk.get("delta"), dict) and isinstance(chunk["delta"].get("text"), str):
            return chunk["delta"]["text"], ""

        if isinstance(chunk.get("message"), dict) and isinstance(chunk["message"].get("content"), str):
            return chunk["message"]["content"], ""

        if isinstance(chunk.get("response"), str):
            return chunk["response"], ""

        return "", ""

    @staticmethod
    def _parse_sse_text(raw_body: str, provider: str) -> str:
        """Merangkai teks dari respons Server-Sent Events (text/event-stream)."""
        content_parts = []
        reasoning_parts = []
        for raw_line in raw_body.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(":") or line.startswith("event:"):
                continue
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                chunk = json.loads(payload_str)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            c_piece, r_piece = MixaAI._extract_chunk_fragments(chunk, provider)
            if c_piece:
                content_parts.append(c_piece)
            elif r_piece and not content_parts:
                reasoning_parts.append(r_piece)

        if content_parts:
            return "".join(content_parts).strip()
        return "".join(reasoning_parts).strip()

    @staticmethod
    def _parse_ndjson_text(raw_body: str, provider: str) -> str:
        """Merangkai teks dari respons NDJSON (misal streaming Ollama tanpa prefix data:)."""
        lines = [ln.strip() for ln in raw_body.splitlines() if ln.strip()]
        if len(lines) < 2:
            return ""
        content_parts = []
        reasoning_parts = []
        for line in lines:
            try:
                chunk = json.loads(line)
            except ValueError:
                return ""
            if not isinstance(chunk, dict):
                return ""
            c_piece, r_piece = MixaAI._extract_chunk_fragments(chunk, provider)
            if c_piece:
                content_parts.append(c_piece)
            elif r_piece and not content_parts:
                reasoning_parts.append(r_piece)
        if content_parts:
            return "".join(content_parts).strip()
        return "".join(reasoning_parts).strip()

    def _parse_llm_response(self, response, provider: str, model: str) -> tuple[str, bool]:
        """Memparsing respons HTTP 2xx menjadi (teks_output, is_empty_body)."""
        raw_body = self._read_response_text(response)
        headers = getattr(response, "headers", None) or {}
        content_type = str(headers.get("Content-Type") or headers.get("content-type") or "").lower()
        status_code = getattr(response, "status_code", 200)

        if not raw_body.strip():
            return "", True

        stripped_left = raw_body.lstrip()
        if "text/event-stream" in content_type or stripped_left.startswith(("data:", "event:")):
            text = self._parse_sse_text(raw_body, provider)
            if not text:
                raise RuntimeError(
                    f"Stream SSE AI selesai tanpa teks output (HTTP {status_code}, model '{model}')."
                )
            return text, False

        try:
            data = json.loads(raw_body)
        except ValueError:
            ndjson_text = self._parse_ndjson_text(raw_body, provider)
            if ndjson_text:
                return ndjson_text, False
            snippet = re.sub(r"\s+", " ", raw_body).strip()[:200]
            raise RuntimeError(
                f"Respons AI bukan JSON valid (HTTP {status_code}, Content-Type: {content_type or '-'}): {snippet}"
            )

        if not isinstance(data, dict):
            raise RuntimeError(f"Format JSON AI tidak dikenali (tipe {type(data).__name__}).")

        text = self._extract_openai_text(data) if provider == "openai_compatible" else self._extract_google_text(data)
        if not text:
            raise RuntimeError(f"Respons JSON endpoint AI tidak berisi teks output (model '{model}').")
        return text, False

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
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            if url.endswith("/responses"):
                payload = {"model": model, "input": prompt, "stream": False}
            else:
                payload = {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "stream": False,
                }
            req_params = None
        else:
            if not api_key:
                raise ValueError("API Key Google Gemini belum dikonfigurasi di Config maupun .env server.")
            url = self._build_google_url(base_url, model)
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            req_params = {"key": api_key}

        def _send_once(req_headers: dict, req_payload: dict):
            kwargs = {"headers": dict(req_headers), "json": dict(req_payload), "timeout": timeout}
            if req_params is not None:
                kwargs["params"] = req_params
            return requests.post(url, **kwargs)

        last_err = "Tidak ada respons dari endpoint AI."
        for attempt in range(max_retries):
            try:
                cur_headers = dict(headers)
                cur_payload = dict(payload)
                response = _send_once(cur_headers, cur_payload)

                if response.status_code == 400 and provider == "openai_compatible":
                    err_snippet = self._extract_response_error_snippet(response)
                    err_lower = err_snippet.lower()
                    if "temperature" in err_lower and "temperature" in cur_payload:
                        cur_payload.pop("temperature", None)
                        response = _send_once(cur_headers, cur_payload)
                        if response.status_code == 400:
                            err_snippet = self._extract_response_error_snippet(response)
                            err_lower = err_snippet.lower()
                    if response.status_code == 400 and "stream" in err_lower and cur_payload.get("stream") is False:
                        cur_payload["stream"] = True
                        cur_headers["Accept"] = "text/event-stream"
                        response = _send_once(cur_headers, cur_payload)

                if response.status_code in (429, 500, 502, 503, 504):
                    detail = self._extract_response_error_snippet(response)
                    last_err = (
                        f"Server AI sibuk/error (HTTP {response.status_code}): {detail}"
                        if detail
                        else f"Server AI sibuk (HTTP {response.status_code})."
                    )
                    logging.warning(f"{last_err} Percobaan {attempt + 1}/{max_retries}...")
                    if attempt < max_retries - 1:
                        time.sleep(5)
                        continue
                    raise RuntimeError(last_err)

                if not response.ok:
                    snippet = self._extract_response_error_snippet(response)
                    raise RuntimeError(f"Endpoint AI menolak permintaan (HTTP {response.status_code}): {snippet}")

                text, is_empty = self._parse_llm_response(response, provider, model)
                if is_empty and provider == "openai_compatible" and cur_payload.get("stream") is False:
                    cur_payload["stream"] = True
                    cur_headers["Accept"] = "text/event-stream"
                    response = _send_once(cur_headers, cur_payload)
                    if not response.ok:
                        snippet = self._extract_response_error_snippet(response)
                        raise RuntimeError(f"Endpoint AI menolak permintaan stream (HTTP {response.status_code}): {snippet}")
                    text, is_empty = self._parse_llm_response(response, provider, model)

                if is_empty:
                    resp_headers = getattr(response, "headers", None) or {}
                    content_type = str(resp_headers.get("Content-Type") or resp_headers.get("content-type") or "-")
                    raise RuntimeError(
                        f"Endpoint AI mengembalikan body kosong (HTTP {response.status_code}, Content-Type: {content_type}). "
                        f"Cek URL, API key, dan klik 'Cek Model' untuk memastikan nama model '{model}' valid di proxy."
                    )
                return text

            except requests.exceptions.RequestException as e:
                last_err = f"Gagal menghubungi endpoint AI ({type(e).__name__})."
                logging.error(f"Error komunikasi MIXA AI [{provider}]: {type(e).__name__}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                raise RuntimeError(last_err)
            except RuntimeError:
                raise
            except ValueError as e:
                raise RuntimeError(f"Respons AI bukan JSON valid: {e}")
            except Exception as e:
                last_err = f"Error komunikasi MIXA AI: {type(e).__name__}"
                logging.error(f"{last_err}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                raise RuntimeError(last_err)

        raise RuntimeError(last_err)

    def fetch_models(
        self,
        provider: str = "google",
        base_url: str = "",
        api_key: str = "",
        timeout: int = 12,
    ) -> dict:
        """Mengambil daftar ID model yang tersedia dari endpoint /models provider aktif."""
        norm_provider, norm_url, resolved_key, _ = self._resolve_config(
            DEFAULT_MODEL,
            {"provider": provider, "base_url": base_url, "api_key": api_key, "model": DEFAULT_MODEL},
        )
        try:
            if norm_provider == "openai_compatible":
                models_url = self._build_openai_models_url(norm_url)
                headers = {"Accept": "application/json"}
                if resolved_key:
                    headers["Authorization"] = f"Bearer {resolved_key}"
                req_kwargs = {"headers": headers, "timeout": timeout}
            else:
                if not resolved_key:
                    raise ValueError("API Key Google Gemini belum dikonfigurasi di Config maupun .env server.")
                models_url = self._build_google_models_url(norm_url)
                req_kwargs = {"headers": {"Accept": "application/json"}, "params": {"key": resolved_key}, "timeout": timeout}
        except Exception as e:
            return {
                "ok": False,
                "provider": norm_provider,
                "resolved_url": norm_url,
                "models": [],
                "error": str(e),
            }

        try:
            response = requests.get(models_url, **req_kwargs)
            if not response.ok:
                snippet = self._extract_response_error_snippet(response)
                raise RuntimeError(f"Endpoint /models menolak permintaan (HTTP {response.status_code}): {snippet}")

            raw_body = self._read_response_text(response).strip()
            if not raw_body:
                raise RuntimeError(f"Endpoint /models mengembalikan body kosong (HTTP {response.status_code}).")
            data = json.loads(raw_body)
            if not isinstance(data, dict):
                raise RuntimeError("Format JSON daftar model tidak dikenali.")

            err_msg = self._extract_error_message(data)
            if err_msg:
                raise RuntimeError(f"Endpoint /models mengembalikan error: {err_msg}")

            raw_items = data.get("data") if isinstance(data.get("data"), list) else data.get("models")
            if not isinstance(raw_items, list):
                raw_items = []

            seen = set()
            models = []
            for item in raw_items:
                mid = ""
                if isinstance(item, dict):
                    mid = str(item.get("id") or item.get("name") or "").strip()
                elif isinstance(item, str):
                    mid = item.strip()
                if norm_provider == "google" and mid.startswith("models/"):
                    mid = mid[len("models/"):]
                if mid and mid not in seen:
                    seen.add(mid)
                    models.append(mid)
                    if len(models) >= 100:
                        break

            return {
                "ok": True,
                "provider": norm_provider,
                "resolved_url": models_url,
                "models": models,
                "error": "",
            }
        except requests.exceptions.RequestException as e:
            return {
                "ok": False,
                "provider": norm_provider,
                "resolved_url": models_url,
                "models": [],
                "error": f"Gagal menghubungi endpoint /models ({type(e).__name__}).",
            }
        except Exception as e:
            return {
                "ok": False,
                "provider": norm_provider,
                "resolved_url": models_url,
                "models": [],
                "error": str(e),
            }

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
                timeout=25,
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
