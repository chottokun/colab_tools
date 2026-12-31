"""Direct file transfer support with running Colab runtimes.

Uses authenticated connection URL and X-Colab-Runtime-Proxy-Token header.
Complies with Colab Jupyter Contents API rules:
- Paths are absolute without leading slash (e.g. `content/data.csv` for `/content/data.csv`).
- Parent directories must exist (created one level per request with `{"type": "directory"}`).
- Each request must stay under 50 MB; larger files are chunked (`chunk`: 1, 2, ..., -1).
- Downloads support HTTP `Range` requests.
"""

import base64
import hashlib
import http.client
import json
import os
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from ._http import classify_url_error_phase
from .config import ColabConfig
from .errors import ChecksumMismatchError, TransportError, is_account_restriction_error


@dataclass(frozen=True)
class TransferReceipt:
    """Immutable receipt describing a completed streaming file transfer."""

    remote_path: str
    local_path: str
    bytes: int
    md5: str
    expected_md5: Optional[str] = None
    md5_verified: bool = False
    byte_range: Optional[str] = None
    content_length: Optional[int] = None


class JupyterProxy:
    """Handles direct file transfers with Colab runtime Jupyter proxy."""

    # Keep raw chunk size well under 50 MB (base64 expands by ~33%, so 30 MB -> ~40 MB)
    DEFAULT_CHUNK_SIZE_BYTES = 30 * 1024 * 1024

    @staticmethod
    def _validate_url(url: str) -> None:
        ColabConfig.validate_url(url)

    @staticmethod
    def _encode_remote_path(remote_path: str) -> str:
        """リモートパスを URL 安全な形式へパーセントエンコードする。"""
        return urllib.parse.quote(remote_path.lstrip("/"), safe="/")

    @classmethod
    def ensure_directory(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_dir: str,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        """Creates parent directories one level at a time via Jupyter Contents API."""
        clean_url = runtime_url.rstrip("/")
        clean_dir = remote_dir.strip("/")
        if not clean_dir:
            return

        parts = [p for p in clean_dir.split("/") if p]
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            # `/content` always exists on Colab runtimes
            if current == "content":
                continue
            url = f"{clean_url}/api/contents/{cls._encode_remote_path(current)}"
            cls._validate_url(url)
            payload = json.dumps({"type": "directory"}).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "X-Colab-Runtime-Proxy-Token": proxy_token,
            }
            req = urllib.request.Request(url, data=payload, headers=headers, method="PUT")
            try:
                with urllib.request.urlopen(req, timeout=timeout):  # nosec B310
                    pass
            except urllib.error.HTTPError as e:
                # 409 Conflict indicates directory already exists
                if e.code != 409:
                    err = e.read().decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"Directory creation failed for '{current}' [HTTP {e.code}]: {err}"
                    ) from e

    @classmethod
    def _prepare_upload_url(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        create_parents: bool,
        timeout: int,
    ) -> str:
        """アップロード先 URL を構築・検証し、必要なら親ディレクトリを作成する。"""
        clean_url = runtime_url.rstrip("/")
        clean_path = remote_path.lstrip("/")
        url = f"{clean_url}/api/contents/{cls._encode_remote_path(clean_path)}"
        cls._validate_url(url)

        if create_parents and "/" in clean_path:
            parent_dir = clean_path.rsplit("/", 1)[0]
            cls.ensure_directory(clean_url, proxy_token, parent_dir, timeout=timeout)
        return url

    @classmethod
    def _put_file_chunk(
        cls,
        url: str,
        proxy_token: str,
        piece: bytes,
        chunk_num: Optional[int],
        timeout: int,
    ) -> Dict[str, Any]:
        """ファイルデータまたは 1 チャンクを Jupyter Contents API へ PUT 送信する。"""
        headers = {
            "Content-Type": "application/json",
            "X-Colab-Runtime-Proxy-Token": proxy_token,
        }
        body: Dict[str, Any] = {
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(piece).decode("ascii"),
        }
        if chunk_num is not None:
            body["chunk"] = chunk_num

        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=headers, method="PUT")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if chunk_num is not None:
                raise TransportError(
                    f"Chunked upload failed at chunk {chunk_num} [HTTP {e.code}]: {err}",
                    phase="server_error",
                    http_status=e.code,
                ) from e
            raise TransportError(
                f"File upload failed [HTTP {e.code}]: {err}",
                phase="server_error",
                http_status=e.code,
            ) from e
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
        ) as e:
            partial = len(getattr(e, "partial", None) or b"")
            target = f"chunk {chunk_num}" if chunk_num is not None else "file upload"
            raise TransportError(
                f"Incomplete response during {target} ({partial} partial bytes): {e}",
                phase="response_partial",
                partial_bytes=partial,
            ) from e
        except (TimeoutError, BrokenPipeError) as e:
            raise TransportError(
                f"Upload interrupted: {e}",
                phase="maybe_sent",
            ) from e
        except urllib.error.URLError as e:
            raise TransportError(
                f"Upload transport error: {e}",
                phase=classify_url_error_phase(e),
            ) from e

    @classmethod
    def upload_file(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        content: bytes,
        create_parents: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> Dict[str, Any]:
        """Uploads file content to the Colab runtime (`/content/...`).

        Automatically creates missing parent directories and chunks files larger
        than `chunk_size` to comply with Colab's 50 MB per-request limit.
        """
        url = cls._prepare_upload_url(
            runtime_url, proxy_token, remote_path, create_parents, timeout
        )

        # Single-shot upload for files within chunk_size
        if len(content) <= chunk_size:
            return cls._put_file_chunk(url, proxy_token, content, None, timeout)

        # Chunked upload: chunk = 1, 2, ..., -1 on final piece
        total_len = len(content)
        offset = 0
        chunk_idx = 1
        last_resp: Dict[str, Any] = {}

        while offset < total_len:
            end = min(offset + chunk_size, total_len)
            piece = content[offset:end]
            is_last = end >= total_len
            chunk_num = -1 if is_last else chunk_idx
            last_resp = cls._put_file_chunk(url, proxy_token, piece, chunk_num, timeout)
            offset = end
            chunk_idx += 1

        return last_resp

    @classmethod
    def upload_file_path(
        cls,
        runtime_url: str,
        proxy_token: str,
        local_path: str,
        remote_path: str,
        create_parents: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> Dict[str, Any]:
        """ローカルファイルをチャンク単位でストリーミング読み込みしアップロードする。"""
        url = cls._prepare_upload_url(
            runtime_url, proxy_token, remote_path, create_parents, timeout
        )
        total_len = os.path.getsize(local_path)

        with open(local_path, "rb") as f:
            if total_len <= chunk_size:
                return cls._put_file_chunk(url, proxy_token, f.read(), None, timeout)

            offset = 0
            chunk_idx = 1
            last_resp: Dict[str, Any] = {}
            while offset < total_len:
                piece = f.read(chunk_size)
                if not piece:
                    break
                end = offset + len(piece)
                is_last = end >= total_len
                chunk_num = -1 if is_last else chunk_idx
                last_resp = cls._put_file_chunk(
                    url, proxy_token, piece, chunk_num, timeout
                )
                offset = end
                chunk_idx += 1
            return last_resp

    @classmethod
    def upload_file_path_detailed(
        cls,
        runtime_url: str,
        proxy_token: str,
        local_path: str,
        remote_path: str,
        create_parents: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> TransferReceipt:
        """ローカルファイルをチャンク単位でストリーミング送信し、送信前ファイルの md5 を TransferReceipt で返す。

        注: サーバ側着弾検証そのものは範囲外（md5_verified は常に False）。
        """
        url = cls._prepare_upload_url(
            runtime_url, proxy_token, remote_path, create_parents, timeout
        )
        total_len = os.path.getsize(local_path)
        hasher = hashlib.md5(usedforsecurity=False)
        total_bytes = 0

        with open(local_path, "rb") as f:
            if total_len <= chunk_size:
                piece = f.read()
                hasher.update(piece)
                total_bytes += len(piece)
                cls._put_file_chunk(url, proxy_token, piece, None, timeout)
            else:
                offset = 0
                chunk_idx = 1
                while offset < total_len:
                    piece = f.read(chunk_size)
                    if not piece:
                        break
                    hasher.update(piece)
                    total_bytes += len(piece)
                    end = offset + len(piece)
                    is_last = end >= total_len
                    chunk_num = -1 if is_last else chunk_idx
                    cls._put_file_chunk(url, proxy_token, piece, chunk_num, timeout)
                    offset = end
                    chunk_idx += 1

        return TransferReceipt(
            remote_path=remote_path,
            local_path=local_path,
            bytes=total_bytes,
            md5=hasher.hexdigest(),
            expected_md5=None,
            md5_verified=False,
            byte_range=None,
            content_length=total_bytes,
        )

    @staticmethod
    def _is_fallback_eligible_upload_error(err: Exception) -> bool:
        """Determine whether an upload failure may safely use a fallback transport.

        Strictly forbids fallback on ``response_partial``, ``maybe_sent``,
        authentication/authorization errors (401/403), and account restrictions.
        """
        if is_account_restriction_error(err):
            return False
        if isinstance(err, TransportError):
            if err.phase in ("response_partial", "maybe_sent"):
                return False
            if err.phase == "not_sent":
                return True
            if err.phase == "server_error":
                if err.http_status in (401, 403):
                    return False
                if err.http_status is None:
                    return True
                return err.http_status in (
                    400,
                    404,
                    405,
                    413,
                    415,
                    500,
                    502,
                    503,
                    504,
                )
            return False
        msg = str(err).lower()
        if "http 401" in msg or "http 403" in msg:
            return False
        markers = (
            "http 400",
            "http 404",
            "http 405",
            "http 413",
            "http 415",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "payload too large",
            "request entity too large",
        )
        return any(m in msg for m in markers)

    @classmethod
    def stat_remote_file_via_http(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        *,
        chunk_size: int = 1024 * 1024,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> Dict[str, Any]:
        """Compute remote file existence, byte size, and MD5 by streaming over HTTP."""
        req = cls._build_download_request(runtime_url, proxy_token, remote_path)
        hasher = hashlib.md5(usedforsecurity=False)
        total_bytes = 0
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                while True:
                    buf = resp.read(chunk_size)
                    if not buf:
                        break
                    hasher.update(buf)
                    total_bytes += len(buf)
            return {
                "exists": True,
                "bytes": total_bytes,
                "md5": hasher.hexdigest(),
            }
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return {"exists": False, "bytes": 0, "md5": None}
            err = e.read().decode("utf-8", errors="replace")
            raise TransportError(
                f"Remote file stat failed [HTTP {e.code}]: {err}",
                phase="server_error",
                http_status=e.code,
            ) from e
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
        ) as e:
            partial = len(getattr(e, "partial", None) or b"")
            raise TransportError(
                f"Incomplete response during remote file stat for '{remote_path}' "
                f"({partial} partial bytes): {e}",
                phase="response_partial",
                partial_bytes=partial,
                received_bytes=total_bytes,
            ) from e

    @classmethod
    def verify_upload_landing(
        cls,
        receipt: TransferReceipt,
        *,
        remote_stat_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        runtime_url: Optional[str] = None,
        proxy_token: Optional[str] = None,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> TransferReceipt:
        """Verify remote existence, byte size, and MD5 against a pre-upload receipt."""
        if remote_stat_fn is not None:
            stat = remote_stat_fn(receipt.remote_path)
        else:
            if not runtime_url or not proxy_token:
                raise ValueError(
                    "Either remote_stat_fn or both runtime_url and proxy_token are required."
                )
            stat = cls.stat_remote_file_via_http(
                runtime_url, proxy_token, receipt.remote_path, timeout=timeout
            )

        if not stat.get("exists"):
            raise TransportError(
                f"Uploaded file missing on remote runtime: '{receipt.remote_path}'",
                phase="response_partial",
                received_bytes=0,
                expected_bytes=receipt.bytes,
            )
        remote_bytes = int(stat.get("bytes", 0))
        if remote_bytes != receipt.bytes:
            raise TransportError(
                f"Uploaded byte count mismatch for '{receipt.remote_path}': "
                f"remote has {remote_bytes} bytes, expected {receipt.bytes} bytes",
                phase="response_partial",
                partial_bytes=remote_bytes,
                received_bytes=remote_bytes,
                expected_bytes=receipt.bytes,
            )
        expected = receipt.md5.lower()
        remote_md5 = str(stat.get("md5") or "").lower()
        if not remote_md5 or remote_md5 != expected:
            raise ChecksumMismatchError(
                f"Uploaded MD5 checksum mismatch for '{receipt.remote_path}': "
                f"expected {expected}, got {remote_md5 or '<missing>'}",
                expected_md5=expected,
                actual_md5=remote_md5,
                bytes_received=remote_bytes,
            )
        return TransferReceipt(
            remote_path=receipt.remote_path,
            local_path=receipt.local_path,
            bytes=receipt.bytes,
            md5=expected,
            expected_md5=expected,
            md5_verified=True,
            byte_range=receipt.byte_range,
            content_length=receipt.content_length,
        )

    @classmethod
    def upload_file_path_verified(
        cls,
        runtime_url: str,
        proxy_token: str,
        local_path: str,
        remote_path: str,
        *,
        create_parents: bool = True,
        chunk_size: int = DEFAULT_CHUNK_SIZE_BYTES,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
        verify_landing: bool = True,
        remote_stat_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        fallback_uploader: Optional[Callable[[str, str], TransferReceipt]] = None,
    ) -> TransferReceipt:
        """Upload a file with optional safe fallback and server-side landing verification."""
        try:
            receipt = cls.upload_file_path_detailed(
                runtime_url,
                proxy_token,
                local_path,
                remote_path,
                create_parents=create_parents,
                chunk_size=chunk_size,
                timeout=timeout,
            )
        except Exception as e:
            if fallback_uploader is not None and cls._is_fallback_eligible_upload_error(e):
                receipt = fallback_uploader(local_path, remote_path)
            else:
                raise

        if verify_landing and not receipt.md5_verified:
            return cls.verify_upload_landing(
                receipt,
                remote_stat_fn=remote_stat_fn,
                runtime_url=runtime_url,
                proxy_token=proxy_token,
                timeout=timeout,
            )
        return receipt

    @staticmethod
    def _get_response_header(resp: Any, name: str) -> Optional[str]:
        """レスポンスヘッダから値を大文字小文字非区別で安全に取得する（MagicMock は無視）。"""
        headers = getattr(resp, "headers", None)
        if headers is None:
            return None
        target = name.lower()
        items_fn = getattr(headers, "items", None)
        if callable(items_fn):
            try:
                raw_items = items_fn()
            except Exception:
                raw_items = None
            if isinstance(raw_items, (list, tuple)) or isinstance(headers, dict):
                for k, v in raw_items:
                    if isinstance(k, str) and k.lower() == target:
                        if isinstance(v, (str, int)) and not isinstance(v, bool):
                            return str(v).strip()
                        return None
        get_fn = getattr(headers, "get", None)
        if callable(get_fn):
            try:
                val = get_fn(name)
            except Exception:
                return None
            if isinstance(val, (str, int)) and not isinstance(val, bool):
                return str(val).strip()
        return None

    @classmethod
    def _build_download_request(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        byte_range: Optional[str] = None,
    ) -> urllib.request.Request:
        """ファイルダウンロード用の HTTP GET リクエストを構築する。"""
        clean_url = runtime_url.rstrip("/")
        url = f"{clean_url}/files/{cls._encode_remote_path(remote_path)}"
        cls._validate_url(url)

        headers = {
            "X-Colab-Runtime-Proxy-Token": proxy_token,
            "Accept-Encoding": "identity",
        }
        if byte_range:
            headers["Range"] = byte_range
        return urllib.request.Request(url, headers=headers, method="GET")

    @classmethod
    def download_file(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        byte_range: Optional[str] = None,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> bytes:
        """Downloads raw bytes of a file from the Colab runtime.

        Args:
            runtime_url: connectionInfo.url from get_runtime
            proxy_token: connectionInfo.token
            remote_path: Source path (e.g. 'content/output.csv')
            byte_range: Optional HTTP Range header value (e.g. 'bytes=0-1023')
        """
        req = cls._build_download_request(
            runtime_url, proxy_token, remote_path, byte_range=byte_range
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                return resp.read()
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"File download failed [HTTP {e.code}]: {err}") from e
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
        ) as e:
            partial = len(getattr(e, "partial", None) or b"")
            raise TransportError(
                f"Incomplete response during file download ({partial} partial bytes): {e}",
                phase="response_partial",
                partial_bytes=partial,
            ) from e

    @classmethod
    def download_file_to_path_detailed(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        local_path: str,
        byte_range: Optional[str] = None,
        chunk_size: int = 1024 * 1024,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
        expected_md5: Optional[str] = None,
    ) -> TransferReceipt:
        """リモートファイルをストリーミングダウンロードし、完全性検査後に原子置換して TransferReceipt を返す。

        契約:
        - ``byte_range`` 指定時は部分チャンクに対する全体 md5 照合の誤検知を防ぐため
          ``expected_md5`` を無視して ``None`` として扱い、``md5_verified=False`` を返す。
          全量結合後に呼び出し元で全体 md5 を検証すること。
        - ``Content-Encoding`` が空または ``identity`` 以外のときは、圧縮前後サイズ差による
          誤検知を避けるため ``Content-Length`` 照合をスキップする。
        - ``Content-Length`` / ``expected_md5`` 照合は ``os.replace()`` の前に実施し、
          不一致時は一時ファイルのみ削除して既存ファイルには一切触れない。
        """
        req = cls._build_download_request(
            runtime_url, proxy_token, remote_path, byte_range=byte_range
        )
        effective_expected_md5 = (
            None if byte_range else (expected_md5.lower() if expected_md5 else None)
        )
        parent = os.path.dirname(os.path.abspath(local_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        total_bytes = 0
        content_length: Optional[int] = None
        content_encoding = ""
        hasher = hashlib.md5(usedforsecurity=False)
        tmp_path: Optional[str] = None
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                raw_cl = cls._get_response_header(resp, "Content-Length")
                if raw_cl is not None:
                    try:
                        content_length = int(raw_cl)
                    except ValueError:
                        content_length = None
                raw_ce = cls._get_response_header(resp, "Content-Encoding")
                if raw_ce is not None:
                    content_encoding = raw_ce.lower()

                with tempfile.NamedTemporaryFile(
                    dir=parent or ".", prefix=".colab_dl_", delete=False
                ) as tmp_file:
                    tmp_path = tmp_file.name
                    while True:
                        buf = resp.read(chunk_size)
                        if not buf:
                            break
                        tmp_file.write(buf)
                        hasher.update(buf)
                        total_bytes += len(buf)

            if (
                content_length is not None
                and content_encoding in ("", "identity")
                and total_bytes != content_length
            ):
                raise TransportError(
                    f"Downloaded byte count mismatch for '{remote_path}': "
                    f"received {total_bytes} bytes, expected {content_length} bytes",
                    phase="response_partial",
                    partial_bytes=total_bytes,
                    received_bytes=total_bytes,
                    expected_bytes=content_length,
                )

            actual_md5 = hasher.hexdigest()
            md5_verified = False
            if effective_expected_md5 is not None:
                if actual_md5 != effective_expected_md5:
                    raise ChecksumMismatchError(
                        f"MD5 checksum mismatch for '{remote_path}': "
                        f"expected {effective_expected_md5}, got {actual_md5}",
                        expected_md5=effective_expected_md5,
                        actual_md5=actual_md5,
                        bytes_received=total_bytes,
                    )
                md5_verified = True

            os.replace(tmp_path, local_path)
            tmp_path = None
            return TransferReceipt(
                remote_path=remote_path,
                local_path=local_path,
                bytes=total_bytes,
                md5=actual_md5,
                expected_md5=effective_expected_md5,
                md5_verified=md5_verified,
                byte_range=byte_range,
                content_length=content_length,
            )
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"File download failed [HTTP {e.code}]: {err}") from e
        except (
            http.client.IncompleteRead,
            http.client.RemoteDisconnected,
            ConnectionResetError,
        ) as e:
            partial = len(getattr(e, "partial", None) or b"")
            raise TransportError(
                f"Incomplete response during file download for '{remote_path}' "
                f"({partial} partial bytes): {e}",
                phase="response_partial",
                partial_bytes=partial,
                received_bytes=total_bytes,
                expected_bytes=content_length,
            ) from e
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @classmethod
    def download_file_to_path(
        cls,
        runtime_url: str,
        proxy_token: str,
        remote_path: str,
        local_path: str,
        byte_range: Optional[str] = None,
        chunk_size: int = 1024 * 1024,
        timeout: int = ColabConfig.DEFAULT_HTTP_TIMEOUT,
    ) -> int:
        """リモートファイルをローカルファイルへストリーミングダウンロードし、バイト数を返す。"""
        return cls.download_file_to_path_detailed(
            runtime_url,
            proxy_token,
            remote_path,
            local_path,
            byte_range=byte_range,
            chunk_size=chunk_size,
            timeout=timeout,
            expected_md5=None,
        ).bytes
