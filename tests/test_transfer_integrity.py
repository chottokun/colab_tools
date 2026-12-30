"""Unit tests for TransferReceipt and streaming MD5/Content-Length integrity checks."""

import hashlib
import http.client
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError, asdict
from unittest.mock import MagicMock, patch

from colab_mcp.agent.runner import ColabAgentHarness
from colab_mcp.errors import ChecksumMismatchError, TransportError
from colab_mcp.jupyter_proxy import JupyterProxy, TransferReceipt


class TestTransferIntegrity(unittest.TestCase):

    @patch("urllib.request.urlopen")
    def test_download_detailed_verifies_md5_and_sends_accept_encoding_identity(
        self, mock_urlopen
    ):
        payload = b"hello streaming world"
        expected_md5 = hashlib.md5(payload, usedforsecurity=False).hexdigest()
        resp = MagicMock()
        resp.headers = {"Content-Length": str(len(payload))}
        resp.read.side_effect = [b"hello ", b"streaming ", b"world", b""]
        mock_urlopen.return_value.__enter__.return_value = resp

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "out.bin")
            receipt = JupyterProxy.download_file_to_path_detailed(
                "https://rt.colab.google.com",
                "tok",
                "content/out.bin",
                dst,
                chunk_size=6,
                expected_md5=expected_md5.upper(),
            )
            self.assertIsInstance(receipt, TransferReceipt)
            self.assertEqual(receipt.remote_path, "content/out.bin")
            self.assertEqual(receipt.local_path, dst)
            self.assertEqual(receipt.bytes, len(payload))
            self.assertEqual(receipt.md5, expected_md5)
            self.assertEqual(receipt.expected_md5, expected_md5)
            self.assertTrue(receipt.md5_verified)
            self.assertIsNone(receipt.byte_range)
            self.assertEqual(receipt.content_length, len(payload))

            with self.assertRaises(FrozenInstanceError):
                receipt.bytes = 0  # type: ignore[misc]

            with open(dst, "rb") as f:
                self.assertEqual(f.read(), payload)

            sent_req = mock_urlopen.call_args[0][0]
            self.assertEqual(sent_req.get_header("Accept-encoding"), "identity")

    @patch("urllib.request.urlopen")
    def test_download_md5_mismatch_preserves_existing_file_and_cleans_tmp(
        self, mock_urlopen
    ):
        resp = MagicMock()
        resp.headers = {"Content-Length": "5"}
        resp.read.side_effect = [b"wrong", b""]
        mock_urlopen.return_value.__enter__.return_value = resp

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "keep.bin")
            with open(dst, "wb") as f:
                f.write(b"ORIGINAL")

            with self.assertRaises(ChecksumMismatchError) as ctx:
                JupyterProxy.download_file_to_path_detailed(
                    "https://rt.colab.google.com",
                    "tok",
                    "content/keep.bin",
                    dst,
                    expected_md5="0" * 32,
                )
            self.assertEqual(ctx.exception.phase, "response_partial")
            self.assertEqual(ctx.exception.expected_md5, "0" * 32)
            self.assertEqual(
                ctx.exception.actual_md5,
                hashlib.md5(b"wrong", usedforsecurity=False).hexdigest(),
            )
            self.assertEqual(ctx.exception.bytes_received, 5)

            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"ORIGINAL")
            self.assertEqual(os.listdir(tmpdir), ["keep.bin"])

    @patch("urllib.request.urlopen")
    def test_download_content_length_mismatch_vs_gzip_skip(self, mock_urlopen):
        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "data.bin")
            with open(dst, "wb") as f:
                f.write(b"SAFE")

            # Truncated identity response -> TransportError(phase="response_partial")
            resp_trunc = MagicMock()
            resp_trunc.headers = {"Content-Length": "20", "Content-Encoding": "identity"}
            resp_trunc.read.side_effect = [b"short", b""]
            mock_urlopen.return_value.__enter__.return_value = resp_trunc

            with self.assertRaises(TransportError) as ctx:
                JupyterProxy.download_file_to_path_detailed(
                    "https://rt.colab.google.com", "tok", "content/data.bin", dst
                )
            self.assertEqual(ctx.exception.phase, "response_partial")
            self.assertEqual(ctx.exception.received_bytes, 5)
            self.assertEqual(ctx.exception.expected_bytes, 20)
            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"SAFE")
            self.assertEqual(os.listdir(tmpdir), ["data.bin"])

            # Non-identity Content-Encoding (gzip) skips Content-Length mismatch check
            resp_gzip = MagicMock()
            resp_gzip.headers = {"Content-Length": "10", "Content-Encoding": "gzip"}
            resp_gzip.read.side_effect = [b"decompressed payload bytes", b""]
            mock_urlopen.return_value.__enter__.return_value = resp_gzip

            receipt = JupyterProxy.download_file_to_path_detailed(
                "https://rt.colab.google.com", "tok", "content/data.bin", dst
            )
            self.assertEqual(receipt.bytes, len(b"decompressed payload bytes"))
            self.assertEqual(receipt.content_length, 10)
            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"decompressed payload bytes")

    @patch("urllib.request.urlopen")
    def test_download_range_ignores_expected_md5(self, mock_urlopen):
        resp = MagicMock()
        resp.headers = {"Content-Length": "4"}
        resp.read.side_effect = [b"part", b""]
        mock_urlopen.return_value.__enter__.return_value = resp

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "chunk.bin")
            receipt = JupyterProxy.download_file_to_path_detailed(
                "https://rt.colab.google.com",
                "tok",
                "content/full.bin",
                dst,
                byte_range="bytes=0-3",
                expected_md5="f" * 32,
            )
            self.assertEqual(receipt.byte_range, "bytes=0-3")
            self.assertIsNone(receipt.expected_md5)
            self.assertFalse(receipt.md5_verified)
            self.assertEqual(
                receipt.md5, hashlib.md5(b"part", usedforsecurity=False).hexdigest()
            )
            sent_req = mock_urlopen.call_args[0][0]
            self.assertEqual(sent_req.get_header("Range"), "bytes=0-3")

    @patch("urllib.request.urlopen")
    def test_download_incomplete_read_cleans_tmp_and_preserves_existing(
        self, mock_urlopen
    ):
        resp = MagicMock()
        resp.headers = {"Content-Length": "50"}
        resp.read.side_effect = [
            b"abc",
            http.client.IncompleteRead(b"de", expected=47),
        ]
        mock_urlopen.return_value.__enter__.return_value = resp

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "existing.bin")
            with open(dst, "wb") as f:
                f.write(b"KEEP")

            with self.assertRaises(TransportError) as ctx:
                JupyterProxy.download_file_to_path_detailed(
                    "https://rt.colab.google.com", "tok", "content/existing.bin", dst
                )
            self.assertEqual(ctx.exception.phase, "response_partial")
            self.assertEqual(ctx.exception.partial_bytes, 2)
            self.assertEqual(ctx.exception.received_bytes, 3)
            self.assertEqual(ctx.exception.expected_bytes, 50)
            with open(dst, "rb") as f:
                self.assertEqual(f.read(), b"KEEP")
            self.assertEqual(os.listdir(tmpdir), ["existing.bin"])

    @patch("urllib.request.urlopen")
    def test_download_wrapper_returns_int_and_upload_detailed_returns_receipt(
        self, mock_urlopen
    ):
        # download_file_to_path backward-compatible int return
        dl_resp = MagicMock()
        dl_resp.headers = {"Content-Length": "6"}
        dl_resp.read.side_effect = [b"123456", b""]
        mock_urlopen.return_value.__enter__.return_value = dl_resp

        with tempfile.TemporaryDirectory() as tmpdir:
            dst = os.path.join(tmpdir, "num.bin")
            n = JupyterProxy.download_file_to_path(
                "https://rt.colab.google.com", "tok", "content/num.bin", dst
            )
            self.assertIs(type(n), int)
            self.assertEqual(n, 6)

            # upload_file_path_detailed single-shot and chunked
            src = os.path.join(tmpdir, "src.bin")
            data = b"0123456789ABCDEF"
            with open(src, "wb") as f:
                f.write(data)
            expected_md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()

            up_resp = MagicMock()
            up_resp.read.return_value = json.dumps({"name": "src.bin"}).encode("utf-8")
            mock_urlopen.return_value.__enter__.return_value = up_resp

            r_single = JupyterProxy.upload_file_path_detailed(
                "https://rt.colab.google.com",
                "tok",
                src,
                "content/src.bin",
                create_parents=False,
                chunk_size=1024,
            )
            self.assertEqual(r_single.bytes, len(data))
            self.assertEqual(r_single.md5, expected_md5)
            self.assertFalse(r_single.md5_verified)
            self.assertEqual(r_single.content_length, len(data))

            r_chunked = JupyterProxy.upload_file_path_detailed(
                "https://rt.colab.google.com",
                "tok",
                src,
                "content/src.bin",
                create_parents=False,
                chunk_size=6,
            )
            self.assertEqual(r_chunked.bytes, len(data))
            self.assertEqual(r_chunked.md5, expected_md5)
            self.assertFalse(r_chunked.md5_verified)

    @patch("colab_mcp.jupyter_proxy.JupyterProxy.download_file_to_path_detailed")
    @patch("colab_mcp.mcp_client.ColabMCPClient.execute_code")
    @patch("colab_mcp.mcp_client.ColabMCPClient.create_session")
    def test_sync_and_run_includes_downloads_receipts(
        self, mock_create_sess, mock_exec, mock_dl_detailed
    ):
        mock_create_sess.return_value = {
            "result": {"structuredContent": {"name": "runtimes/rt-1/sessions/s-1"}}
        }
        mock_exec.return_value = {
            "result": {"structuredContent": {"stdout": "done\n", "stderr": ""}}
        }
        sample_receipt = TransferReceipt(
            remote_path="content/result.tsv",
            local_path="/tmp/result.tsv",
            bytes=128,
            md5="a" * 32,
            expected_md5=None,
            md5_verified=False,
            byte_range=None,
            content_length=128,
        )
        mock_dl_detailed.return_value = sample_receipt

        harness = ColabAgentHarness(access_token="fake-token")
        harness.active_runtime = "runtimes/rt-1"
        harness.runtime_connection = {
            "url": "https://rt.colab.google.com",
            "token": "proxy-tok",
        }

        res = harness.sync_and_run(
            "print('done')", download_files={"content/result.tsv": "/tmp/result.tsv"}
        )
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["downloads"], [asdict(sample_receipt)])

        res_empty = harness.sync_and_run("print('no downloads')")
        self.assertEqual(res_empty["downloads"], [])


if __name__ == "__main__":
    unittest.main()
