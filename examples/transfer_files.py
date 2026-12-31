"""Google Colab ランタイムプロキシ経由でファイルを直接送受信するサンプル。
"""

import os
import tempfile

from colab_mcp import ColabMCPClient, JupyterProxy
from colab_mcp.mcp_client import extract_tool_payload


def main():
    client = ColabMCPClient()
    # 公式 MCP レスポンス（structuredContent 等）から稼働中ランタイム一覧を抽出する
    payload = extract_tool_payload(client.list_runtimes())
    runtimes = payload.get("runtimes", [])
    if not runtimes:
        print("アクティブなランタイムが見つかりません。")
        return

    rt = runtimes[0]
    rt_name = rt["name"]
    conn = rt.get("connectionInfo", {})
    url = conn.get("url")
    token = conn.get("token")
    if not url or not token:
        print(f"ランタイム {rt_name} の接続情報が取得できません。")
        return

    print(f"接続先ランタイム: {rt_name}")

    # 1) 小さなバイナリをメモリから直接アップロード／ダウンロード
    data = b"Hello from local machine to Google Colab!"
    upload_res = JupyterProxy.upload_file(url, token, "content/hello.txt", data)
    print("アップロード結果:", upload_res)

    downloaded = JupyterProxy.download_file(url, token, "content/hello.txt")
    print("ダウンロード内容:", downloaded.decode("utf-8"))

    # 2) ファイルパス指定のストリーミング転送 + 着弾検証（推奨）
    #    - upload_file_path_verified: リモートのサイズと MD5 を照合し md5_verified=True を返す
    #      （不一致は ChecksumMismatchError、欠損・途中切断は response_partial として再送しない）
    #    - download_file_to_path_detailed: expected_md5 照合後に os.replace で原子置換
    with tempfile.TemporaryDirectory() as tmp:
        local_src = os.path.join(tmp, "payload.bin")
        with open(local_src, "wb") as f:
            f.write(os.urandom(1024 * 1024))

        up = JupyterProxy.upload_file_path_verified(
            url, token, local_src, "content/payload.bin"
        )
        print(f"検証付きアップロード: bytes={up.bytes} md5={up.md5} verified={up.md5_verified}")

        down = JupyterProxy.download_file_to_path_detailed(
            url,
            token,
            "content/payload.bin",
            os.path.join(tmp, "roundtrip.bin"),
            expected_md5=up.md5,
        )
        print(f"検証付きダウンロード: bytes={down.bytes} verified={down.md5_verified}")


if __name__ == "__main__":
    main()
