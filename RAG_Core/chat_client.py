#!/usr/bin/env python3
"""
MB Bank RAG Chatbot CLI Client
Usage:
    python chat_client.py
    python chat_client.py --url http://localhost:18501
    python chat_client.py "Vay mua nhà 500 triệu trong 60 tháng mỗi tháng trả bao nhiêu?"
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import requests


class MBChatClient:
    def __init__(self, base_url: str = None):
        self.base_url = (base_url or os.getenv("RAG_API_URL", "http://localhost:8522")).rstrip("/")
        self.session = requests.Session()

    def check_health(self) -> bool:
        try:
            resp = self.session.get(f"{self.base_url}/health", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                print(f"🟢 API Status: {data.get('status')} — {data.get('message')}")
                return True
            print(f"🔴 API Error: HTTP {resp.status_code}")
            return False
        except Exception as e:
            print(f"❌ Connection Error ({self.base_url}): {e}")
            return False

    def send_streaming(self, question: str, history: List[Dict[str, str]] = None) -> str:
        payload = {"question": question, "history": history or [], "stream": True}
        print(f"\n❓ {question}")
        print("-" * 70)
        full_answer = ""

        try:
            with self.session.post(
                f"{self.base_url}/chat", json=payload, stream=True, timeout=90
            ) as resp:
                if resp.status_code != 200:
                    print(f"🔴 HTTP {resp.status_code}: {resp.text[:200]}")
                    return ""

                for raw in resp.iter_lines():
                    if not raw:
                        continue
                    line = raw.decode("utf-8")
                    if not line.startswith("data: "):
                        continue
                    try:
                        chunk = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue

                    ctype = chunk.get("type")
                    if ctype == "chunk":
                        content = chunk.get("content", "")
                        full_answer += content
                        print(content, end="", flush=True)
                    elif ctype == "references":
                        refs = chunk.get("references") or []
                        if refs:
                            print(f"\n\n📚 Nguồn tham khảo ({len(refs)}):")
                            for i, ref in enumerate(refs, 1):
                                doc_num = f" [{ref['doc_number']}]" if ref.get("doc_number") else ""
                                status = f" ({ref['effective_status']})" if ref.get("effective_status") else ""
                                page = f" — trang {ref['page_num']}" if ref.get("page_num") else ""
                                url = f" -> {ref['url']}" if ref.get("url") else ""
                                print(
                                    f"   {i}. [{ref.get('type')}] {ref.get('filename') or ref.get('document_id')}"
                                    f"{doc_num}{status}{page}{url}"
                                )
                    elif ctype == "error":
                        print(f"\n❌ Lỗi: {chunk.get('content')}")

            print("\n" + "-" * 70)
            return full_answer
        except Exception as e:
            print(f"\n❌ Request error: {e}")
            return ""

    def send_non_streaming(self, question: str, history: List[Dict[str, str]] = None) -> dict:
        payload = {"question": question, "history": history or [], "stream": False}
        resp = self.session.post(f"{self.base_url}/chat", json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        print(f"\n💬 {data.get('answer', '')}")
        return data

    def interactive_mode(self):
        print("=" * 70)
        print("MB BANK INTERNAL RAG CHATBOT — CLI CLIENT")
        print(f"   Endpoint: {self.base_url}")
        print("=" * 70)

        if not self.check_health():
            return

        print("Lệnh nhanh: /clear (xóa lịch sử), /quit (thoát)\n")
        history: List[Dict[str, str]] = []

        while True:
            try:
                question = input("👤 Bạn: ").strip()
                if not question:
                    continue
                if question == "/quit":
                    print("👋 Tạm biệt!")
                    break
                if question == "/clear":
                    history.clear()
                    print("🗑️  Đã xóa lịch sử hội thoại.")
                    continue

                answer = self.send_streaming(question, history=history)
                history.append({"role": "user", "content": question})
                if answer:
                    history.append({"role": "assistant", "content": answer})
            except KeyboardInterrupt:
                print("\n👋 Tạm biệt!")
                break


def main():
    parser = argparse.ArgumentParser(description="MB Bank Internal RAG Chatbot CLI Client")
    parser.add_argument("question", nargs="?", default=None, help="Câu hỏi đơn (bỏ trống để mở chế độ chat)")
    parser.add_argument("--url", default=None, help="Base URL của RAG API (default: http://localhost:8522)")
    parser.add_argument("--no-stream", action="store_true", help="Gọi API ở chế độ non-streaming")
    args = parser.parse_args()

    client = MBChatClient(base_url=args.url)
    if args.question:
        if args.no_stream:
            client.send_non_streaming(args.question)
        else:
            client.send_streaming(args.question)
    else:
        client.interactive_mode()


if __name__ == "__main__":
    main()
