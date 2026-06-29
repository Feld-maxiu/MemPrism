"""Serve WebShop reset/step over localhost HTTP.

Run this in the server environment that has WebShop installed, then run
scripts/evaluate_react_webshop_qwen.py from the model environment with
--env-server-url pointing at this process.
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from evaluate_react_webshop_qwen import (
    DEFAULT_CLICK_ITEM_NAME,
    DEFAULT_DATA_ROOT,
    DEFAULT_HUMAN_GOALS,
    DEFAULT_STATE_FORMAT,
    PaperWebshopActionWrapper,
    configure_webshop_imports,
    resolve_data_file,
)


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def to_jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=json_default, ensure_ascii=False))


def build_env(args):
    configure_webshop_imports(args.data_root)
    from env import WebEnv

    env_args = SimpleNamespace(
        state_format=args.state_format,
        num=args.num_products,
        human_goals=args.human_goals,
        get_image=0,
        num_prev_obs=0,
        num_prev_actions=0,
        click_item_name=args.click_item_name,
        step_limit=args.max_episode_steps,
        harsh_reward=0,
        go_to_item=0,
        go_to_search=0,
        ban_buy=args.ban_buy,
        extra_search_path="",
        file_path=resolve_data_file(args.data_root, args.file_path, "items_shuffle_1000.json"),
        attr_path=resolve_data_file(args.data_root, args.attr_path, "items_ins_v2_1000.json"),
    )
    return PaperWebshopActionWrapper(WebEnv(env_args, split=args.split, id=f"{args.split}_react_rpc_"))


class WebShopRpcHandler(BaseHTTPRequestHandler):
    env = None

    def do_GET(self) -> None:
        if self.path == "/health":
            self.write_json({"ok": True})
            return
        self.write_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        try:
            payload = self.read_json()
            if self.path == "/reset":
                observation, info = self.env.reset(int(payload["idx"]))
                self.write_json({"observation": observation, "info": to_jsonable(info)})
                return
            if self.path == "/step":
                observation, reward, done, info = self.env.step(str(payload["action"]))
                self.write_json(
                    {
                        "observation": observation,
                        "reward": float(reward),
                        "done": bool(done),
                        "info": to_jsonable(info),
                    }
                )
                return
            if self.path == "/close":
                self.env.close()
                self.write_json({"ok": True})
                return
            self.write_json({"error": "not found"}, status=404)
        except Exception as exc:
            self.write_json({"error": str(exc)}, status=500)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def write_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, default=json_default, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a local WebShop env for cross-conda evaluation.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--file-path", default=None)
    parser.add_argument("--attr-path", default=None)
    parser.add_argument("--split", choices=["test", "eval", "train"], default="test")
    parser.add_argument("--max-episode-steps", type=int, default=15)
    parser.add_argument("--state-format", default=DEFAULT_STATE_FORMAT)
    parser.add_argument("--human-goals", type=int, default=DEFAULT_HUMAN_GOALS)
    parser.add_argument("--num-products", type=int, default=None)
    parser.add_argument("--click-item-name", type=int, default=DEFAULT_CLICK_ITEM_NAME)
    parser.add_argument("--ban-buy", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_root:
        os.environ["WEBSHOP_DATA_ROOT"] = args.data_root
    Path(args.data_root).expanduser()
    WebShopRpcHandler.env = build_env(args)
    server = ThreadingHTTPServer((args.host, args.port), WebShopRpcHandler)
    print(f"WebShop env RPC server listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
