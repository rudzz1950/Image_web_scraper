"""Dead-Letter Queue (q.dlq) inspection, replay, and purge CLI.

Usage:
  python -m distributed.dlq list --limit 20
  python -m distributed.dlq replay --routing-key eval.gpu --limit 50
  python -m distributed.dlq purge --yes
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from distributed.broker import MessageBroker, RabbitMQBroker
from distributed.config import DistributedConfig


def run_dlq_command(broker: MessageBroker, args: argparse.Namespace) -> int:
    if args.command == "list":
        items = broker.inspect_dlq(limit=args.limit)
        if args.json:
            print(json.dumps(items, indent=2, ensure_ascii=False))
            return 0
        if not items:
            print("DLQ (q.dlq) is empty.")
            return 0
        print(f"Found {len(items)} dead-lettered message(s) in q.dlq:")
        for idx, item in enumerate(items, 1):
            payload = item.get("payload")
            job_id = payload.get("job_id", "—") if isinstance(payload, dict) else "raw"
            fname = payload.get("filename", payload.get("query", "—")) if isinstance(payload, dict) else "invalid-json"
            print(
                f"  {idx:2d}. key={item['routing_key']} | retries={item['retry_count']} | "
                f"job={job_id} | item={fname} | err={item['last_error']}"
            )
        return 0

    if args.command == "replay":
        replayed = broker.replay_dlq(
            limit=args.limit,
            routing_key_filter=args.routing_key,
        )
        print(f"Replayed {replayed} message(s) from q.dlq back onto curator.events.")
        return 0

    if args.command == "purge":
        if not args.yes:
            print("Refusing to purge q.dlq without --yes.", file=sys.stderr)
            return 2
        purged = broker.purge_dlq()
        print(f"Purged {purged} message(s) from q.dlq.")
        return 0

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect, replay, or purge RabbitMQ Dead-Letter Queue (q.dlq).")
    parser.add_argument("--rabbitmq-url", default=DistributedConfig.rabbitmq_url)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="Peek dead-lettered messages without deleting them")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--json", action="store_true")

    p_replay = sub.add_parser("replay", help="Republish messages from q.dlq back onto curator.events")
    p_replay.add_argument("--limit", type=int, default=None)
    p_replay.add_argument("--routing-key", type=str, default=None, help="Filter by routing key (e.g. eval.gpu)")

    p_purge = sub.add_parser("purge", help="Permanently delete all messages in q.dlq")
    p_purge.add_argument("--yes", action="store_true", help="Confirm permanent purge")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    broker = RabbitMQBroker(args.rabbitmq_url)
    try:
        return run_dlq_command(broker, args)
    finally:
        broker.close()


if __name__ == "__main__":
    raise SystemExit(main())
