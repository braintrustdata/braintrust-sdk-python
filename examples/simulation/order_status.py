"""Run one order-status conversation with a saved simulated user and LiveKit connection."""

import argparse
import asyncio
import re

from braintrust import EvalAsync, get_simulated_user, simulate_conversation, simulation_connection_info


def shopper_mentioned_order(input, output, expected=None, **kwargs):
    """Score the caller's order ID mention. Missing caller evidence is a scorer error."""
    turns = output.get("transcript")
    if (
        not isinstance(turns, list)
        or not turns
        or any(
            not isinstance(turn, dict)
            or turn.get("speaker") != "caller"
            or not isinstance(turn.get("text"), str)
            or not turn["text"].strip()
            for turn in turns
        )
    ):
        raise ValueError("Scoring requires a nonempty caller-attributed transcript")
    pattern = rf"(?<!\w){re.escape(input['order_id'])}(?!\w)"
    return int(any(re.search(pattern, turn["text"]) for turn in turns))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Existing Braintrust project name")
    parser.add_argument(
        "--simulated-user",
        "--shopper",
        metavar="UUID",
        required=True,
        help="Saved simulated user UUID in that project",
    )
    route = parser.add_mutually_exclusive_group(required=True)
    route.add_argument("--connection", help="Saved connection function slug")
    route.add_argument("--connection-id", help="Saved connection function UUID")
    parser.add_argument("--order", required=True, help="Order ID known to the running agent")
    parser.add_argument("--dry-run", action="store_true", help="Validate local descriptors and exit")
    args = parser.parse_args()

    facts = {"order_id": args.order}
    user = get_simulated_user(
        args.simulated_user,
        facts,
        overrides={"instructions": "Ask when order {{order_id}} will arrive. End the call after the answer."},
    )
    connection = simulation_connection_info(slug=args.connection, id=args.connection_id)
    if args.dry_run:
        print("Prepared local simulated user and connection descriptors.")
        return

    async def task(input, hooks):
        return await simulate_conversation(
            user=user,
            agent="Order support",
            connection=connection,
            hooks=hooks,
            pacing="realtime",
        )

    result = await EvalAsync(
        args.project, data=[{"input": facts}], task=task, scores=[shopper_mentioned_order], enable_cache=False
    )
    print(result.summary.experiment_url)
    name = shopper_mentioned_order.__name__
    for row in result.results:
        errors = row.metadata.get("scorer_errors", {}) if isinstance(row.metadata, dict) else {}
        if row.error is not None or name in errors or row.scores.get(name) is None:
            raise SystemExit("The task or caller score was unavailable. Inspect the experiment row.")


if __name__ == "__main__":
    asyncio.run(main())
