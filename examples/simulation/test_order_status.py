"""Run the customer launcher and its actual EvalAsync scoring path offline."""

import asyncio
import socket
import sys

import order_status
import pytest


@pytest.mark.parametrize(
    ("turns", "mode", "expected"),
    [
        ([{"speaker": "caller", "text": "Where is order 5182?"}], "score", 1),
        ([{"speaker": "caller", "text": "Where is order 51821?"}], "score", 0),
        ([], "score", None),
        ([{"speaker": "agent", "text": "5182"}], "score", None),
        ([], "error_score", None),
        ([], "omit", None),
    ],
)
@pytest.mark.parametrize("user_flag", ["--simulated-user", "--shopper"])
def test_order_status_eval(monkeypatch, turns, mode, expected, user_flag):
    async_eval = order_status.EvalAsync
    name = order_status.shopper_mentioned_order.__name__

    async def offline_eval(*args, **kwargs):
        if mode == "omit":
            kwargs["scores"] = []
        elif mode == "error_score":
            kwargs["error_score_handler"] = lambda *_: {name: 0}
        result = await async_eval(*args, **kwargs, no_send_logs=True)
        (row,) = result.results
        assert row.error is None
        if mode == "omit":
            assert name not in row.scores
        elif expected is None:
            assert isinstance(row.metadata, dict) and name in row.metadata["scorer_errors"]
            assert row.scores.get(name) == (0 if mode == "error_score" else None)
        else:
            assert row.scores[name] == expected
        return result

    async def simulated_output(**kwargs):
        assert kwargs["user"].id == "00000000-0000-4000-8000-000000000002"
        assert kwargs["user"].facts == {"order_id": "5182"}
        return {"transcript": turns}

    def no_network(*args):
        pytest.fail("offline eval attempted network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(order_status, "simulate_conversation", simulated_output)
    monkeypatch.setattr(order_status, "EvalAsync", offline_eval)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "order_status.py",
            "--project",
            "test",
            user_flag,
            "00000000-0000-4000-8000-000000000002",
            "--connection",
            "saved",
            "--order",
            "5182",
        ],
    )
    if expected is None:
        with pytest.raises(SystemExit, match="caller score"):
            asyncio.run(order_status.main())
    else:
        asyncio.run(order_status.main())
