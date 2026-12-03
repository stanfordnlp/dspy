"""`wait_for_server` has to give up when the server never answers, and not busy-spin when it answers with an error."""

import threading

import pytest
import requests

from dspy.clients.lm_local import wait_for_server


def test_timeout_applies_while_requests_fail() -> None:
    """An unreachable server used to retry forever and ignore `timeout`."""
    outcome: dict[str, object] = {}

    def run() -> None:
        try:
            wait_for_server("http://127.0.0.1:1", timeout=1)
            outcome["returned"] = True
        except TimeoutError:
            outcome["timed_out"] = True
        except BaseException as error:
            outcome["error"] = error

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(10)

    assert outcome.get("timed_out") is True, f"expected a TimeoutError, got {outcome}"


def test_an_error_response_is_polled_once_per_second(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-200 answer used to loop without sleeping and hammer the endpoint."""
    calls: list[str] = []

    def answer_with_an_error(url: str, **kwargs: object) -> requests.Response:
        calls.append(url)
        response = requests.Response()
        response.status_code = 503
        response.url = url
        return response

    monkeypatch.setattr(requests, "get", answer_with_an_error)

    with pytest.raises(TimeoutError):
        wait_for_server("http://127.0.0.1:1", timeout=1)

    assert len(calls) <= 5, f"polled {len(calls)} times within one second of timeout"
