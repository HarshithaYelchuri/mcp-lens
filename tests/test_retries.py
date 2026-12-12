from mcp_lens.retries import RetryWatch


def call(outcome="error", arguments=None, agent="a", tool="notes__read_note"):
    return {"agent": agent, "tool": tool, "arguments": arguments, "outcome": outcome}


def feed(watch, *steps):
    """Observe (event, now) pairs and return every alert raised."""
    return [alert for event, now in steps for alert in watch.observe(event, now)]


def kinds(alerts):
    return [alert["alert"] for alert in alerts]


def test_three_identical_failures_raise_a_retry_storm():
    alerts = feed(RetryWatch(), *[(call(arguments={"t": 1}), n) for n in (0, 1, 2)])

    (alert,) = alerts
    assert alert == {
        "alert": "retry_storm",
        "agent": "a",
        "tool": "notes__read_note",
        "calls": 3,
        "window_s": 30.0,
    }


def test_two_identical_failures_do_not():
    assert feed(RetryWatch(), (call(), 0), (call(), 1)) == []


def test_failures_spread_beyond_the_window_do_not_alert():
    assert feed(RetryWatch(), (call(), 0), (call(), 20), (call(), 40)) == []


def test_repeated_successful_calls_never_alert():
    assert feed(RetryWatch(), *[(call("ok"), n) for n in range(10)]) == []


def test_five_failures_with_different_arguments_raise_repeated_failure_but_not_a_storm():
    alerts = feed(RetryWatch(), *[(call(arguments={"n": n}), n) for n in range(5)])

    assert kinds(alerts) == ["repeated_failure"]
    assert alerts[0]["calls"] == 5


def test_argument_key_order_does_not_matter():
    steps = [
        (call(arguments={"a": 1, "b": 2}), 0),
        (call(arguments={"b": 2, "a": 1}), 1),
        (call(arguments={"a": 1, "b": 2}), 2),
    ]
    assert kinds(feed(RetryWatch(), *steps)) == ["retry_storm"]


def test_missing_and_empty_arguments_are_the_same_retry():
    steps = [(call(arguments=None), 0), (call(arguments={}), 1), (call(arguments={}), 2)]
    assert kinds(feed(RetryWatch(), *steps)) == ["retry_storm"]


def test_a_success_between_failures_does_not_clear_the_window():
    steps = [(call(), 0), (call("ok"), 1), (call(), 2), (call(), 3)]
    assert kinds(feed(RetryWatch(), *steps)) == ["retry_storm"]


def test_storm_alerts_once_until_the_window_clears():
    watch = RetryWatch()
    first = feed(watch, *[(call(), n) for n in range(6)])
    # The last failure was at 5, so it still holds the window open at 34.
    still_armed = feed(watch, (call(), 34), (call(), 35), (call(), 36))
    rearmed = feed(watch, (call(), 100), (call(), 101), (call(), 102))

    assert kinds(first) == ["retry_storm", "repeated_failure"]
    assert still_armed == []
    assert kinds(rearmed) == ["retry_storm"]


def test_denied_calls_are_not_counted():
    steps = [(call("denied"), n) for n in range(5)] + [(call("blocked"), 6)] * 3
    assert feed(RetryWatch(), *steps) == []


def test_different_agents_are_tracked_separately():
    steps = [(call(agent=agent), n) for n, agent in enumerate("abab")]
    assert feed(RetryWatch(), *steps) == []


def test_events_that_are_not_calls_are_ignored():
    state = {"upstream": "x", "state": "down", "reason": "r"}
    assert feed(RetryWatch(), *[(state, n) for n in range(10)]) == []


def test_keys_are_forgotten_once_their_window_is_empty():
    watch = RetryWatch()
    feed(watch, *[(call(arguments={"n": n}), n * 0.01) for n in range(100)])
    assert len(watch._failures) > 100

    # One late failure sweeps the stale keys; only its own two keys remain.
    watch.observe(call(arguments={"n": "late"}), 1000)
    assert len(watch._failures) == 2
    assert watch._alerted == set()

    late = call(arguments={"n": "late"})
    later = feed(watch, (late, 1001), (late, 1002))
    assert kinds(later) == ["retry_storm"]
