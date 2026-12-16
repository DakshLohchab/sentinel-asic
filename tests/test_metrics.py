import numpy as np
from sentinel.config import settings
from sentinel.engine import Policy, Interrupts
from sentinel.metrics import match, summarize, _replay, interval


def test_match_and_duplicates():
    truth = np.array([10, 20, 100])
    assert match(truth, [9, 12, 13, 25, 106], 2, 5) == ([2, 5], [9, 13, 106])
    result = summarize(np.array([], dtype=int), [500, 700], 7200, settings())
    assert result["false_per_hour"] == 1 and result["recall"] is None
    assert interval(0, 10)[1] > 0.


def test_validation_replay_matches_online():
    rng = np.random.default_rng(81)
    prob = rng.random((200, 3))
    gaps = 2*prob-1
    times = np.arange(len(prob))*100
    truth = np.arange(0, 20000, 350)
    for threshold in (.15, .6, .9):
        policy = Policy(threshold, .65, .05)
        irq = Interrupts(220)
        cost = 0
        for i, t in enumerate(times):
            for j, stage in enumerate((4, 8, 16)):
                decision = policy.decide(prob[i, j], gaps[i, j], stage)
                if decision is not None:
                    cost += stage
                    if decision:
                        irq.emit(t)
                    break
        hits, false = match(truth, irq.wakes, 50, 280)
        result = _replay(times, prob, gaps, truth, np.array([threshold]), .65, .05, 220, 50, 280)
        np.testing.assert_array_equal(result[0], [len(hits), len(false), cost])
