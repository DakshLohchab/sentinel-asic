import pytest


def test_first_equality_repeats_sleep_timeout_and_cooldown():
    from sentinel.p17.decode import Decoder

    d = Decoder(1)
    for i, v in [
        (0, 1),
        (1, None),
        (2, 1),
        (3, 0.99),
        (4, 1),
        (5, 0),
        (6, 1),
        (7, 2),
        (8, None),
        (25, 1),
        (26, 1),
    ]:
        d.observe(i, v)
    assert d.wakes == [0, 4, 6, 26]
    with pytest.raises(ValueError):
        d.observe(26, 0)
    with pytest.raises(ValueError):
        d.observe(27, float("nan"))


def test_matching_delayed_duplicates_premature_and_ties():
    from sentinel.p17.decode import matches

    m = matches([20000, 20000, 45000], [16000, 17952, 20000, 20500, 53192, 60000])
    assert m["hits"] == 3 and m["ids"] == {0: 1, 1: 2, 2: 4}
    assert m["extras"] == [16000, 20500, 60000]
    assert m["duplicates"] == [20500] and m["premature"] == [16000]
    assert matches([20000], [17952])["strict_hits"] == 0
    assert matches([20000], [28193])["hits"] == 0
