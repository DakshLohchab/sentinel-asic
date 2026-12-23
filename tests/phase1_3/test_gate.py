import numpy as np
from sentinel.p13.gate import arm, features, fixed, ARMS
from sentinel.p12.stream import listen, Decoder


def test_shift():
    x = np.array([32767] * 800 + [-32768] * 800 + [0] * 2000, np.int16)
    ref = []
    prev = y = 0
    for v in x.tolist():
        y = (v - prev) * 64 + y - y // 64
        prev = v
        ref.append(y)
    z, p, q = fixed(x[:873])
    np.testing.assert_array_equal(np.r_[z, fixed(x[873:], p, q)[0]], ref)
    assert 0 <= ref[-1] <= 63 and max(map(abs, ref)) < 8388608
    f = features([x[:3328] / 32768])
    np.testing.assert_allclose(
        f[3], np.abs(np.array(ref[:3328]) / 2097152).reshape(-1, 256).mean(1)
    )


def test_gate_chunks_and_prefix():
    x = np.random.default_rng(2).normal(0, 0.01, 65536)
    a = features([x])
    b = features([x[:1], x[1:901], x[901:23423], x[23423:]])
    np.testing.assert_array_equal(a, b)
    for name in ARMS:
        assert not arm(features([x * 0]), name)[0].any()
        np.testing.assert_array_equal(arm(a, name)[0][:167], arm(a[:, :167], name)[0])


def test_dc():
    for v in (-100, 100):
        out, _, _ = fixed(np.full(5000, v, np.int16))
        assert 0 <= out[-1] <= 63
