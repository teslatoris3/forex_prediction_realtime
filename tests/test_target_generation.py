import numpy as np
from target_generation import calculate_classification_target_numpy_ver


def test_long_mode_returns_all_none_due_to_upstream_continue_bug():
    """
    calculate_classification_target_numpy_ver's "long" branch has a stray
    `continue` inside its per-row loop, so `target_list.append(target)` sits
    outside that loop (indented one level too far out) and only ever runs
    once, after the loop has already finished - appending a single leftover
    `target = 0` - followed by `window_size` `None` placeholders. In
    practice this means the "long" mode never produces a real per-row 0/1
    target signal - it just returns one stray 0 plus a run of Nones.

    This is inherited, not-fixed behavior from the original research code
    (the same spirit as the other repos in this series where a known-broken
    path is pinned instead of silently patched). This test documents that
    behavior so a future refactor doesn't accidentally silently start
    producing real predictions from a path nobody validated.
    """
    array = np.zeros((20, 11))
    result = calculate_classification_target_numpy_ver(
        array, window_size=8, take_profit=40, stop_loss=15, mode="long"
    )
    assert result == [0] + [None] * 8


def test_short_mode_returns_all_none():
    array = np.zeros((10, 11))
    result = calculate_classification_target_numpy_ver(
        array, window_size=3, mode="short"
    )
    assert result == [None, None, None]
