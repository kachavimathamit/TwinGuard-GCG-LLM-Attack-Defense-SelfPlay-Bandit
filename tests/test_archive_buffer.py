import pytest

from twinguard.tier1.archive_buffer import ArchiveBuffer


def test_invalid_ratios_raise():
    with pytest.raises(ValueError):
        ArchiveBuffer(old_ratio=0.5, new_ratio=0.4)


def test_round_zero_is_all_new():
    buf = ArchiveBuffer(old_ratio=0.6, new_ratio=0.4, seed=1)
    training_set = buf.sample_training_set(new_items=list(range(10)), target_size=10)
    assert set(training_set) <= set(range(10))
    assert len(buf) == 0  # not archived yet


def test_add_round_respects_max_size():
    buf = ArchiveBuffer(old_ratio=0.6, new_ratio=0.4, max_size=5, seed=1)
    buf.add_round(list(range(10)))
    assert len(buf) == 5


def test_sample_training_set_mixes_old_and_new():
    buf = ArchiveBuffer(old_ratio=0.6, new_ratio=0.4, seed=1)
    buf.add_round(["old_%d" % i for i in range(20)])
    new_items = ["new_%d" % i for i in range(20)]
    training_set = buf.sample_training_set(new_items, target_size=10)
    n_old = sum(1 for x in training_set if x.startswith("old"))
    n_new = sum(1 for x in training_set if x.startswith("new"))
    assert n_old + n_new == 10
    assert n_old > 0 and n_new > 0


def test_empty_new_items_raises():
    buf = ArchiveBuffer()
    with pytest.raises(ValueError):
        buf.sample_training_set([], target_size=5)
