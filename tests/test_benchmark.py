from src.evaluation.benchmark import subset


def test_subset_spreads_over_the_whole_test_set():
    picks = subset(5794, 1000)
    assert len(picks) == 1000 and len(set(picks)) == 1000
    assert picks[0] == 0 and picks[-1] == 5793


def test_subset_never_asks_for_more_images_than_exist():
    assert subset(10, 1000) == list(range(10))
