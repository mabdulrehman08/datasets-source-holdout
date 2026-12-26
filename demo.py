"""Compare row-wise and source-wise evaluation splits on synthetic QA data."""
import random
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk


def split_by_source(dataset, test_groups, seed):
    sources = sorted(set(dataset["source"]))
    if not 0 < test_groups < len(sources):
        raise ValueError("Hold out at least one source and leave one for training")
    held_out = set(random.Random(seed).sample(sources, test_groups))
    train, test = [], []
    for index, source in enumerate(dataset["source"]):
        (test if source in held_out else train).append(index)
    return DatasetDict(train=dataset.select(train), test=dataset.select(test))


def overlapping_sources(splits):
    return set(splits["train"]["source"]) & set(splits["test"]["source"])


def fixture():
    return Dataset.from_list([
        {"id": f"{source}-{variant}", "source": f"policy-{source}",
         "question": f"Does synthetic policy {source} cover scenario {variant}?"}
        for source in range(12)
        for variant in range(4)
    ])


class SplitTest(unittest.TestCase):
    def test_group_holdout_survives_export(self):
        rows = fixture()
        baseline = rows.train_test_split(test_size=0.25, seed=42)
        grouped = split_by_source(rows, test_groups=3, seed=42)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "splits")
            grouped.save_to_disk(path)
            restored = load_from_disk(path, keep_in_memory=True)
        print(f"Source overlap: row split={len(overlapping_sources(baseline))}, "
              f"group split={len(overlapping_sources(restored))}")
        self.assertTrue(overlapping_sources(baseline))
        self.assertFalse(overlapping_sources(restored))
        self.assertEqual(len(restored["test"]), 12)
        self.assertCountEqual(list(restored["train"]["id"]) + list(restored["test"]["id"]), rows["id"])
        repeat = split_by_source(rows, test_groups=3, seed=42)
        self.assertEqual(list(restored["test"]["id"]), list(repeat["test"]["id"]))

    def test_rejects_empty_side(self):
        for count in (0, 12):
            with self.subTest(count=count), self.assertRaises(ValueError):
                split_by_source(fixture(), test_groups=count, seed=42)


if __name__ == "__main__":
    unittest.main()
