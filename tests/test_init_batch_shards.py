import unittest

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler

from dexonomy.data.obj_loader import ShardedBatchSampler


class _Items(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {"index": index, "path": f"scene/{index}.npy"}


def _collate(items):
    return [item["path"] for item in items]


class ShardedBatchSamplerTest(unittest.TestCase):
    def test_shards_partition_the_unsharded_batches(self):
        for n_items, batch_size in ((0, 10), (1, 10), (95, 10), (100, 10), (34182, 10)):
            reference = list(BatchSampler(SequentialSampler(range(n_items)), batch_size, False))
            for count in (1, 2, 3, 8):
                shards = [
                    ShardedBatchSampler(n_items, batch_size, index, count)
                    for index in range(count)
                ]
                for index, sampler in enumerate(shards):
                    # Interleaved assignment keeps every batch intact.
                    self.assertEqual(list(sampler), reference[index::count])
                    self.assertEqual(len(sampler), len(reference[index::count]))
                merged = sorted(batch for sampler in shards for batch in sampler)
                self.assertEqual(merged, sorted(reference))

    def test_dataloader_batches_equal_the_unsharded_loader(self):
        dataset = _Items(57)
        reference = list(DataLoader(dataset, batch_size=10, shuffle=False, collate_fn=_collate))
        for count in (2, 4):
            for index in range(count):
                sharded = list(
                    DataLoader(
                        dataset,
                        batch_sampler=ShardedBatchSampler(len(dataset), 10, index, count),
                        collate_fn=_collate,
                        generator=torch.Generator().manual_seed(7),
                    )
                )
                self.assertEqual(sharded, reference[index::count])

    def test_rejects_invalid_shards(self):
        for index, count in ((0, 0), (-1, 2), (2, 2)):
            with self.assertRaises(ValueError):
                ShardedBatchSampler(10, 10, index, count)
        with self.assertRaises(ValueError):
            ShardedBatchSampler(10, 0, 0, 1)


if __name__ == "__main__":
    unittest.main()
