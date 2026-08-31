from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from data_provider.dataset_ecgduo import RawECGDataset, ecgduo_collate
from utils.seed import make_torch_generator, seed_worker
from utils.table import center_table


def _print_fold_data(fold: int, train_n: int, val_n: int, test_n: int) -> None:
    table = center_table(
        ["fold", "train_windows", "val_windows", "test_windows"],
        [[fold, train_n, val_n, test_n]],
    )
    print("", flush=True)
    print(f"==> fold {fold} data", flush=True)
    print(table, flush=True)


def build_raw_loaders(args):
    def make(split: str, shuffle: bool):
        ds = RawECGDataset(args.data_root, split, args.split_dir)
        return DataLoader(
            ds,
            batch_size=int(args.batch_size),
            shuffle=shuffle,
            drop_last=False,
            num_workers=int(args.num_workers),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=make_torch_generator(args.seed),
            collate_fn=ecgduo_collate,
        )

    train_loader = make("train", True)
    val_loader = make("val", False)
    test_loader = make("test", False)
    if getattr(args, "print_dataset", True):
        _print_fold_data(
            int(getattr(args, "fold", -1)),
            len(train_loader.dataset),
            len(val_loader.dataset),
            len(test_loader.dataset),
        )
    return train_loader, val_loader, test_loader
