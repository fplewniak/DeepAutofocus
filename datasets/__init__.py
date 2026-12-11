import random

import numpy as np
from tifffile import tifffile
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import transforms, v2
import polars as pl


def create_datasets_from_file(filename: str, proportions: tuple[float, float] = (0.6, 0.2,),
                              transform: nn.Module | transforms.Compose | None = None, target_transform: nn.Module | None = None,
                              n_images: int = 1, seed: int = 42, mode: str = 'training'):
    all_df = pl.read_csv(filename)

    try:
        _ = all_df.get_column("deltaz_norm")
    except:
        # all_df = all_df.with_columns((pl.col("deltaz")/ pl.col("deltaz").abs().max()).alias("deltaz_norm"))
        all_df = all_df.with_columns((pl.col("deltaz")/ 10.0).alias("deltaz_norm"))

    # try:
    #     _ = all_df.get_column("fov")
    #     unique_groups = all_df['fov'].unique().to_numpy()
    # except:
    #     group_indices = np.arange(len(all_df)) // 61
    #     unique_groups = np.unique(group_indices)

    unique_groups = all_df['fov'].unique().to_numpy()
    random.seed(seed)
    np.random.seed(seed)
    np.random.shuffle(unique_groups)
    n_groups = len(unique_groups)
    n1 = int(n_groups * proportions[0])
    n2 = int(n_groups * proportions[1])
    train_grp = unique_groups[:n1]
    val_grp = unique_groups[n1:n1 + n2]
    test_grp = unique_groups[n1 + n2:]

    train_df = all_df.filter(pl.col('fov').is_in(train_grp))
    val_df = all_df.filter(pl.col('fov').is_in(val_grp))
    test_df = all_df.filter(pl.col('fov').is_in(test_grp))

    if mode == 'training':
        train_df.write_csv('train_training.csv', separator=',', include_header=True)
        val_df.write_csv('val_training.csv', separator=',', include_header=True)
        test_df.write_csv('test_training.csv', separator=',', include_header=True)
    elif mode == 'all':
        train_df.write_csv('train_testing.csv', separator=',', include_header=True)
        val_df.write_csv('val_testing.csv', separator=',', include_header=True)
        test_df.write_csv('test_testing.csv', separator=',', include_header=True)

    train_dataset, val_dataset, test_dataset = None, None, None

    if mode == 'training' or mode == 'all':
        if n_images == 1:
            train_dataset = FocusImageDataset(train_df, transform, None)
            val_dataset = FocusImageDataset(val_df, transform, None)
        else:
            train_dataset, val_dataset = None, None
    if mode == 'all':
        if n_images == 1:
            test_dataset = FocusImageDataset(test_df, transform, None)
        else:
            test_dataset = None
    if mode == 'validation':
        if n_images == 1:
            test_dataset = FocusImageDataset(all_df, transform, None)
        else:
            test_dataset = None

    if mode == 'all':
        return train_dataset, val_dataset, test_dataset
    if mode == 'training':
        return train_dataset, val_dataset
    if mode == 'validation':
        return test_dataset


class FocusImageDataset(Dataset):
    def __init__(self, data_df: pl.DataFrame | list, transform: nn.Module | transforms.Compose | None = None,
                 target_transform: nn.Module | transforms.Compose | None = None):
        if isinstance(data_df, list):
            self.img_labels = data_df
        else:
            self.img_labels = list(zip(data_df['filename'], data_df['deltaz']))
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        filename, label = self.img_labels[idx]
        label = np.float32(label)
        image = tifffile.imread(filename)

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label, filename
