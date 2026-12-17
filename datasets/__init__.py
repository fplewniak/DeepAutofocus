import random
from itertools import permutations

import numpy as np
import torch
from tifffile import tifffile
from torch import nn
from torch.utils.data import Dataset
from torchvision.transforms import transforms, v2
import polars as pl


def create_datasets_from_file(filename: str, proportions: tuple[float, float] = (0.6, 0.2,),
                              transform: nn.Module | transforms.Compose | None = None, target_transform: nn.Module | None = None,
                              n_images: int = 1, seed: int = 42, mode: str = 'training', f: float=1.0):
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


    train_dataset, val_dataset, test_dataset = None, None, None

    if mode == 'training' or mode == 'all':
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
        if n_images == 1:
            train_dataset = FocusImageDataset(train_df, transform, target_transform)
            val_dataset = FocusImageDataset(val_df, transform, target_transform)
        else:
            train_dataset = FocusImagePairDataset(train_df, train_grp, transform, target_transform, f=f)
            val_dataset = FocusImagePairDataset(val_df, val_grp, transform, target_transform, f=f)
        if mode == 'all':
            train_df.write_csv('train_testing.csv', separator=',', include_header=True)
            val_df.write_csv('val_testing.csv', separator=',', include_header=True)
            test_df.write_csv('test_testing.csv', separator=',', include_header=True)
            if n_images == 1:
                test_dataset = FocusImageDataset(test_df, transform, target_transform)
            else:
                test_dataset = FocusImagePairDataset(test_df, test_grp, transform, target_transform, f=f)
        else:
            train_df.write_csv('train_training.csv', separator=',', include_header=True)
            val_df.write_csv('val_training.csv', separator=',', include_header=True)
            test_df.write_csv('test_training.csv', separator=',', include_header=True)
    if mode == 'validation':

        if n_images == 1:
            test_dataset = FocusImageDataset(all_df, transform, target_transform)
        else:
            test_dataset = FocusImagePairDataset(all_df, unique_groups, transform, target_transform, f=f)

    if mode == 'all':
        return train_dataset, val_dataset, test_dataset
    if mode == 'training':
        return train_dataset, val_dataset
    if mode == 'validation':
        return test_dataset


class FocusImagePairDataset(Dataset):
    def __init__(self, data_df: pl.DataFrame, fov_list: list, transform: nn.Module | transforms.Compose | None = None,
                 target_transform: nn.Module | transforms.Compose | None = None, f: float= 1.0):
        self.img_df = data_df['filename', 'deltaz', 'fov']
        self.rows = self.img_df.group_by(by='fov').agg(pl.col('filename'), pl.col('deltaz'))
        # self.fovs = [fov[0] for fov in self.rows.select(pl.col('by').sort()).iter_rows()]
        self.fovs = fov_list
        self.deltaz_list = []
        self.filenames = []
        for fov, fov_id in enumerate(self.fovs):
            self.deltaz_list.append(self._get_deltaz_list(fov_id))
            self.filenames.append(self._get_filenames(fov_id))
        self.pairs = self._get_all_pairs()
        self.f = f
        self.sample_pairs = self._get_pairs()
        self.transform = transform
        self.target_transform = target_transform
        print(f'{len(self.pairs)=}')
        print(f'{self.f=}')
        print(f'{len(self.fovs)=}')

    def _get_filename(self, fov: int, i: int):
        return self.filenames[fov][i]

    def _get_deltaz(self, fov: int, i: int):
        return self.deltaz_list[fov][i]

    def _get_filenames(self, fov_id: int):
        return self.rows.filter(pl.col('by')==fov_id)['filename'][0].to_list()

    def _get_deltaz_list(self, fov_id: int):
        return self.rows.filter(pl.col('by')==fov_id)['deltaz'][0].to_list()

    def _get_all_pairs(self):
        pairs = []
        for fov, fov_id in enumerate(self.fovs):
            pairs.extend([(fov, p[0], p[1], 0.1*round(self._get_deltaz(fov, p[1]) - self._get_deltaz(fov, p[0]), 1),
                           self._get_deltaz(fov, p[0]))
                          for p in permutations(range(len(self._get_filenames(fov_id))), 2)])
        return pairs

    def resample_pairs(self):
        self.sample_pairs = self._get_pairs()

    def _get_pairs(self):
        # pairs = []
        # for fov, fov_id in enumerate(self.fovs):
        #     pairs.extend([(fov, p[0], p[1], 0.1*round(self._get_deltaz(fov, p[1]) - self._get_deltaz(fov, p[0]), 1),
        #                    self._get_deltaz(fov, p[0]))
        #                   for p in permutations(range(len(self._get_filenames(fov_id))), 2)])
        if self.f < 1.0:
            return random.sample(self.pairs, int(self.f * len(self.pairs)))
        return self.pairs

    def __len__(self):
        # return int(self.f * len(self.pairs))
        return len(self.sample_pairs)

    def __getitem__(self, idx):
        # sample = self._get_pairs()
        fov, ref, aux, dist, dz = self.sample_pairs[idx]
        ref_file = self._get_filename(fov, ref)
        img_ref = tifffile.imread(self._get_filename(fov, ref))
        img_aux = tifffile.imread(self._get_filename(fov, aux))

        dist = torch.tensor(np.float32(dist)).unsqueeze(-1)
        dz = np.float32(dz)

        if self.transform:
            img_ref = self.transform(img_ref)
            img_aux = self.transform(img_aux)
        if self.target_transform:
            dz = self.target_transform(dz)
            dist = self.target_transform(dist)
        return img_ref, img_aux, dist, dz, ref_file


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
