import argparse
import multiprocessing
import random
import re
import sys

import numpy as np
import pandas as pd
import polars
import torch
from torch import nn, optim
from torchmetrics import MetricCollection, ConcordanceCorrCoef, MeanAbsoluteError, NormalizedRootMeanSquaredError, \
    R2Score
from torchvision import models
from torchvision.transforms import transforms, v2
from torch.utils.data import DataLoader

from datasets import FocusImageDataset, create_datasets_from_file
from matplotlib import pyplot as plt

from loss_functions import WeightedMSELoss


def get_params(argv):
    parser = argparse.ArgumentParser(description='Test model.')

    parser.add_argument('--model', metavar='STR', help='model file name', type=str, required=True)
    parser.add_argument('--filelist', metavar='STR', help='CSV file containing the list of image files and'
                                                          ' the corresponding ground-truth delta Z value separated with a comma',
                        type=str, nargs=3, default=['train_training.csv', 'val_training.csv', 'test_training.csv'])
    parser.add_argument('--batch_size', metavar='INT', help='size of batch', type=int, default=16)
    parser.add_argument('--crop', help='toggle crop at the centre instead of resizing', action='store_true')
    parser.add_argument('--image_size', metavar='INT', help='size of image (cropped at the centre)', type=int, default=512)
    parser.add_argument('--title', metavar='STR', help='Plot title', type=str, default='')
    parser.add_argument('--weighted_loss', metavar='STR', help='weighting loss', choices=['gauss', 'lorentz', 'plain'],
                        default=None)
    parser.add_argument('--rgb', help='toggle repeat stacks as RGB channels', action='store_true')
    parser.add_argument('--n_images', metavar='INT', help='number of input image', type=int, default=1)
    parser.add_argument('--f', help='proportion of input data for training', type=float, default=1.0)

    argscope = parser.parse_args()

    return (argscope.model, argscope.batch_size, argscope.crop, argscope.image_size, argscope.title, argscope.filelist,
            argscope.weighted_loss, argscope.rgb, argscope.n_images, argscope.f)

def test_loop(test_loader, model, loss_fn, device, name):
    model.eval()
    test_loss = 0.0
    comparison = []
    metrics = MetricCollection({'Concordance': ConcordanceCorrCoef(),
                                'MeanAbsoluteError': MeanAbsoluteError(),
                                'NormRootMeanSquare': NormalizedRootMeanSquaredError(normalization='std'),
                                'R_squared': R2Score(),
                                }).to(device)
    with torch.no_grad():
        for data in train_loader:
            if len(data) == 3:
                images, labels, filenames = data[0].to(device), data[1].to(device), data[2]
                outputs = torch.squeeze(model(images))
            if len(data) == 5:
                img_ref, img_aux, dist, labels, filenames = data[0].to(device), data[1].to(device), data[2].to(device), data[3].to(device), data[4]
                outputs = torch.squeeze(model(img_ref, img_aux, dist))
        # for images, labels, filenames in test_loader:
        #     images, labels = images.to(device), labels.to(device)
        #     outputs = (torch.squeeze(model(images)))
        #     comparison += list(zip(outputs, labels, filenames))
            comparison += list(zip(outputs, labels, filenames))
            metrics.update(outputs, labels)
            loss = loss_fn(outputs, labels)
            test_loss += loss.item()

    avg_test_loss = test_loss / len(test_loader)
    print('####################')
    print(f'{name}')
    print('####################')
    stats = {'Average loss': avg_test_loss}
    for (k, v) in metrics.compute().items():
        stats[k] = v
    # print(f'Average loss:\t{avg_test_loss}')
    # for (k, v) in metrics.compute().items():
    #     print(f'{k}:\t{v.item()}')
    # print('====================')
    table = polars.DataFrame(stats)
    print(table)

    return comparison

if __name__ == '__main__':
    model_name, batch_size, crop, image_size, title, filelist, weighted_loss, rgb, n_images, f = get_params(sys.argv[1:])

    multiprocessing.set_start_method('fork')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # torch.set_default_device(device)
    # torch.multiprocessing.set_start_method('spawn')
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    image_sizing = transforms.CenterCrop((image_size, image_size)) if crop else v2.Resize([image_size, image_size])

    if rgb:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             v2.ToDtype(torch.float, scale=True),
             v2.functional.autocontrast,
             transforms.Normalize((0.0,), (1.0,)),
             transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
             image_sizing
             ])
    else:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             v2.ToDtype(torch.float, scale=True),
             v2.functional.autocontrast,
             transforms.Normalize((0.0,), (1.0,)),
             image_sizing
             ])

    train_dataset = create_datasets_from_file(filelist[0], transform=transform, n_images=n_images, mode='validation', f=f)
    val_dataset = create_datasets_from_file(filelist[1], transform=transform, n_images=n_images, mode='validation', f=f)
    test_dataset = create_datasets_from_file(filelist[2], transform=transform, n_images=n_images, mode='validation', f=f)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    print(f'Training dataset: {len(train_loader)}')
    print(f'Validation dataset: {len(val_loader)}')
    print(f'Test dataset: {len(test_loader)}')

    # model = torch.jit.load(model_name)
    # model = torch.export.load(model_name).module()
    model = torch.load(model_name, weights_only=False).to(device)
    # model = torch.jit.load('Resnet18Florian_10epochs_batch8.pt')

    #### Testing the model ##################"
    if weighted_loss is not None:
        criterion = WeightedMSELoss(method=weighted_loss)
    else:
        criterion = nn.MSELoss()

    positions = {}
    comparison = test_loop(train_loader, model, criterion, device, 'Training')
    gt_vs_pred_train = pd.DataFrame([[p.item(), gt.item(), f] for p, gt, f in comparison], columns=['pred', 'gt', 'filename'])
    gt_vs_pred_train.replace(to_replace=r'.*(Pos\d+).*', value=r'\1', regex=True)
    # print(gt_vs_pred_train)

    comparison = test_loop(val_loader, model, criterion, device, 'Validation')
    gt_vs_pred_val = pd.DataFrame([[p.item(), gt.item(), f] for p, gt, f in comparison], columns=['pred', 'gt', 'filename'])
    # print(gt_vs_pred_val)

    comparison = test_loop(test_loader, model, criterion, device, 'Test')
    gt_vs_pred_test = pd.DataFrame([[p.item(), gt.item(), f] for p, gt, f in comparison], columns=['pred', 'gt', 'filename'])
    # print(gt_vs_pred_test)

    fig, axes = plt.subplots(nrows=1, ncols=3)
    if title is None:
        title = f'{model}'
    fig.suptitle(title)
    axes[0].set_title('Training')
    axes[0].set(xlim=(-8, 8), ylim=(-8, 8))
    axes[0].axline((0, 0), slope=1, linestyle='--', color='k')
    axes[1].set_title('Validation')
    axes[1].set(xlim=(-8, 8), ylim=(-8, 8))
    axes[1].axline((0, 0), slope=1, linestyle='--', color='k')
    axes[2].set_title('Test')
    axes[2].set(xlim=(-8, 8), ylim=(-8, 8))
    axes[2].axline((0, 0), slope=1, linestyle='--', color='k')
    gt_vs_pred_train.plot.scatter('gt', 'pred', ax=axes[0], grid=True)
    gt_vs_pred_val.plot.scatter('gt', 'pred', ax=axes[1], grid=True)
    gt_vs_pred_test.plot.scatter('gt', 'pred', ax=axes[2], grid=True)
    # axs.axline((0, 0), slope=1, linestyle='--', color='k')
    plt.show()
    print("Done.")
