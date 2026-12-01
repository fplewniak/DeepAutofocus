import multiprocessing
import random
import sys
import argparse

import re
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.optim.lr_scheduler import LinearLR, SequentialLR, CosineAnnealingLR, StepLR
from torchmetrics import ConcordanceCorrCoef
from torchvision.transforms import transforms, v2
from torch.utils.data import DataLoader

from layers import WRMF
from loss_functions import WeightedMSELoss

from datasets import FocusImageDataset
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter

from models import ResidualBlock
from models.LaplacianBlocks import LaplacianBlocks
from models.ResNet import ResNet, ResNetreg, FilterResNetreg, TinyWeenieRNreg
from models.ScharrNet import ScharrNet
from models.LaplacianNet import LaplacianNet
from models.SobelNet import SobelNet
from models.WRMF import WRMFnet
from layers import WRMF

def get_params(argv):
    parser = argparse.ArgumentParser(description='Train model.')

    parser.add_argument('--model', metavar='STR', help='Model',
                        choices=['ScharrNet', 'SobelNet', 'LaplacianNet', 'LaplacianBlocks', 'ResNet', 'ResNetreg',
                                 'FilterResNetreg', 'TinyWeenieRNreg', 'WRMF'], default='LaplacianNet'),
    parser.add_argument('--blocks', metavar='INT', help='number of blocks', type=int, default=3)
    parser.add_argument('--filelist', metavar='STR', help='CSV file containing the list of image files and'
                                                          ' the corresponding ground-truth delta Z value separated with a comma',
                        required=True, type=str)
    parser.add_argument('--freeze', help='Freeze pretrained weights and only train the regression head',
                        action='store_true')
    parser.add_argument('--optim', metavar='STR', help='optimizer', choices=['Adam', 'AdamW', 'SGD', 'RMSprop'],
                        default='AdamW')
    parser.add_argument('--epochs', metavar='INT', help='number of epochs', type=int, default=10)
    parser.add_argument('--batch_size', metavar='INT', help='size of batch', type=int, default=16)
    parser.add_argument('--lr', metavar='FLOAT', help='learning rate', type=float, default=1e-3)
    parser.add_argument('--start_factor', metavar='FLOAT', help='factor for lower bound of learning rate during warm-up', type=float, default=1e-2)
    parser.add_argument('--weight_decay', metavar='FLOAT', help='weight decay', type=float, default=0)
    parser.add_argument('--out', metavar='FILE', help='The output files prefix', default=None)
    parser.add_argument('--crop', help='toggle crop at the centre instead of resizing', action='store_true')
    parser.add_argument('--image_size', metavar='INT', help='size of image (cropped at the centre)', type=int, default=512)
    parser.add_argument('--lambda1', metavar='FLOAT', help='L1 lambda value', type=float, default=0.0)
    parser.add_argument('--lambda2', metavar='FLOAT', help='L2 lambda value', type=float, default=0.0)
    parser.add_argument('--savefig', metavar='FILE', help='Save plot to file', default=None)
    parser.add_argument('--title', metavar='STR', help='Plot title', type=str, default=None)
    parser.add_argument('--weighted_loss', metavar='STR', help='weighting loss', choices=['gauss', 'lorentz', 'plain'],
                        default=None)
    parser.add_argument('--init_weights', metavar='STR', help='weight initialization', choices=['kaiming', 'xavier'],
                        default=None)
    parser.add_argument('--nonlinear', metavar='STR', help='Regression nonlinear layer',
                        choices=['ReLU', 'LeakyReLU', 'PReLU', 'Identity'], default='ReLU')
    parser.add_argument('--nonlinearh', metavar='STR', help='Hidden nonlinear layer',
                        choices=['ReLU', 'LeakyReLU', 'ELU', 'GELU', 'PReLU'], default='ReLU')
    parser.add_argument('--channels', metavar='INT', help='Number of channels', default=3, type=int)
    parser.add_argument('--dropout', metavar='FLOAT', help='Dropout value', type=float, default=0.5)
    # parser.add_argument('--warmup', help='toggle warm-up scheduler', action='store_true')
    parser.add_argument('--warmup', help='Warm-up scheduler number of epochs', type=int, default=0)
    parser.add_argument('--period', metavar='INT', help='Cosine LR period', default=0, type=int)
    parser.add_argument('--logdir', metavar='DIR', help='Tensorboard log directory', default=None)
    parser.add_argument('--rgb', help='toggle repeat stacks as RGB channels', action='store_true')
    parser.add_argument('--layers', help='numbers of residual blocks per layer', type=int, nargs='*', default=[2, 2, 2, 2])
    parser.add_argument('--planes', help='numbers of planes in each resnet layer', type=int, nargs='*', default=[64, 128, 256, 512])

    a = parser.parse_args()

    return (a.model, a.epochs, a.batch_size, a.out, a.optim, a.lr, a.start_factor, a.weight_decay, a.crop, a.image_size, a.nonlinear,
            a.nonlinearh, a.lambda1, a.lambda2, a.savefig, a.title, a.weighted_loss, a.freeze, a.filelist,
            a.init_weights, a.blocks, a.channels, a.dropout, a.warmup, a.period, a.logdir, a.rgb, a.layers, a.planes)

def agc(params, clip_factor: float = 0.01, eps: float = 1e-3):
    for p in params:
        if p.grad is None:
            continue
        p_norm = p.norm().clamp(min=eps)
        g_norm = p.grad.norm()
        max_norm = clip_factor * p_norm
        if g_norm > max_norm:
            p.grad.mul_(max_norm / (g_norm + 1e-6))

def train_loop(training_loader, validation_loader, model, loss_fn,
               optimizer, device, lambda1, lambda2):
    model.train()
    running_loss = 0.0
    concordance = ConcordanceCorrCoef().to(device)
    for images, labels, filename in training_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = torch.squeeze(model(images))
        concordance.update(outputs, labels)
        loss = loss_fn(outputs, labels)
        # Apply L1 & L2 regularization
        if lambda1:
            loss += lambda1 * torch.abs(torch.cat([x.view(-1) for x in model.parameters()])).sum()
        elif lambda2:
            loss += lambda2 * torch.square(torch.cat([x.view(-1) for x in model.parameters()])).sum()
        optimizer.zero_grad()
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # agc(model.parameters(), clip_factor=0.05)
        optimizer.step()

        with torch.no_grad():
            running_loss += loss.item()


    # Validation phase
    model.eval()
    val_loss = 0.0
    val_concordance = ConcordanceCorrCoef().to(device)
    with torch.no_grad():
        for images, labels, filename in validation_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = torch.squeeze(model(images))
            val_concordance.update(outputs, labels)
            loss = loss_fn(outputs, labels)
            if lambda1:
                loss += lambda1 * torch.abs(torch.cat([x.view(-1) for x in model.parameters()])).sum()
            elif lambda2:
                loss += lambda2 * torch.square(torch.cat([x.view(-1) for x in model.parameters()])).sum()
            val_loss += loss.item()

        avg_train_loss = running_loss / len(training_loader)
        avg_val_loss = val_loss / len(validation_loader)

    return {'train loss': avg_train_loss, 'val loss': avg_val_loss,
            'concordance': concordance.compute(), 'val concordance': val_concordance.compute()
            }


def fix_filename(filename):
    # Regular expression to match /PosX/PosX/ where X is one or two digits
    pattern = r'(/Pos\d{1,2})\/\1/'
    return re.sub(pattern, r'\1/', filename)


if __name__ == '__main__':
    (model_name, n_epochs, batch_size, outprefix, optim_name, lr, start_factor, weight_decay, crop, image_size, nonlinear, nonlinearh,
     lambda1, lambda2, savefig, title, weighted_loss, freeze, filelist, init_weights, n_blocks, n_channels, dropout,
     warmup, period, logdir, rgb, layers, planes) = get_params(sys.argv[1:])

    print(layers)

    multiprocessing.set_start_method('fork')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # torch.set_default_device(device)
    # torch.multiprocessing.set_start_method('spawn')
    # torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.fp32_precision = "tf32"
    ###############################################
    # For reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.utils.deterministic.fill_uninitialized_memory = True
    ###############################################

    image_sizing = transforms.CenterCrop((image_size, image_size)) if crop else v2.Resize([image_size, image_size])

    if rgb:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             v2.ToDtype(torch.float, scale=True),
             v2.functional.autocontrast,
             transforms.Normalize((0.0,), (1.0,)),
             transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
             image_sizing
             # models.ViT_B_16_Weights.DEFAULT.transforms()
             ])
    else:
        transform = transforms.Compose(
            [transforms.ToTensor(),
             v2.ToDtype(torch.float, scale=True),
             v2.functional.autocontrast,
             transforms.Normalize((0.0,), (1.0,)),
             image_sizing
             ])

    try:
        all_df = pd.read_csv(filelist, header=0, names=['filename', 'deltaz', 'group'])
    except:
        all_df = pd.read_csv(filelist, header=0, names=['filename', 'deltaz'])
    # all_df = pd.read_csv(filelist, header=1)
    # print(all_df)
    group_indices = np.arange(len(all_df)) // 61
    unique_groups = np.unique(group_indices)

    np.random.shuffle(unique_groups)
    n_groups = len(unique_groups)
    n1 = int(n_groups * 0.6)
    n2 = int(n_groups * 0.2)

    train_grp = unique_groups[:n1]
    val_grp = unique_groups[n1:n1 + n2]
    test_grp = unique_groups[n1 + n2:]

    all_df['group'] = group_indices

    # train_df = pd.read_csv('/data3/DeepAutoFocus/20250417/train_noPos16_25_24.csv')
    # train_df = pd.read_csv('/data3/DeepAutoFocus/20250417/BetterDispatch/train.csv', names=['filename', 'deltaz'])
    df = all_df[all_df['group'].isin(train_grp)]
    df.to_csv('train_training.csv', sep=',', header=True, index=False)
    train_df = df.drop(columns='group')
    # print(f'{train_df=}')
    train_list = list(zip(train_df.filename, train_df.deltaz))
    train_dataset = FocusImageDataset(train_list, transform, None)

    # val_df = pd.read_csv('/data3/DeepAutoFocus/20250417/val.csv')
    # val_df = pd.read_csv('/data3/DeepAutoFocus/20250417/BetterDispatch/val.csv', names=['filename', 'deltaz'])
    df = all_df[all_df['group'].isin(val_grp)]
    df.to_csv('val_training.csv', sep=',', header=True, index=False)
    val_df = df.drop(columns='group')
    # print(f'{val_df=}')
    val_list = list(zip(val_df.filename, val_df.deltaz))
    val_dataset = FocusImageDataset(val_list, transform, None)

    # test_df = pd.read_csv('/data3/DeepAutoFocus/20250417/test.csv')
    ## test_df = pd.read_csv('/data3/DeepAutoFocus/20250417/BetterDispatch/test.csv', names=['filename', 'deltaz'])
    df = all_df[all_df['group'].isin(test_grp)]
    df.to_csv('test_training.csv', sep=',', header=False, index=False)
    test_df = df.drop(columns='group')
    #
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    img, labels, filenames = train_dataset.__getitem__(0)
    print(f'{img.shape=} {labels=} {filenames=}')

    print(f'Training dataset: {len(train_loader)}')
    print(f'Validation dataset: {len(val_loader)}')

    match model_name:
        case 'ScharrNet':
            model = ScharrNet(init_weights).to(device)
        case 'SobelNet':
            model = SobelNet(init_weights).to(device)
        case 'LaplacianNet':
            model = LaplacianNet(initw=init_weights, n_blocks=n_blocks, channels=n_channels, input_size=image_size,
                                 nonlinear=nonlinear, nonlinearh=nonlinearh, dropout=dropout).to(device)
        case 'LaplacianBlocks':
            model = LaplacianBlocks(init_weights, n_blocks, nonlinear, nonlinearh, n_channels).to(device)
        case 'ResNetreg':
            model = ResNetreg(ResidualBlock, layers, planes, input_size=image_size, dropout=dropout,
                              nonlinear=nonlinear).to(device)
        case 'ResNet':
            model = ResNet(ResidualBlock, layers, planes).to(device)
        case 'FilterResNetreg':
            model = FilterResNetreg(ResidualBlock, layers, planes, dropout=dropout, nonlinear=nonlinear, input_size=image_size,
                                    filter=WRMF(initw=init_weights, input_size=image_size), in_channels=4).to(device)
        case 'TinyWeenieRNreg':
            model = TinyWeenieRNreg(ResidualBlock, layers, planes, dropout=dropout, nonlinear=nonlinear, input_size=image_size,
                                    filter=WRMF(initw=init_weights, input_size=image_size), in_channels=4).to(device)
        case 'WRMF':
            model = WRMFnet(initw=init_weights, input_size=image_size, drop_rate=dropout).to(device)
        case _:
            raise NotImplementedError(f'Model {model_name} is not implemented')

    # model = torch.compile(model)
    # summary(model, input_size=(batch_size, 3, image_size, image_size))

    #### Training the model ##################"
    if weighted_loss is not None:
        criterion = WeightedMSELoss(method=weighted_loss)
    else:
        criterion = nn.MSELoss()

    match optim_name:
        case 'Adam':
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        case 'AdamW':
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        case 'SGD':
            optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        case 'RMSprop':
            optimizer = optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
        case _:
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # scheduler = StepLR(optimizer, step_size=10, gamma=0.8, last_epoch=-1)
    if period == 0:
        scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1 / float(n_epochs - warmup), total_iters=n_epochs - warmup)
    else:
        scheduler = CosineAnnealingLR(optimizer, period, last_epoch=-1)
    if warmup:
            warmup_scheduler = LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=warmup)
            scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[warmup])
    # reduce_on_plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    history = []

    writer = SummaryWriter(log_dir=logdir)

    print(f"{datetime.now().strftime('%H:%M:%S')}")

    try:
        min_val_loss = torch.finfo(torch.float).max
        best_metric = 0.0
        for epoch in range(n_epochs):
            history.append(train_loop(train_loader, val_loader, model, criterion, optimizer, device, lambda1, lambda2))
            # if history[-1]['val loss'] < min_val_loss:
            if history[-1]['val concordance'] > best_metric:
                best_metric = history[-1]['val concordance']
                min_val_loss = history[-1]['val loss']
                # model_scripted = torch.jit.script(model)
                # model_scripted.save(f'{outprefix}_best_model.pt')
                torch.save(model, f'{outprefix}_best_model.pth')
                print(
                    # f"Saving best model at epoch {epoch + 1} with val loss {min_val_loss} and train loss {history[-1]['train loss']}")
                    f"Saving best model at epoch {epoch + 1} with val concordance {best_metric} and train concordance {history[-1]['concordance']}")
            print(f"Epoch {epoch + 1}/{n_epochs}, "
                  f"Training Loss: {history[-1]['train loss']:.4f}, "
                  f"Validation Loss: {history[-1]['val loss']:.4f}, "
                  f"Train concordance: {history[-1]['concordance']:.4f}, "
                  f"Val concordance: {history[-1]['val concordance']:.4f}, "
                  f"learning rate: {scheduler.get_last_lr()}, "
                  f" -- ({datetime.now().strftime('%H:%M:%S')})")
            writer.add_scalars('Loss',
                               {'Training': history[-1]['train loss'],
                                'Validation': history[-1]['val loss'], 'Best': min_val_loss},
                               epoch + 1)
            writer.add_scalars('Concordance.',
                               {'Training': history[-1]['concordance'],
                                'Validation': history[-1]['val concordance'], 'Best': best_metric,
                                },
                               epoch + 1)
            writer.add_scalar('learning rate', scheduler.get_last_lr()[-1], epoch + 1)

            # Log the histogram of the model's weights
            total = 0
            grad_count = 0
            dead_grad_count = 0
            for n, m in model.blocks.items():
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        grad_count = grad_count + 1
                        g = param.grad.abs().mean().item()
                        total += g
                        if g < 1e-8:
                            dead_grad_count = dead_grad_count + 1
                            # print(f"{n}/{name} dead gradient:", name, g)
                    # print(f'weights/{n}/{name}: {param}, {epoch + 1}')
                    writer.add_histogram(f'weights/{n}/{name}', param, epoch + 1)
                    if hasattr(param, 'grad') and param.grad is not None:
                        writer.add_histogram(f'gradients/{n}/{name}.grad', param.grad, epoch + 1)
            print("mean |grad| sum:", total)
            print(f'{dead_grad_count} dead grads / {grad_count}')

            # for name, param in model.blocks.named_parameters():
            #     writer.add_histogram(f'weights/{name}', param, epoch + 1)
            #     writer.add_histogram(f'gradients/{name}.grad', param.grad, epoch + 1)
            #     # grad_norm = param.grad.norm()  # L2 norm
            #     # writer.add_scalar(f'gradients/norm/{name}', grad_norm, epoch + 1)
            #     # writer.add_scalar(f'norm_mean/{name}', grad_norm.mean(), epoch + 1)
            #     # writer.add_scalar(f'norm_max/{name}', grad_norm.max(), epoch + 1)
            #     # writer.add_scalar(f'norm_min/{name}', grad_norm.min(), epoch + 1)
            # for name, param in model.regression.named_parameters():
            # # for name, param in model.named_parameters():
            #     writer.add_histogram(f'weights/{name}', param, epoch + 1)
            #     writer.add_histogram(f'gradients/{name}.grad', param.grad, epoch + 1)
            #     # grad_norm = param.grad.norm()  # L2 norm
            #     # writer.add_scalar(f'gradients/norm/{name}', grad_norm, epoch + 1)
            #     # writer.add_scalar(f'norm_mean/{name}', grad_norm.mean(), epoch + 1)
            #     # writer.add_scalar(f'norm_max/{name}', grad_norm.max(), epoch + 1)
            #     # writer.add_scalar(f'norm_min/{name}', grad_norm.min(), epoch + 1)

            scheduler.step()
            # reduce_on_plateau.step(history[-1]['val loss'])
    finally:
        ##################################################################
        # torch.save(model.state_dict(), 'ResNet18_reg.pth')
        # model_scripted = torch.jit.script(model)  # Export to TorchScript
        # model_scripted.save(f'{outprefix}.pt')  # Save
        torch.save(model, f'{outprefix}.pth')
        ##################################################################
        df = pd.DataFrame(history)
        plt.figure(1)
        plt.title(title)
        df['train loss'].plot()
        df['val loss'].plot()
        plt.legend()

        if savefig is not None:
            plt.savefig(savefig)
        else:
            plt.show()

        writer.flush()
        writer.close()
        #
        # print("Cleaning up DataLoader...")
        # cleanup_dataloader(train_loader)
        # cleanup_dataloader(val_loader)
        # cleanup_dataloader(test_loader)
        # monitor_threads_and_processes()
        # kill_all_pt_data_workers()
        print("Done.")
