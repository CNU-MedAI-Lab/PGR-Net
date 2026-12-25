# -*- coding: utf-8 -*-
import argparse
import copy
import math
import os
import random
from collections import OrderedDict
from glob import glob

import joblib
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from model.pgr_net import UNetRetNet, compute_gt_roi_targets
from run.dataset import Dataset
from utils import count_params
from utils.metrics import dice_coef, iou_score
from utils.str2bool import str2bool


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--Model', default='pgr', help='experiment / checkpoint folder name')
    parser.add_argument('--data-root', default='/mnt/sdn/data/BraTS2023_new/', help='dataset root containing train/ and val/')
    parser.add_argument('--roi-json', default='model/roi_candidates.json', help='ROI prior JSON path')
    parser.add_argument('--input-channels', default=4, type=int)
    parser.add_argument('--base-ch', default=32, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--deepsupervision', default=True, type=str2bool)
    parser.add_argument('--aug', default=True, type=str2bool)
    parser.add_argument('--epochs', default=75, type=int)
    parser.add_argument('--warmup-epochs', default=4, type=int)
    parser.add_argument('--early-stop', default=30, type=int)
    parser.add_argument('-b', '--batch-size', default=24, type=int)
    parser.add_argument('--optimizer', default='AdamW', choices=['AdamW', 'Adam', 'SGD'])
    parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float)
    parser.add_argument('--min-lr', default=1e-6, type=float)
    parser.add_argument('--weight-decay', default=1e-2, type=float)
    parser.add_argument('--momentum', default=0.9, type=float)
    parser.add_argument('--nesterov', default=False, type=str2bool)
    parser.add_argument('--ema-decay', default=0.995, type=float)
    parser.add_argument('--grad-clip', default=1.0, type=float)
    parser.add_argument('--num-workers', default=4, type=int)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--gpu_device', type=str, default='0')
    parser.add_argument('--resume', action='store_true', help='resume weights from checkpoint/<Model>/modelbest.pth if present')
    return parser.parse_args()


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def compute_lr(epoch, max_epochs, init_lr, min_lr=1e-6, warmup_epochs=4):
    if epoch < warmup_epochs:
        return init_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
    return min_lr + 0.5 * (init_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def single_scale_loss(pred, mask, cls_weights):
    pred_f, mask_f = pred.float(), mask.float()
    weit = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask_f, kernel_size=31, stride=1, padding=15) - mask_f)
    wbce = F.binary_cross_entropy_with_logits(pred_f, mask_f, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    prob = torch.sigmoid(pred_f)
    inter_w = ((prob * mask_f) * weit).sum(dim=(2, 3))
    union_w = ((prob + mask_f) * weit).sum(dim=(2, 3))
    wiou = 1.0 - (inter_w + 1.0) / (union_w - inter_w + 1.0)

    w = cls_weights.view(1, -1)
    region_loss = ((wbce + wiou) * w).sum(dim=1) / w.sum()

    inter_c = (prob * mask_f).sum(dim=(0, 2, 3))
    denom_c = prob.sum(dim=(0, 2, 3)) + mask_f.sum(dim=(0, 2, 3))
    soft_dice = 1.0 - (2.0 * inter_c + 1.0) / (denom_c + 1.0)
    dice_loss = (soft_dice * cls_weights).sum() / cls_weights.sum()
    return region_loss.mean() + 0.6 * dice_loss


def sample_pos_soft_dice_loss(logits, tgt, cls_weights):
    prob, tgt_f = torch.sigmoid(logits.float()), tgt.float()
    inter = (prob * tgt_f).sum(dim=(2, 3))
    p_sum, g_sum = prob.sum(dim=(2, 3)), tgt_f.sum(dim=(2, 3))
    pos_mask = (g_sum > 0.5).float()
    dice = (2.0 * inter + 1.0) / (p_sum + g_sum + 1.0)
    cnt = pos_mask.sum(dim=0)
    valid = cnt > 0
    if not valid.any():
        return torch.tensor(0.0, device=logits.device)
    cls_loss = ((1.0 - dice) * pos_mask).sum(dim=0) / cnt.clamp(min=1.0)
    w = cls_weights * valid.float()
    return (cls_loss * w).sum() / w.sum().clamp(min=1e-6)


def pgr_total_loss(outputs, tgt, cls_weights, model):
    if isinstance(outputs, (tuple, list)):
        main_out, aux2, aux3 = outputs
        seg_loss = (
            single_scale_loss(main_out, tgt, cls_weights)
            + 0.30 * single_scale_loss(aux2, tgt, cls_weights)
            + 0.15 * single_scale_loss(aux3, tgt, cls_weights)
        )
    else:
        main_out = outputs
        seg_loss = single_scale_loss(main_out, tgt, cls_weights)

    pos_dice_l = sample_pos_soft_dice_loss(main_out, tgt, cls_weights)
    prob = torch.sigmoid(main_out.float())
    hier_l = F.relu(prob[:, 1] - prob[:, 0]).mean() + F.relu(prob[:, 2] - prob[:, 1]).mean()

    gt_pres = (tgt.sum(dim=(2, 3)) > 0.5).float()
    pres_l = (
        0.50 * F.binary_cross_entropy_with_logits(model.last_presence_logits['fused'].float(), gt_pres)
        + 0.25 * F.binary_cross_entropy_with_logits(model.last_presence_logits['bott'].float(), gt_pres)
        + 0.15 * F.binary_cross_entropy_with_logits(model.last_presence_logits['e4'].float(), gt_pres)
        + 0.10 * F.binary_cross_entropy_with_logits(model.last_presence_logits['e3'].float(), gt_pres)
    )

    has_wt = gt_pres[:, 0] > 0.5
    if has_wt.any():
        gt_roi = compute_gt_roi_targets(tgt[has_wt], model.roi_box_masks_160)
        rl3 = F.binary_cross_entropy_with_logits(model.last_roi_logits['e3'][has_wt].float(), gt_roi)
        rl4 = F.binary_cross_entropy_with_logits(model.last_roi_logits['e4'][has_wt].float(), gt_roi)
        roi_l = 0.5 * (rl3 + rl4)
    else:
        roi_l = torch.tensor(0.0, device=tgt.device)

    return seg_loss + 0.35 * pos_dice_l + 0.05 * hier_l + 0.15 * pres_l + 0.10 * roi_l


def train(args, train_loader, model, ema, optimizer, cls_weights, epoch, device):
    losses, ious = AverageMeter(), AverageMeter()
    model.train()
    cur_lr = compute_lr(epoch, args.epochs, args.lr, min_lr=args.min_lr, warmup_epochs=args.warmup_epochs)
    for pg in optimizer.param_groups:
        pg['lr'] = cur_lr

    for inp, target in tqdm(train_loader, total=len(train_loader)):
        inp = inp.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inp)
        loss = pgr_total_loss(outputs, target, cls_weights, model)
        if not torch.isfinite(loss):
            print('[WARN] non-finite loss skipped')
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()
        ema.update(model)

        main_out = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        with torch.no_grad():
            iou = iou_score(main_out.detach().float(), target)
        losses.update(loss.item(), inp.size(0))
        ious.update(iou, inp.size(0))

    return OrderedDict([('lr', cur_lr), ('loss', losses.avg), ('iou', ious.avg)])


@torch.no_grad()
def validate(val_loader, val_case_indices, num_cases, model, cls_weights, device):
    losses, ious = AverageMeter(), AverageMeter()
    smooth = 1e-5
    d_sum = np.zeros(3, dtype=np.float64)
    vol_inter = np.zeros((num_cases, 3), dtype=np.float64)
    vol_pred = np.zeros((num_cases, 3), dtype=np.float64)
    vol_gt = np.zeros((num_cases, 3), dtype=np.float64)
    n_tot = 0
    idx_offset = 0

    model.eval()
    for inp, target in tqdm(val_loader, total=len(val_loader)):
        inp = inp.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        out = model(inp)
        loss = single_scale_loss(out, target, cls_weights)
        iou = iou_score(out.float(), target)

        pred = (torch.sigmoid(out.float()) > 0.5).float()
        inter = (pred * target).sum(dim=(2, 3))
        ps, gs = pred.sum(dim=(2, 3)), target.sum(dim=(2, 3))
        dice = (2.0 * inter + smooth) / (ps + gs + smooth)

        bsz = inp.size(0)
        d_sum += dice.cpu().numpy().sum(axis=0)
        cids = val_case_indices[idx_offset : idx_offset + bsz]
        np.add.at(vol_inter, cids, inter.cpu().numpy())
        np.add.at(vol_pred, cids, ps.cpu().numpy())
        np.add.at(vol_gt, cids, gs.cpu().numpy())

        losses.update(loss.item(), bsz)
        ious.update(iou, bsz)
        n_tot += bsz
        idx_offset += bsz

    d1, d2, d3 = (d_sum / max(1, n_tot)).tolist()
    vol_d = ((2.0 * vol_inter + smooth) / (vol_pred + vol_gt + smooth)).mean(axis=0)
    return OrderedDict([
        ('loss', losses.avg),
        ('iou', ious.avg),
        ('dice1', d1),
        ('dice2', d2),
        ('dice3', d3),
        ('dice_mean', (d1 + d2 + d3) / 3.0),
        ('vol_mean', float(vol_d.mean())),
    ])


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    cudnn.benchmark = True

    ckpt_dir = f'checkpoint/{args.Model}'
    os.makedirs(ckpt_dir, exist_ok=True)

    print('Config -----')
    with open(f'{ckpt_dir}/args.txt', 'w') as f:
        for arg in vars(args):
            print(f'{arg}: {getattr(args, arg)}')
            print(f'{arg}: {getattr(args, arg)}', file=f)
    print('------------')
    joblib.dump(args, f'{ckpt_dir}/args.pkl')

    train_img_paths = sorted(glob(f'{args.data_root}/train/Image/*'))
    train_mask_paths = sorted(glob(f'{args.data_root}/train/Mask/*'))
    val_img_paths = sorted(glob(f'{args.data_root}/val/Image/*'))
    val_mask_paths = sorted(glob(f'{args.data_root}/val/Mask/*'))
    print(f'train_num: {len(train_img_paths)} | val_num: {len(val_img_paths)}')

    cids_str = [os.path.basename(p)[:-4].rsplit('_', 1)[0] for p in val_img_paths]
    unique_cids = sorted(set(cids_str))
    c2i = {c: i for i, c in enumerate(unique_cids)}
    val_case_indices = np.array([c2i[c] for c in cids_str], dtype=np.int64)

    model = UNetRetNet(
        in_ch=args.input_channels,
        num_classes=3,
        base_ch=args.base_ch,
        retention_heads=4,
        retention_dim=64,
        retention_at='all',
        dropout=args.dropout,
        retention_window=8,
        retention_shift=4,
        ret_replace_at=['enc3', 'enc4', 'bottleneck', 'dec4', 'dec3'],
        roi_json_path=args.roi_json,
        deep_supervision=args.deepsupervision,
    ).to(device)
    print(f'Model params: {count_params(model):,} ({count_params(model)/1e6:.2f}M)')

    best_ckpt = f'{ckpt_dir}/modelbest.pth'
    if args.resume and os.path.exists(best_ckpt):
        model.load_state_dict(torch.load(best_ckpt, map_location=device))
        print(f'=> Resumed weights from {best_ckpt}')

    ema = ModelEMA(model, decay=args.ema_decay)
    cls_weights = torch.tensor([1.0, 1.3, 1.45], device=device, dtype=torch.float32)

    if args.optimizer == 'AdamW':
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'Adam':
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr,
                              momentum=args.momentum, weight_decay=args.weight_decay, nesterov=args.nesterov)

    train_loader = torch.utils.data.DataLoader(
        Dataset(args, train_img_paths, train_mask_paths, aug=args.aug),
        batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=args.num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        Dataset(args, val_img_paths, val_mask_paths, aug=False),
        batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=args.num_workers,
    )

    columns = ['epoch', 'lr', 'loss', 'iou', 'val_loss', 'val_iou', 'dice1', 'dice2', 'dice3', 'dice_mean', 'vol_mean']
    rows = []
    best_dice, best_3d, trigger = 0.0, 0.0, 0

    for epoch in range(args.epochs):
        print(f'Epoch [{epoch}/{args.epochs}]')
        train_log = train(args, train_loader, model, ema, optimizer, cls_weights, epoch, device)
        eval_model = ema.ema if epoch >= args.warmup_epochs else model
        val_log = validate(val_loader, val_case_indices, len(unique_cids), eval_model, cls_weights, device)

        print(
            f"lr {train_log['lr']:.6f} - loss {train_log['loss']:.4f} - iou {train_log['iou']:.4f} "
            f"- val_loss {val_log['loss']:.4f} - dice1 {val_log['dice1']:.4f} - dice2 {val_log['dice2']:.4f} "
            f"- dice3 {val_log['dice3']:.4f} - dice_mean {val_log['dice_mean']:.4f} - 3d_mean {val_log['vol_mean']:.4f}"
        )

        rows.append({
            'epoch': epoch, 'lr': train_log['lr'], 'loss': train_log['loss'], 'iou': train_log['iou'],
            'val_loss': val_log['loss'], 'val_iou': val_log['iou'],
            'dice1': val_log['dice1'], 'dice2': val_log['dice2'], 'dice3': val_log['dice3'],
            'dice_mean': val_log['dice_mean'], 'vol_mean': val_log['vol_mean'],
        })
        pd.DataFrame(rows, columns=columns).to_csv(f'{ckpt_dir}/log.csv', index=False)

        trigger += 1
        if val_log['dice_mean'] > best_dice:
            best_dice = val_log['dice_mean']
            torch.save(eval_model.state_dict(), best_ckpt)
            print('=> saved best model (slice)')
            trigger = 0
        if val_log['vol_mean'] > best_3d:
            best_3d = val_log['vol_mean']
            torch.save(eval_model.state_dict(), f'{ckpt_dir}/modelbest_3d.pth')
            print('=> saved best model (3D)')

        if args.early_stop is not None and trigger >= args.early_stop:
            print('=> early stopping')
            break

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
