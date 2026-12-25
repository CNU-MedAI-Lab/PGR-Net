import argparse
import os
import warnings
from collections import defaultdict
from glob import glob

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model.pgr_net import UNetRetNet
from run.dataset import Dataset
from utils.metrics import dice_coef, iou_score, ppv, sensitivity

try:
    from hausdorff import hausdorff_distance
except ImportError:
    hausdorff_distance = None
    print("[WARN] hausdorff_distance module not found, skipping Hausdorff metric")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default="BraTS2023", help='Dataset name')
    parser.add_argument('--Model', default="pgr", help='Model Name')
    parser.add_argument('--data-root', default='/mnt/sdn/data/BraTS2023_new/', help='Dataset root containing val/ or test/')
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--roi-json', default='model/roi_candidates.json', help='ROI prior JSON path')
    parser.add_argument('--input-channels', default=4, type=int)
    parser.add_argument('--base-ch', default=32, type=int)
    parser.add_argument('--batch-size', default=32, type=int)
    parser.add_argument('--checkpoint', default=None, help='Path to model checkpoint')
    parser.add_argument('--tta', action='store_true', help='Enable horizontal-flip TTA')
    parser.add_argument('--save-images', action='store_true', help='Save input, label and prediction images')
    parser.add_argument('--save-mode', default='samples', choices=['all', 'samples'])
    parser.add_argument('--save-examples', default=40, type=int)
    parser.add_argument('--gpu-device', type=str, default='0')
    return parser.parse_args()


def calculate_metrics(pb, gt):
    dice = dice_coef(pb, gt)
    iou = iou_score(pb, gt)
    precision = ppv(pb, gt)
    sens = sensitivity(pb, gt)
    haus = hausdorff_distance(gt, pb) if hausdorff_distance is not None else np.nan
    return dice, iou, precision, sens, haus


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    result_dir = f'checkpoint/{args.Model}/result'
    os.makedirs(result_dir, exist_ok=True)

    input_dir = os.path.join(result_dir, 'input')
    pred_dir = os.path.join(result_dir, 'pred')
    label_dir = os.path.join(result_dir, 'label')
    input_samples_dir = os.path.join(result_dir, 'input_samples')
    pred_samples_dir = os.path.join(result_dir, 'pred_samples')
    label_samples_dir = os.path.join(result_dir, 'label_samples')

    if args.save_images:
        for save_dir in [input_dir, pred_dir, label_dir, input_samples_dir, pred_samples_dir, label_samples_dir]:
            os.makedirs(save_dir, exist_ok=True)

    model = UNetRetNet(
        in_ch=args.input_channels,
        num_classes=3,
        base_ch=args.base_ch,
        retention_heads=4,
        retention_dim=64,
        retention_at='all',
        dropout=0.1,
        retention_window=8,
        retention_shift=4,
        ret_replace_at=['enc3', 'enc4', 'bottleneck', 'dec4', 'dec3'],
        roi_json_path=args.roi_json,
        deep_supervision=False,
    ).to(device)

    ckpt_path = args.checkpoint or f'checkpoint/{args.Model}/modelbest.pth'
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"=> Loaded checkpoint: {ckpt_path} (tta={args.tta})")
    else:
        print(f"[WARN] Checkpoint not found at {ckpt_path}")
    model.eval()

    img_paths = sorted(glob(f'{args.data_root}/{args.split}/Image/*'))
    mask_paths = sorted(glob(f'{args.data_root}/{args.split}/Mask/*'))
    print(f"{args.split}_img_paths: {len(img_paths)} | {args.split}_mask_paths: {len(mask_paths)}")

    val_dataset = Dataset(args, img_paths, mask_paths)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    metrics = {
        'wt_dice': [], 'tc_dice': [], 'et_dice': [],
        'wt_ppv': [], 'tc_ppv': [], 'et_ppv': [],
        'wt_sens': [], 'tc_sens': [], 'et_sens': [],
        'wt_iou': [], 'tc_iou': [], 'et_iou': [],
        'wt_haus': [], 'tc_haus': [], 'et_haus': []
    }
    vol_stats = defaultdict(lambda: np.zeros((3, 3), dtype=np.float64))

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i, (inp, target) in tqdm(enumerate(val_loader), total=len(val_loader)):
            inp = inp.to(device)
            prob_t = torch.sigmoid(model(inp))
            if args.tta:
                prob_flip = torch.flip(torch.sigmoid(model(torch.flip(inp, dims=[3]))), dims=[3])
                prob_t = 0.5 * (prob_t + prob_flip)
            output = prob_t.cpu().numpy()
            target_np = target.cpu().numpy()

            for j in range(output.shape[0]):
                global_idx = i * args.batch_size + j
                cid = os.path.basename(img_paths[global_idx])[:-4].rsplit('_', 1)[0]
                pb = (output[j] > 0.5).astype(np.float32)
                gt = target_np[j]

                for k, name in enumerate(['wt', 'tc', 'et']):
                    d, iou, p, s, h = calculate_metrics(pb[k], gt[k])
                    metrics[f'{name}_dice'].append(d)
                    metrics[f'{name}_ppv'].append(p)
                    metrics[f'{name}_sens'].append(s)
                    metrics[f'{name}_iou'].append(iou)
                    metrics[f'{name}_haus'].append(h)

                    vol_stats[cid][k, 0] += float((pb[k] * gt[k]).sum())
                    vol_stats[cid][k, 1] += float(pb[k].sum())
                    vol_stats[cid][k, 2] += float(gt[k].sum())

                if args.save_images:
                    save_name = f"{global_idx:06d}.png"
                    if args.save_mode == 'all' or global_idx < args.save_examples:
                        cur_input_dir = input_dir if args.save_mode == 'all' else input_samples_dir
                        cur_label_dir = label_dir if args.save_mode == 'all' else label_samples_dir
                        cur_pred_dir = pred_dir if args.save_mode == 'all' else pred_samples_dir

                        input_img = inp[j, 0].detach().cpu().numpy()
                        input_img = (input_img - input_img.min()) / (input_img.max() - input_img.min() + 1e-8)
                        cv2.imwrite(os.path.join(cur_input_dir, save_name), (input_img * 255).astype(np.uint8))

                        rgb_gt = np.zeros((gt.shape[1], gt.shape[2], 3), dtype=np.uint8)
                        rgb_pred = np.zeros((pb.shape[1], pb.shape[2], 3), dtype=np.uint8)
                        for c_idx in range(3):
                            rgb_gt[..., c_idx][gt[c_idx] > 0.5] = 255
                            rgb_pred[..., c_idx][pb[c_idx] > 0.5] = 255
                        cv2.imwrite(os.path.join(cur_label_dir, save_name), rgb_gt)
                        cv2.imwrite(os.path.join(cur_pred_dir, save_name), rgb_pred)

    mean_log = {k: float(np.nanmean(v)) for k, v in metrics.items()}
    mean_log['mean_dice'] = float(np.mean([mean_log['wt_dice'], mean_log['tc_dice'], mean_log['et_dice']]))

    smooth = 1e-5
    vol_dices = {name: [] for name in ['wt', 'tc', 'et']}
    for arr in vol_stats.values():
        for k, name in enumerate(['wt', 'tc', 'et']):
            inter, pb_s, gt_s = arr[k]
            vol_dices[name].append((2.0 * inter + smooth) / (pb_s + gt_s + smooth))
    for name in ['wt', 'tc', 'et']:
        mean_log[f'{name}_3d_dice'] = float(np.mean(vol_dices[name]))
    mean_log['mean_3d_dice'] = float(np.mean([mean_log['wt_3d_dice'], mean_log['tc_3d_dice'], mean_log['et_3d_dice']]))

    for name, value in mean_log.items():
        print(f"{name}: {value:.4f}")

    log_path = f'checkpoint/{args.Model}/testlogall.csv'
    pd.DataFrame([mean_log]).to_csv(log_path, index=False)
    print(f"Saved log to {log_path}")


if __name__ == '__main__':
    main()
