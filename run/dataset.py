import os
import random
import cv2
import numpy as np
import torch.utils.data


class Dataset(torch.utils.data.Dataset):
    def __init__(self, args, img_paths, mask_paths, aug=False):
        assert len(img_paths) == len(mask_paths), "Image/Mask count mismatch"
        self.args = args
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.aug = aug

    def __len__(self):
        return len(self.img_paths)

    def _augment(self, img, mask):
        # 1) Horizontal flip (preserves bilateral brain ROI symmetry)
        if random.random() < 0.5:
            img = np.ascontiguousarray(img[:, :, ::-1])
            mask = np.ascontiguousarray(mask[:, :, ::-1])

        # 2) Mild random affine
        if random.random() < 0.6:
            _, H, W = img.shape
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), random.uniform(-10.0, 10.0), random.uniform(0.94, 1.06))
            M[0, 2] += random.uniform(-6.0, 6.0)
            M[1, 2] += random.uniform(-6.0, 6.0)
            img_out = np.empty_like(img)
            for c in range(img.shape[0]):
                img_out[c] = cv2.warpAffine(img[c], M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            mask_out = np.empty_like(mask)
            for c in range(mask.shape[0]):
                mask_out[c] = cv2.warpAffine(mask[c], M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            img, mask = img_out, mask_out

        # 3) Per-modality gamma + contrast/brightness jitter
        if random.random() < 0.6:
            for c in range(img.shape[0]):
                nz = img[c] > 0.01
                if nz.any():
                    vals = np.clip(img[c, nz], 1e-4, 1.0)
                    vals = np.power(vals, random.uniform(0.85, 1.15)) * random.uniform(0.90, 1.10) + random.uniform(-0.04, 0.04)
                    img[c, nz] = np.clip(vals, 0.0, 1.0)

        # 4) Mild per-modality gain jitter
        if random.random() < 0.4:
            gains = np.random.uniform(0.88, 1.12, size=(img.shape[0], 1, 1)).astype(np.float32)
            nz_mask = (img > 0.01).astype(np.float32)
            img = np.clip(img * (1.0 - nz_mask) + (img * gains) * nz_mask, 0.0, 1.0)

        # 5) Mild Gaussian noise on brain pixels
        if random.random() < 0.35:
            noise = np.random.normal(0.0, 0.02, size=img.shape).astype(np.float32)
            nz_mask = (img > 0.01).astype(np.float32)
            img = np.clip(img + noise * nz_mask, 0.0, 1.0)

        return img, mask

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        mask_path = self.mask_paths[idx]
        if os.path.basename(img_path) != os.path.basename(mask_path):
            raise RuntimeError(f"Mismatched image/mask pair: {img_path} vs {mask_path}")

        npimage = np.load(img_path).astype(np.float32)
        npmask = np.load(mask_path).astype(np.float32)

        if np.max(npimage) == -9.0:
            npimage[npimage == -9.0] = 0.0
        else:
            amin = np.amin(npimage)
            amax = np.amax(npimage)
            npimage = (npimage - amin + 1e-5) / (amax - amin + 1e-5)

        if self.aug:
            npimage, npmask = self._augment(npimage, npmask)

        return npimage, npmask
