import os
import glob
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

from steve import STEVE
from utils import linear_warmup, cosine_anneal
from ari import evaluate_ari


class CO3DVideoDataset(Dataset):
    # Load video clips (with or without foreground masks) from CO3D folders
    def __init__(self, root_glob, img_size=64, ep_len=3, with_masks=False, stride=1):
        self.episodes = []
        self.with_masks = with_masks
        self.img_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
        self.mask_tf = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
        ])

        for folder in sorted(glob.glob(root_glob)):
            imgs = sorted(glob.glob(os.path.join(folder, "*_image.png")))
            for i in range(0, len(imgs) - ep_len + 1, stride):
                self.episodes.append(imgs[i:i + ep_len])

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        img_paths = self.episodes[idx]
        frames = [self.img_tf(Image.open(p).convert("RGB")) for p in img_paths]
        video = torch.stack(frames, dim=0)  # (T, C, H, W)

        if not self.with_masks:
            return video

        # Load binary foreground masks -> (T, K=2, 1, H, W): slot 0 = background, slot 1 = foreground object
        masks_list = []
        for p in img_paths:
            mp = p.replace("_image.png", "_mask.png")
            m_img = self.mask_tf(Image.open(mp).convert("L"))
            fg = (torch.from_numpy(np.array(m_img)) > 127).float()
            bg = 1.0 - fg
            masks_list.append(torch.stack([bg, fg], dim=0).unsqueeze(1))  # (2, 1, H, W)
        true_masks = torch.stack(masks_list, dim=0)  # (T, 2, 1, H, W)
        return video, true_masks


def apply_developmental_transform(video, sigma=0.0, color_alpha=1.0):
    # Apply Gaussian blur and greyscale-to-color transform
    B, T, C, H, W = video.shape
    x = video.reshape(B * T, C, H, W)

    # 1. Low-pass Gaussian Blur
    if sigma > 1e-3:
        k_size = int(2 * math.ceil(3 * sigma) + 1)
        coords = torch.arange(k_size, dtype=x.dtype, device=x.device) - (k_size - 1) / 2.0
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        kernel_2d = torch.outer(g, g).view(1, 1, k_size, k_size).repeat(C, 1, 1, 1)
        pad = k_size // 2
        x = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode='reflect'), kernel_2d, groups=C)

    # 2. Greyscale to Color interpolation
    if color_alpha < 1.0 - 1e-3:
        gray = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).repeat(1, 3, 1, 1)
        x = (1.0 - color_alpha) * gray + color_alpha * x

    return x.clamp(0.0, 1.0).view(B, T, C, H, W)


def compute_mbo(true_masks, pred_masks):
    # Compute Mean Best Overlap (mBO) score on foreground objects (channel 1+)
    B, T, K_gt, _, H, W = true_masks.shape
    K_pr = pred_masks.shape[2]
    pred_hard = pred_masks.squeeze(3).argmax(dim=2)
    pred_one_hot = F.one_hot(pred_hard, num_classes=K_pr).permute(0, 1, 4, 2, 3).float()

    ious = []
    for b in range(B):
        for k in range(1, K_gt):  # Skip background channel 0
            gt_k = true_masks[b, :, k, 0]
            if gt_k.sum() < 1.0:
                continue
            gt_flat = gt_k.reshape(-1)
            best_iou = 0.0
            for s in range(K_pr):
                pr_flat = pred_one_hot[b, :, s].reshape(-1)
                inter = (gt_flat * pr_flat).sum().item()
                union = ((gt_flat + pr_flat) > 0).float().sum().item()
                if union > 0:
                    best_iou = max(best_iou, inter / union)
            ious.append(best_iou)
    return float(np.mean(ious)) if ious else 0.0


@torch.no_grad()
def evaluate_model(model, val_loader, sigma=0.0, color_alpha=1.0):
    # Evaluate FG-ARI and mBO on CO3D validation set
    model.eval()
    aris, mbos = [], []
    for video, true_masks in val_loader:
        video = apply_developmental_transform(video.cuda(), sigma=sigma, color_alpha=color_alpha)
        _, _, pred_masks = model.encode(video)

        B_e, T_e, K_gt, _, H_e, W_e = true_masks.shape
        K_pr = pred_masks.shape[2]
        # Exclude background slot 0 from true_masks for Foreground-ARI (FG-ARI)
        fg_true = true_masks[:, :, :, 0].permute(0, 2, 1, 3, 4).reshape(B_e, K_gt, T_e * H_e * W_e).cpu()
        pm_3d = pred_masks.squeeze(3).permute(0, 2, 1, 3, 4).reshape(B_e, K_pr, T_e * H_e * W_e).cpu()

        ari = evaluate_ari(fg_true, pm_3d)
        mbo = compute_mbo(true_masks.cpu(), pred_masks.cpu())
        aris.append(ari)
        mbos.append(mbo)
    return float(np.mean(aris)) * 100.0, float(np.mean(mbos)) * 100.0


class ModelArgs:
    # Default STEVE 64x64 model parameters
    image_size = 64
    img_channels = 3
    num_iterations = 2
    num_slots = 15
    cnn_hidden_size = 64
    slot_size = 192
    mlp_hidden_size = 192
    num_predictor_blocks = 1
    num_predictor_heads = 4
    predictor_dropout = 0.0
    vocab_size = 4096
    num_decoder_blocks = 8
    num_decoder_heads = 4
    d_model = 192
    dropout = 0.1


def run_co3d_experiment(mode_name, init_ckpt, save_ckpt, epochs=25, batch_size=16,
                        sigma_start=0.0, sigma_end=0.0, color_start=1.0, color_end=1.0,
                        eval_sigma=0.0, eval_color=1.0):
    # Train and evaluate STEVE on CO3D categories 1-10
    print(f"\n--- Starting {mode_name} ---")
    os.makedirs(os.path.dirname(save_ckpt), exist_ok=True)
    args = ModelArgs()

    train_dataset = CO3DVideoDataset(root_glob='co3d_train/*', img_size=64, ep_len=3, with_masks=False, stride=1)
    val_dataset = CO3DVideoDataset(root_glob='co3d_eval/*', img_size=64, ep_len=3, with_masks=False, stride=3)
    eval_dataset = CO3DVideoDataset(root_glob='co3d_eval/*', img_size=64, ep_len=6, with_masks=True, stride=6)
    print(f"Loaded {len(train_dataset)} train clips, {len(val_dataset)} val clips, {len(eval_dataset)} eval clips")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    eval_loader = DataLoader(eval_dataset, batch_size=8, shuffle=False, num_workers=2)

    model = STEVE(args)
    if init_ckpt and os.path.exists(init_ckpt):
        ckpt = torch.load(init_ckpt, map_location='cpu')
        model.load_state_dict(ckpt['model'] if 'model' in ckpt else ckpt)
        print(f"Loaded initial weights from: {init_ckpt}")
    model = model.cuda()

    optimizer = torch.optim.Adam([
        {'params': (x[1] for x in model.named_parameters() if 'dvae' in x[0]), 'lr': 1e-4},
        {'params': (x[1] for x in model.named_parameters() if 'steve_encoder' in x[0]), 'lr': 5e-5},
        {'params': (x[1] for x in model.named_parameters() if 'steve_decoder' in x[0]), 'lr': 1e-4},
    ])

    total_steps = epochs * len(train_loader)
    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        progress = (epoch - 1) / max(1, epochs - 1)
        cur_sigma = sigma_start + progress * (sigma_end - sigma_start)
        cur_color = color_start + progress * (color_end - color_start)

        model.train()
        train_loss = 0.0
        for video in train_loader:
            global_step += 1
            tau = cosine_anneal(global_step, 0.5, 0.1, 0, max(1, total_steps // 2))
            lr_warmup = linear_warmup(global_step, 0.0, 1.0, 0, min(200, total_steps // 5))
            optimizer.param_groups[1]['lr'] = lr_warmup * 5e-5
            optimizer.param_groups[2]['lr'] = lr_warmup * 1e-4

            video = apply_developmental_transform(video.cuda(), sigma=cur_sigma, color_alpha=cur_color)
            optimizer.zero_grad()
            _, cross_entropy, mse, _ = model(video, tau, hard=False)
            loss = mse + cross_entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.05)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for video in val_loader:
                video = apply_developmental_transform(video.cuda(), sigma=cur_sigma, color_alpha=cur_color)
                _, cross_entropy, mse, _ = model(video, 0.1, hard=True)
                val_loss += (mse + cross_entropy).item()
        val_loss /= len(val_loader)

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            torch.save({'model': model.state_dict()}, save_ckpt)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] | sigma={cur_sigma:.2f}, color={cur_color:.2f} | Train Loss: {train_loss:.2f} | Val Loss: {val_loss:.2f}")

    best_ckpt = torch.load(save_ckpt, map_location='cpu')
    model.load_state_dict(best_ckpt['model'])
    fg_ari, mbo = evaluate_model(model, eval_loader, sigma=eval_sigma, color_alpha=eval_color)
    print(f"RESULT [{mode_name}] -> FG-ARI: {fg_ari:.2f}% | mBO: {mbo:.2f}%")
    return fg_ari, mbo
