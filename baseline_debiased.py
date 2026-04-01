"""
baseline_debiased.py
====================
Standard backpropagation ViT-Small training with an optional AttentionDebiaser
auxiliary loss on Q and K projections.

Default method
--------------
When debiasing is enabled, every attention block builds detached debiased Q/K
targets with `AttentionDebiaser.compute_targets()` and adds a regression loss:

    L = L_CE + debias_weight * mean_over_layers(
        MSE(Q, Q*) + MSE(K, K*)
    )

This is the closest BP analogue to the debiasing logic used by gram_dtp.py:
the same target-construction math from dtp_utils.py is reused, but the model is
still trained end-to-end with ordinary backpropagation.

Legacy mode
-----------
`--aux_mode kl` is kept as an ablation and applies KL(A || sharpen(A)) on the
current attention maps, but it is not the default method.

Setting debias_weight=0 reproduces the plain baseline exactly.

Usage:
  # plain baseline (sanity check, should match baseline.py)
  python baseline_debiased.py --debias_weight 0.0 --out_dir runs/ctrl

  # default debiased BP: Q/K target MSE on all layers
  python baseline_debiased.py --debias_weight 0.1 --temperature 0.5

  # legacy KL ablation
  python baseline_debiased.py --debias_weight 0.1 --aux_mode kl --temperature 0.5

  # other datasets
  python baseline_debiased.py --c100 --debias_weight 0.1
  python baseline_debiased.py --pretrained --debias_weight 0.1

================================================================================
【版本说明 / 实验设计日志】
================================================================================

本脚本版本：baseline_debiased.py
作用：标准反向传播（BP）训练 ViT-Small，并可选加入 AttentionDebiaser 辅助损失。
      当 debias_weight=0 时，退化为纯 BP 基线；当 debias_weight>0 时，在 CE 损失之外
      对所有 attention block 的 Q、K 映射施加去偏目标约束，使 BP 版本尽量贴近
      dtp_utils.py 中的 AttentionDebiaser 设计。

默认方案：
  - aux_mode=mse:
      使用 AttentionDebiaser.compute_targets() 从当前 attention 概率构造 Q* / K*，
      再对当前 Q / K 做 MSE 约束。这是 BP 版本的主方案。

保留方案：
  - aux_mode=kl:
      直接在 attention 概率空间上做 KL(A || sharpen(A))，仅作为旧版对照实验保留。

对比实验设计
-------------
实验目的：
  验证 AttentionDebiaser 的目标构造思想是否也能在标准 BP 框架下带来收益，
  并与 gram_dtp.py 中的 DTP + AttentionDebiaser 方法进行横向对比。

对比组：
  ① ctrl（控制组）            : --debias_weight 0.0
      纯标准 BP，无任何去偏干预，作为基准线。

  ② BP-debias（主方案）       : --debias_weight 0.1 --aux_mode mse
      BP + AttentionDebiaser Q/K target MSE（所有 attention 层）。

  ③ BP-kl（保留对照）         : --debias_weight 0.1 --aux_mode kl
      BP + KL on attention，仅用于和旧实验结果保持可比。

  ④ DTP-debias（主方法）      : gram_dtp.py --debias  （见 gram_dtp.py）
      Gram 记忆 DTP + AttentionDebiaser，目标传播与去偏的联合方案。

记录指标：
  - 每 epoch 的训练/测试 loss 与 accuracy
  - 平均辅助去偏损失（debias_loss_avg）
  - 各层 Q/K/V 权重范数与最大奇异值（反映学习动态）
  - 每 50 epoch 保存注意力热力图（attn/）和权重快照（weight_figs/）
================================================================================
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from transformers import ViTConfig, ViTModel
from visualize_weights import plot_layer_heatmaps, plot_per_layer_lines, plot_qkv_vs_fc2, plot_weight_snapshot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
import time

from dtp_utils import AttentionDebiaser

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from datasets import load_dataset as hf_load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HuggingFace Dataset Wrapper
# ═══════════════════════════════════════════════════════════════════════════════

class HFDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, hf_split, transform=None):
        self.hf_split  = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.hf_split)

    def __getitem__(self, idx):
        item  = self.hf_split[idx]
        image = item["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, item["label"]


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Model
# ═══════════════════════════════════════════════════════════════════════════════

VIT_SMALL_HF = "WinKawaks/vit-small-patch16-224"


def _make_vit_model(pretrained: bool = False) -> ViTModel:
    if pretrained:
        model = ViTModel.from_pretrained(VIT_SMALL_HF, add_pooling_layer=False)
    else:
        config = ViTConfig.from_pretrained(VIT_SMALL_HF)
        model = ViTModel(config, add_pooling_layer=False)

    # Zero out and freeze Q/K/V biases (matches baseline.py).
    for layer in model.encoder.layer:
        attn = layer.attention.attention
        for proj in (attn.query, attn.key, attn.value):
            if proj.bias is not None:
                proj.bias.data.zero_()
                proj.bias.requires_grad_(False)
    return model


class ViT_Debiased(nn.Module):
    """
    ViT-Small with forward hooks that capture Q and K activations per layer.

    After each forward call model.layer_Q[i] and model.layer_K[i] hold the
    (B, N, D) activations with gradient, ready for the auxiliary loss.
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super().__init__()
        self.vit  = _make_vit_model(pretrained=pretrained)
        self.head = nn.Linear(self.vit.config.hidden_size, num_classes)

        num_layers   = len(self.vit.encoder.layer)
        self.layer_Q = [None] * num_layers
        self.layer_K = [None] * num_layers

        self._hooks = []
        for li, layer in enumerate(self.vit.encoder.layer):
            attn = layer.attention.attention
            self._hooks.append(
                attn.query.register_forward_hook(self._make_hook(li, self.layer_Q))
            )
            self._hooks.append(
                attn.key.register_forward_hook(self._make_hook(li, self.layer_K))
            )

    @staticmethod
    def _make_hook(idx: int, store: list):
        def hook(module, input, output):
            store[idx] = output   # keep grad for auxiliary loss
        return hook

    def forward(self, x):
        vit_out = self.vit(pixel_values=x)
        hidden  = vit_out.last_hidden_state          # (B, N, D)
        logits  = self.head(hidden.mean(dim=1))
        return logits

    def get_attention_probs(self):
        """Compute attention probabilities from stored Q/K hook activations."""
        nh = self.vit.config.num_attention_heads
        probs = {}
        for i, (Q, K) in enumerate(zip(self.layer_Q, self.layer_K)):
            if Q is None or K is None:
                continue
            B, N, D = Q.shape
            dh = D // nh
            Q_ = Q.detach().reshape(B, N, nh, dh).permute(0, 2, 1, 3)
            K_ = K.detach().reshape(B, N, nh, dh).permute(0, 2, 1, 3)
            scores = (Q_ @ K_.transpose(-2, -1)) / (dh ** 0.5)
            probs[i] = F.softmax(scores, dim=-1)
        return probs


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Plotting
# ═══════════════════════════════════════════════════════════════════════════════

def plot_curves(train_loss_hist, train_acc_hist, test_loss_hist, test_acc_hist,
                best_epoch, best_acc, result_dir, dataset_name, mode_display):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"ViT-Small — {mode_display} ({dataset_name})",
                 fontsize=16, fontweight="bold")
    color = "#d62728"
    for ax, data, title, ylabel in [
        (axes[0, 0], train_loss_hist, "Train Loss",     "Loss"),
        (axes[0, 1], test_loss_hist,  "Test Loss",      "Loss"),
        (axes[1, 0], train_acc_hist,  "Train Accuracy", "Accuracy (%)"),
        (axes[1, 1], test_acc_hist,   "Test Accuracy",  "Accuracy (%)"),
    ]:
        ax.plot(data, color=color, linewidth=1.5, label=mode_display)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.legend(); ax.grid(True, alpha=0.3)
    axes[1, 1].plot(best_epoch, best_acc, "o", color=color, markersize=8)
    axes[1, 1].annotate(f"{best_acc:.1f}%", (best_epoch, best_acc),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=9, color=color)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plot_path = os.path.join(result_dir, "curves_debiased.png")
    plt.savefig(plot_path, dpi=150); plt.close()
    print(f"  [Plot] Curves saved to {plot_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Attention Heatmaps
# ═══════════════════════════════════════════════════════════════════════════════

def visualize_attention(model, viz_images, viz_targets, epoch,
                        _wandb_on, class_names, mode_display,
                        image_size=224, patch_size=16,
                        save_dir="./result/attn"):
    """Plot image + averaged attention heatmap for fixed images."""
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    grid = image_size // patch_size

    with torch.no_grad():
        outputs = model(viz_images.to(device))
        preds = outputs.argmax(dim=1).cpu()

    ap = model.get_attention_probs()
    attn_probs = None
    if ap:
        last_layer = max(ap.keys())
        attn_probs = ap[last_layer]

    n_imgs = viz_images.size(0)
    fig, axes = plt.subplots(n_imgs, 2, figsize=(5, 2.8 * n_imgs))
    fig.suptitle(f"{mode_display} — Attention Maps (Epoch {epoch})",
                 fontsize=11, fontweight="bold")

    inv = lambda t: (t * 0.5 + 0.5).clamp(0, 1)

    for idx in range(n_imgs):
        img_np = inv(viz_images[idx]).permute(1, 2, 0).cpu().numpy()
        gt   = class_names[viz_targets[idx].item()]
        pred = class_names[preds[idx].item()]

        if attn_probs is not None:
            cls_attn = attn_probs[idx].mean(dim=0)[0, 1:]
            attn_map = cls_attn.cpu().float().reshape(1, 1, grid, grid)
            attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
            attn_up = F.interpolate(attn_map, size=(image_size, image_size),
                                    mode='bilinear', align_corners=False)
            attn_up = attn_up.squeeze().numpy()
        else:
            attn_up = np.zeros((image_size, image_size))

        ax_img  = axes[idx, 0]
        ax_attn = axes[idx, 1]

        ax_img.imshow(img_np)
        ax_img.set_title(f"GT: {gt}\nPred: {pred}", fontsize=8)
        ax_img.axis("off")

        ax_attn.imshow(img_np)
        ax_attn.imshow(attn_up, alpha=0.55, cmap="jet")
        ax_attn.set_title("Attention (last layer)", fontsize=8)
        ax_attn.axis("off")

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"epoch{epoch:03d}_attn.png")
    fig.savefig(save_path, dpi=120)
    plt.close(fig)

    if _wandb_on:
        wandb.log({f"attention/epoch_{epoch}": wandb.Image(save_path), "epoch": epoch})
    print(f"  [Attn] Saved: {save_path}")
    model.train()


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Training
# ═══════════════════════════════════════════════════════════════════════════════

CIFAR10_CLASSES  = ['airplane','automobile','bird','cat','deer',
                    'dog','frog','horse','ship','truck']
CIFAR100_CLASSES = [
    'apple','aquarium_fish','baby','bear','beaver','bed','bee','beetle','bicycle','bottle',
    'bowl','boy','bridge','bus','butterfly','camel','can','castle','caterpillar','cattle',
    'chair','chimpanzee','clock','cloud','cockroach','couch','crab','crocodile','cup',
    'dinosaur','dolphin','elephant','flatfish','forest','fox','girl','hamster','house',
    'kangaroo','keyboard','lamp','lawn_mower','leopard','lion','lizard','lobster','man',
    'maple_tree','motorcycle','mountain','mouse','mushroom','oak_tree','orange','orchid',
    'otter','palm_tree','pear','pickup_truck','pine_tree','plain','plate','poppy',
    'porcupine','possum','rabbit','raccoon','ray','road','rocket','rose','sea','seal',
    'shark','shrew','skunk','skyscraper','snail','snake','spider','squirrel','streetcar',
    'sunflower','sweet_pepper','table','tank','telephone','television','tiger','tractor',
    'train','trout','tulip','turtle','wardrobe','whale','willow_tree','wolf','woman','worm',
]
CALTECH101_CLASSES = [
    'Faces','Faces_easy','Leopards','Motorbikes','accordion','airplanes','anchor',
    'ant','barrel','bass','beaver','binocular','bonsai','brain','brontosaurus',
    'buddha','butterfly','camera','cannon','car_side','ceiling_fan','cellphone',
    'chair','chandelier','cougar_body','cougar_face','crab','crayfish','crocodile',
    'crocodile_head','cup','dalmatian','dollar_bill','dolphin','dragonfly',
    'electric_guitar','elephant','emu','euphonium','ewer','ferry','flamingo',
    'flamingo_head','garfield','gerenuk','gramophone','grand_piano','hawksbill',
    'headphone','hedgehog','helicopter','ibis','inline_skate','joshua_tree',
    'kangaroo','ketch','lamp','laptop','llama','lobster','lotus','mandolin',
    'mayfly','menorah','metronome','minaret','nautilus','octopus','okapi',
    'pagoda','panda','pigeon','pizza','platypus','pyramid','revolver','rhino',
    'rooster','saxophone','schooner','scissors','scorpion','sea_horse','snoopy',
    'soccer_ball','stapler','starfish','stegosaurus','stop_sign','strawberry',
    'sunflower','tick','trilobite','umbrella','watch','water_lilly','wheelchair',
    'wild_cat','windsor_chair','wrench','yin_yang',
]


def train(
    epochs:          int   = 100,
    batch_size:      int   = 128,
    lr:              float = 0.1,
    momentum:        float = 0.9,
    weight_decay:    float = 1e-4,
    label_smoothing: float = 0.1,
    debias_weight:   float = 0.1,
    temperature:     float = 0.5,
    aux_mode:        str   = "mse",  # "mse" = Q/K target MSE | "kl" = legacy KL on attention
    pretrained:      bool  = False,
    dataset:         str   = "c10",
    result_dir:      str   = "result_debiased",
    use_wandb:       bool  = False,
    wandb_project:   str   = "vit-debiased",
):
    image_size, patch_size = 224, 16
    num_heads, head_dim    = 6, 64      # ViT-Small: D=384, h=6, dh=64

    if dataset == "c100":
        num_classes, dataset_name = 100, "CIFAR-100"
        class_names = CIFAR100_CLASSES
    elif dataset == "tiny":
        num_classes, dataset_name = 200, "Tiny-ImageNet"
        class_names = [str(i) for i in range(200)]
    elif dataset == "caltech101":
        num_classes, dataset_name = 101, "Caltech-101"
        class_names = CALTECH101_CLASSES
    else:
        num_classes, dataset_name = 10, "CIFAR-10"
        class_names = CIFAR10_CLASSES

    use_debiaser = debias_weight > 0.0
    if not use_debiaser:
        mode_display = "Baseline BP"
    elif aux_mode == "mse":
        mode_display = f"BP + Debiased Q/K Targets (λ={debias_weight}, τ={temperature})"
    else:
        mode_display = f"BP + KL on Attention [legacy] (λ={debias_weight}, τ={temperature})"

    print(f"\n{'='*70}")
    print(f"  {mode_display}  |  {dataset_name}")
    print(f"  lr={lr}  momentum={momentum}  wd={weight_decay}  "
          f"label_smooth={label_smoothing}")
    print(f"{'='*70}\n")

    # ── W&B ──────────────────────────────────────────────────────────────────
    _wandb_on = use_wandb and WANDB_AVAILABLE
    if use_wandb and not WANDB_AVAILABLE:
        print("  [W&B] wandb not installed — skipping.")
    if _wandb_on:
        wandb.init(
            project=wandb_project,
            name=f"dw{debias_weight}_tau{temperature}_{epochs}ep",
            config={
                "mode": "debiased" if use_debiaser else "baseline",
                "epochs": epochs, "batch_size": batch_size,
                "lr": lr, "momentum": momentum, "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "debias_weight": debias_weight, "temperature": temperature,
                "pretrained": pretrained, "dataset": dataset_name,
            },
            reinit=True,
        )

    # ── Data ─────────────────────────────────────────────────────────────────
    if dataset == "caltech101":
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        train_tf = transforms.Compose([
            transforms.Resize(256), transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        test_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        full_data = datasets.Caltech101("./data", target_type="category",
                                        download=True, transform=None)
        n_total = len(full_data); n_train = int(0.8 * n_total)
        gen = torch.Generator().manual_seed(42)
        train_idx, test_idx = torch.utils.data.random_split(
            range(n_total), [n_train, n_total - n_train], generator=gen)

        class _CalSubset(torch.utils.data.Dataset):
            def __init__(self, base, indices, tf):
                self.base = base; self.indices = list(indices); self.tf = tf
            def __len__(self): return len(self.indices)
            def __getitem__(self, i):
                img, lbl = self.base[self.indices[i]]
                if img.mode != "RGB": img = img.convert("RGB")
                return (self.tf(img) if self.tf else img), lbl

        train_data  = _CalSubset(full_data, train_idx, train_tf)
        test_data   = _CalSubset(full_data, test_idx,  test_tf)
    elif dataset == "tiny":
        if not HF_AVAILABLE:
            raise ImportError("pip install datasets")
        train_tf = transforms.Compose([
            transforms.Resize(256), transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(),
            transforms.Normalize((0.4802,0.4481,0.3975),(0.2302,0.2265,0.2262)),
        ])
        test_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.4802,0.4481,0.3975),(0.2302,0.2265,0.2262)),
        ])
        hf_ds      = hf_load_dataset("zh-plus/tiny-imagenet")
        train_data = HFDatasetWrapper(hf_ds["train"], transform=train_tf)
        test_data  = HFDatasetWrapper(hf_ds["valid"], transform=test_tf)
    else:
        mean, std = (0.5,)*3, (0.5,)*3
        train_tf = transforms.Compose([
            transforms.Resize(256), transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        test_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        DatasetClass = datasets.CIFAR100 if dataset == "c100" else datasets.CIFAR10
        train_data = DatasetClass("./data", train=True,  download=True, transform=train_tf)
        test_data  = DatasetClass("./data", train=False, download=True, transform=test_tf)

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = torch.utils.data.DataLoader(
        test_data,  batch_size=batch_size, shuffle=False, num_workers=2)

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = ViT_Debiased(num_classes=num_classes, pretrained=pretrained).to(device)
    debiaser = AttentionDebiaser(num_heads=num_heads, head_dim=head_dim,
                                 temperature=temperature)
    num_layers = len(model.vit.encoder.layer)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    if use_debiaser:
        print(f"  {debiaser}")

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    trainable_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable_list, lr=lr,
                                momentum=momentum, weight_decay=weight_decay)
    base_lrs      = [g["lr"] for g in optimizer.param_groups]
    warmup_epochs = 5
    warmup_factor = 0.25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 1e-2)

    # ── Histories ─────────────────────────────────────────────────────────────
    train_loss_hist, train_acc_hist = [], []
    test_loss_hist,  test_acc_hist  = [], []
    debias_loss_hist                = []
    best_acc, best_epoch            = 0.0, -1
    best_train_loss = best_train_acc = best_test_loss = 0.0
    layer_stat_rows = []

    os.makedirs(result_dir, exist_ok=True)
    csv_path = os.path.join(result_dir, "metrics_debiased.csv")
    with open(csv_path, "w", newline="") as f:
        csv.writer(f).writerow([
            "epoch", "train_loss", "train_acc", "test_loss", "test_acc",
            "debias_loss_avg", "w_norm_avg", "w_norm_max", "svmax_avg", "svmax_max",
        ])

    t0 = time.time()

    # Fixed viz images for attention heatmaps (one per class, up to 10)
    _viz_images, _viz_targets, _seen = [], [], set()
    for _img, _lbl in test_data:
        if _lbl not in _seen:
            _viz_images.append(_img)
            _viz_targets.append(torch.tensor(_lbl))
            _seen.add(_lbl)
        if len(_seen) == min(10, num_classes):
            break
    viz_images  = torch.stack(_viz_images)
    viz_targets = torch.stack(_viz_targets)

    for epoch in range(epochs):
        model.train()
        total_loss, total_debias, correct, total = 0.0, 0.0, 0, 0

        for batch_idx, (data, target) in enumerate(train_loader):
            # Warmup
            factor = warmup_factor if epoch < warmup_epochs else 1.0
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * factor

            data, target = data.to(device), target.to(device)

            # ── Forward ───────────────────────────────────────────────────
            logits = model(data)

            ce_loss = criterion(logits, target)

            # ── Auxiliary debiasing loss ───────────────────────────────────
            aux_loss = torch.tensor(0.0, device=device)
            if use_debiaser:
                nh = model.vit.config.num_attention_heads
                active_layers = 0
                for li in range(num_layers):
                    Q_act = model.layer_Q[li]   # (B, N, D) — has grad
                    K_act = model.layer_K[li]   # (B, N, D) — has grad
                    if Q_act is None or K_act is None:
                        continue
                    B, N, D = Q_act.shape
                    dh = D // nh
                    active_layers += 1

                    if aux_mode == "mse":
                        # Main BP analogue: regress toward detached Q/K targets
                        # built by AttentionDebiaser from the current attention.
                        with torch.no_grad():
                            Q_d = Q_act.detach().reshape(B, N, nh, dh).permute(0, 2, 1, 3)
                            K_d = K_act.detach().reshape(B, N, nh, dh).permute(0, 2, 1, 3)
                            A_det = F.softmax((Q_d @ K_d.transpose(-2, -1)) / (dh ** 0.5), dim=-1)
                            Q_tgt, K_tgt, _ = debiaser.compute_targets(
                                attn_probs = A_det,
                                Q          = Q_act.detach(),
                                K          = K_act.detach(),
                                t_hidden   = Q_act.detach(),  # V target unused in BP
                            )
                        aux_loss = aux_loss + F.mse_loss(Q_act, Q_tgt) \
                                            + F.mse_loss(K_act, K_tgt)
                    else:
                        # Legacy ablation: regularise attention probabilities directly.
                        Q_ = Q_act.reshape(B, N, nh, dh).permute(0, 2, 1, 3)
                        K_ = K_act.reshape(B, N, nh, dh).permute(0, 2, 1, 3)
                        A  = F.softmax((Q_ @ K_.transpose(-2, -1)) / (dh ** 0.5), dim=-1)
                        A_sharp = debiaser.sharpen(A.detach())
                        aux_loss = aux_loss + F.kl_div(
                            A.clamp(min=1e-8).log(), A_sharp, reduction="batchmean"
                        )

                if active_layers > 0:
                    aux_loss = aux_loss / active_layers

            loss = ce_loss + debias_weight * aux_loss

            # ── Backward ──────────────────────────────────────────────────
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0)
            optimizer.step()

            total_loss   += loss.item()
            total_debias += aux_loss.item()
            pred          = logits.argmax(dim=1)
            correct      += pred.eq(target).sum().item()
            total        += target.size(0)

            if batch_idx % 20 == 0:
                print(f"  Epoch {epoch} [{batch_idx}/{len(train_loader)}] "
                      f"Loss: {loss.item():.4f}  "
                      f"(CE={ce_loss.item():.4f}, aux={aux_loss.item():.5f})  "
                      f"Acc: {100.*correct/max(1,total):.2f}%")
                if _wandb_on:
                    wandb.log({
                        "batch/loss":       loss.item(),
                        "batch/ce_loss":    ce_loss.item(),
                        "batch/aux_loss":   aux_loss.item(),
                        "batch/train_acc":  100. * correct / max(1, total),
                        "batch/lr":         optimizer.param_groups[0]["lr"],
                    })

        scheduler.step()

        # ── Evaluate ──────────────────────────────────────────────────────
        model.eval()
        test_correct, test_loss_sum = 0, 0.0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                out           = model(data)
                test_loss_sum += criterion(out, target).item()
                test_correct  += out.argmax(dim=1).eq(target).sum().item()

        train_acc      = 100. * correct / max(1, total)
        test_acc       = 100. * test_correct / len(test_data)
        avg_train_loss = total_loss   / len(train_loader)
        avg_debias     = total_debias / len(train_loader)
        avg_test_loss  = test_loss_sum / len(test_loader)

        train_loss_hist.append(avg_train_loss)
        train_acc_hist.append(train_acc)
        test_loss_hist.append(avg_test_loss)
        test_acc_hist.append(test_acc)
        debias_loss_hist.append(avg_debias)

        # ── Layer weight stats ─────────────────────────────────────────────
        layer_stat = {"epoch": epoch}
        w_norms, svmaxs = [], []
        for li in range(num_layers):
            attn = model.vit.encoder.layer[li].attention.attention
            for tag, mod in [("q", attn.query), ("k", attn.key), ("v", attn.value)]:
                W  = mod.weight.data.float()
                wn = W.norm().item()
                sv = torch.linalg.svdvals(W)[0].item()
                layer_stat[f"L{li:02d}_{tag}_norm"]  = wn
                layer_stat[f"L{li:02d}_{tag}_std"]   = W.std().item()
                layer_stat[f"L{li:02d}_{tag}_svmax"] = sv
                w_norms.append(wn); svmaxs.append(sv)
        layer_stat_rows.append(layer_stat)

        w_norm_avg = float(np.mean(w_norms)); w_norm_max = float(np.max(w_norms))
        svmax_avg  = float(np.mean(svmaxs));  svmax_max  = float(np.max(svmaxs))

        print(f"  Epoch {epoch:3d} | Train {train_acc:.2f}% | Test {test_acc:.2f}% | "
              f"Loss {avg_train_loss:.4f} | DebLoss {avg_debias:.5f}")

        if _wandb_on:
            wandb.log({
                "epoch":              epoch,
                "train/loss":         avg_train_loss,
                "train/acc":          train_acc,
                "test/loss":          avg_test_loss,
                "test/acc":           test_acc,
                "train/debias_loss":  avg_debias,
                "lr":                 optimizer.param_groups[0]["lr"],
            })

        if epoch % 50 == 0 or epoch == epochs - 1:
            plot_weight_snapshot(model, epoch,
                                 out_dir=os.path.join(result_dir, "weight_figs"))
            visualize_attention(model, viz_images, viz_targets, epoch,
                                _wandb_on, class_names, mode_display,
                                image_size=image_size, patch_size=patch_size,
                                save_dir=os.path.join(result_dir, "attn"))

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, avg_train_loss, train_acc, avg_test_loss, test_acc,
                avg_debias, w_norm_avg, w_norm_max, svmax_avg, svmax_max,
            ])

        if test_acc > best_acc:
            best_acc        = test_acc
            best_epoch      = epoch
            best_train_acc  = train_acc
            best_train_loss = avg_train_loss
            best_test_loss  = avg_test_loss
            torch.save(model.state_dict(),
                       os.path.join(result_dir, "best_model_debiased.pt"))

    elapsed = time.time() - t0

    # ── Log ──────────────────────────────────────────────────────────────────
    log_path = os.path.join(result_dir, "log_debiased.txt")
    with open(log_path, "w") as lf:
        lf.write("=" * 70 + "\n")
        lf.write(f"  {mode_display} — Training Log\n")
        lf.write("=" * 70 + "\n\n")
        lf.write("[Model]\n")
        lf.write(f"  Architecture:     ViT-Small ({VIT_SMALL_HF}, pretrained={pretrained})\n")
        lf.write(f"  Image/Patch:      {image_size}x{image_size} / {patch_size}x{patch_size}\n")
        lf.write(f"  Hidden/Heads:     384 / {num_heads}\n")
        lf.write(f"  Layers:           {num_layers}\n")
        lf.write(f"  Total params:     {total_params:,}\n")
        lf.write(f"  Trainable params: {trainable_params:,}\n\n")
        lf.write("[Method]\n")
        lf.write(f"  Optimizer:        SGD lr={lr}, momentum={momentum}, wd={weight_decay}\n")
        lf.write(f"  Loss:             CE(label_smooth={label_smoothing})")
        if use_debiaser:
            if aux_mode == "mse":
                lf.write(f" + {debias_weight} * mean_all_layers(MSE(Q,Q*) + MSE(K,K*))\n")
            else:
                lf.write(f" + {debias_weight} * mean_all_layers(KL(A || sharpen(A))) [legacy]\n")
            lf.write(f"  AttentionDebiaser temperature: {temperature}\n")
            lf.write(f"  Aux mode:         {aux_mode}\n")
            lf.write(f"  Aux layers:       all encoder attention blocks\n")
        else:
            lf.write(" (no debiasing)\n")
        lf.write(f"  Scheduler:        CosineAnnealingLR(T_max={epochs}, "
                 f"eta_min={lr*1e-2})\n")
        lf.write(f"  Warmup:           {warmup_epochs} epoch(s), factor={warmup_factor}\n")
        lf.write(f"  Grad clip:        max_norm=1.0\n\n")
        lf.write("[Results]\n")
        lf.write(f"  Epochs:           {epochs}\n")
        lf.write(f"  Best epoch:       {best_epoch}\n")
        lf.write(f"  Best test acc:    {best_acc:.2f}%\n")
        lf.write(f"  Best test loss:   {best_test_loss:.6f}\n")
        lf.write(f"  Train acc@best:   {best_train_acc:.2f}%\n")
        lf.write(f"  Train loss@best:  {best_train_loss:.6f}\n")
        lf.write(f"  Training time:    {elapsed:.1f}s\n")
        lf.write("=" * 70 + "\n")
    print(f"  Log saved to {log_path}")

    plot_curves(train_loss_hist, train_acc_hist, test_loss_hist, test_acc_hist,
                best_epoch, best_acc, result_dir, dataset_name, mode_display)

    if layer_stat_rows:
        import pandas as pd
        df_ls    = pd.DataFrame(layer_stat_rows)
        figs_dir = os.path.join(result_dir, "weight_figs_debiased")
        os.makedirs(figs_dir, exist_ok=True)
        run_label = (os.path.basename(result_dir) or "run") + "_debiased"
        plot_layer_heatmaps(df_ls, run_label, figs_dir)
        plot_qkv_vs_fc2(df_ls, run_label, figs_dir)
        for lt in ["q", "k", "v"]:
            for mt in ["norm", "svmax"]:
                plot_per_layer_lines(df_ls, run_label, lt, mt, figs_dir)
        df_ls.to_csv(os.path.join(result_dir, "layer_stats_debiased.csv"), index=False)
        print(f"  Weight figures saved to {figs_dir}")

    if _wandb_on:
        wandb.finish()

    print(f"\n  Done! Best acc: {best_acc:.2f}% @ epoch {best_epoch} | "
          f"Time: {elapsed:.1f}s")
    return best_acc


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ViT-Small BP training with optional AttentionDebiaser auxiliary loss")
    parser.add_argument("--epochs",          type=int,   default=200)
    parser.add_argument("--batch_size",      type=int,   default=256)
    parser.add_argument("--lr",              type=float, default=0.1)
    parser.add_argument("--momentum",        type=float, default=0.9)
    parser.add_argument("--weight_decay",    type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--debias_weight",   type=float, default=0.1,
                        help="λ: weight of the Q/K debiasing loss (0 = disabled)")
    parser.add_argument("--temperature",     type=float, default=0.5,
                        help="Attention sharpening temperature τ "
                             "(τ<1 sharper, τ=1 no change, τ>1 softer)")
    parser.add_argument("--aux_mode",        type=str,   default="mse",
                        choices=["kl", "mse"],
                        help="Auxiliary loss type: 'mse' = debiased Q/K target regression "
                             "(default), 'kl' = legacy KL on attention")
    parser.add_argument("--pretrained",      action="store_true")
    parser.add_argument("--wandb",           action="store_true")
    parser.add_argument("--wandb_project",   type=str, default="vit-debiased")
    parser.add_argument("--out_dir",         type=str, default=None)
    ds_group = parser.add_mutually_exclusive_group()
    ds_group.add_argument("--c10",        action="store_true")
    ds_group.add_argument("--c100",       action="store_true")
    ds_group.add_argument("--tiny",       action="store_true")
    ds_group.add_argument("--caltech101", action="store_true")
    args = parser.parse_args()

    if args.c100:         ds, rd = "c100",      "result_debiased_c100"
    elif args.tiny:       ds, rd = "tiny",      "result_debiased_tiny"
    elif args.caltech101: ds, rd = "caltech101", "result_debiased_caltech101"
    else:                 ds, rd = "c10",       "result_debiased"

    if args.out_dir:
        rd = args.out_dir

    os.makedirs(rd, exist_ok=True)
    train(
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        debias_weight=args.debias_weight, temperature=args.temperature,
        aux_mode=args.aux_mode,
        pretrained=args.pretrained,
        dataset=ds, result_dir=rd,
        use_wandb=args.wandb, wandb_project=args.wandb_project,
    )
    print("\nAll done!")
