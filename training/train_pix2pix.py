import glob
import os
import random
import sys
import time
import cv2
import lpips
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

sys.path.insert(0, os.getcwd())
from backend.worker.pipeline.doodle import Pix2PixGenerator


# ---------------------------------------------------------------------------
# 1. PatchGAN 70x70 Discriminator (InstanceNorm2d for batch-1 parity)
# ---------------------------------------------------------------------------
class PatchGANDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 6):
        super().__init__()

        def block(in_c: int, out_c: int, norm: bool = True, stride: int = 2) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=not norm)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c, affine=True))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, 64, norm=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512, stride=1),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),
        )

    def forward(self, sketch: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat((sketch, target), dim=1))


# ---------------------------------------------------------------------------
# 2. Paired Sketch -> Cartoon Dataset (Uses real images OR auto-generates)
# ---------------------------------------------------------------------------
def extract_sketch(rgb: np.ndarray) -> np.ndarray:
    """Converts a colored cartoon into a clean hand-drawn style ink sketch."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    sketch_gray = 255 - edges
    sketch_gray = cv2.GaussianBlur(sketch_gray, (3, 3), 0)
    return cv2.cvtColor(sketch_gray, cv2.COLOR_GRAY2RGB)


def generate_synthetic_cartoon_dataset(out_dir: str, count: int = 320, size: int = 256) -> None:
    """Generates colorful cartoon characters & comic scenes when no external dataset is present."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(42)
    palettes = [
        ((135, 206, 250), (255, 224, 189), (255, 99, 71), (45, 55, 72)),
        ((254, 240, 138), (241, 194, 125), (59, 130, 246), (30, 41, 59)),
        ((167, 243, 208), (224, 172, 105), (236, 72, 153), (17, 24, 39)),
        ((253, 186, 116), (255, 219, 172), (139, 92, 246), (39, 39, 42)),
    ]

    for i in range(count):
        bg_col, skin_col, shirt_col, hair_col = rng.choice(palettes)
        img = np.full((size, size, 3), bg_col, dtype=np.uint8)

        # Background comic rays or sun
        if i % 2 == 0:
            sun_x, sun_y = rng.randint(35, 220), rng.randint(35, 85)
            cv2.circle(img, (sun_x, sun_y), rng.randint(20, 34), (255, 230, 50), -1)
            cv2.circle(img, (sun_x, sun_y), rng.randint(20, 34), (20, 20, 20), 2)
        else:
            cv2.rectangle(img, (0, 190), (size, size), (110, 210, 130), -1)
            cv2.line(img, (0, 190), (size, 190), (20, 20, 20), 3)

        cx = rng.randint(105, 150)
        cy = rng.randint(115, 145)
        r = rng.randint(44, 58)

        # Torso / shirt
        cv2.ellipse(img, (cx, cy + r + 42), (int(r * 1.15), 55), 0, 180, 360, shirt_col, -1)
        cv2.ellipse(img, (cx, cy + r + 42), (int(r * 1.15), 55), 0, 180, 360, (20, 20, 20), 3)

        # Hair dome
        cv2.circle(img, (cx, cy - 10), r + 6, hair_col, -1)
        cv2.circle(img, (cx, cy - 10), r + 6, (20, 20, 20), 3)

        # Face circle
        cv2.circle(img, (cx, cy), r, skin_col, -1)
        cv2.circle(img, (cx, cy), r, (20, 20, 20), 3)

        # Eyes + optional glasses
        eye_dx = int(r * 0.36)
        eye_y = cy - int(r * 0.12)
        cv2.circle(img, (cx - eye_dx, eye_y), 7, (255, 255, 255), -1)
        cv2.circle(img, (cx + eye_dx, eye_y), 7, (255, 255, 255), -1)
        cv2.circle(img, (cx - eye_dx, eye_y), 4, (20, 20, 20), -1)
        cv2.circle(img, (cx + eye_dx, eye_y), 4, (20, 20, 20), -1)
        if i % 3 == 0:
            cv2.rectangle(img, (cx - eye_dx - 11, eye_y - 9), (cx - eye_dx + 11, eye_y + 9), (20, 20, 20), 2)
            cv2.rectangle(img, (cx + eye_dx - 11, eye_y - 9), (cx + eye_dx + 11, eye_y + 9), (20, 20, 20), 2)
            cv2.line(img, (cx - eye_dx + 11, eye_y), (cx + eye_dx - 11, eye_y), (20, 20, 20), 2)

        # Smile
        cv2.ellipse(img, (cx, cy + int(r * 0.2)), (int(r * 0.38), int(r * 0.22)), 0, 10, 170, (200, 45, 65), 3)

        # Save RGB as BGR PNG
        cv2.imwrite(os.path.join(out_dir, f"cartoon_{i:04d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


class PairedSketchCartoonDataset(Dataset):
    def __init__(self, image_dir: str, size: int = 256):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.webp")
        self.paths: list[str] = []
        for ext in exts:
            self.paths.extend(sorted(glob.glob(os.path.join(image_dir, ext))))
        if not self.paths:
            print(f"[DATA] No images in {image_dir} — generating 320 paired cartoon illustrations...")
            generate_synthetic_cartoon_dataset(image_dir, count=320, size=size)
            self.paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        bgr = cv2.imread(self.paths[idx])
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        if random.random() < 0.5:
            rgb = cv2.flip(rgb, 1)
        sketch = extract_sketch(rgb)

        sketch_t = torch.from_numpy(sketch).permute(2, 0, 1).float() / 127.5 - 1.0
        target_t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        return sketch_t, target_t


# ---------------------------------------------------------------------------
# 3 BatchNorm2d vs. InstanceNorm2d Parity Proof
# ---------------------------------------------------------------------------
def run_norm_parity_proof(device: torch.device) -> None:
    print("\nBatchNorm2d vs. InstanceNorm2d (batch_size=1 drift):")
    torch.manual_seed(0)
    x = torch.randn(1, 64, 64, 64, device=device)
    bn = nn.BatchNorm2d(64).to(device)
    ins = nn.InstanceNorm2d(64, affine=True).to(device)

    # Simulate batch statistics accumulated during training
    for _ in range(10):
        _ = bn(torch.randn(8, 64, 64, 64, device=device) * 3.0 + 1.5)

    bn.eval()
    bn_eval = bn(x)
    bn.train()
    # BatchNorm cannot compute unbiased variance cleanly for batch=1; eval vs train diverges sharply
    with torch.no_grad():
        bn_batch2 = bn(torch.cat([x, torch.randn_like(x) * 2.0], dim=0))[0:1]
    bn_drift = (bn_eval - bn_batch2).abs().max().item()

    ins.eval()
    ins_eval = ins(x)
    ins.train()
    ins_train = ins(x)
    ins_drift = (ins_eval - ins_train).abs().max().item()

    print(f"  BatchNorm2d    max train/eval drift : {bn_drift:.6f}  (causes ONNX batch-1 flicker)")
    print(f"  InstanceNorm2d max train/eval drift : {ins_drift:.6f}  (exact parity for ONNX export)")


# ---------------------------------------------------------------------------
# 4 SGD vs. Adam Convergence Comparison
# ---------------------------------------------------------------------------
def run_sgd_vs_adam_ablation(loader: DataLoader, device: torch.device, epochs: int = 5) -> None:
    print("\nOptimizer comparison: SGD (Momentum) vs. Adam:")
    l1 = nn.L1Loss()

    for opt_name in ("sgd", "adam"):
        torch.manual_seed(42)
        gen = Pix2PixGenerator().to(device)
        if opt_name == "sgd":
            opt = torch.optim.SGD(gen.parameters(), lr=0.02, momentum=0.9)
        else:
            opt = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))

        writer = SummaryWriter(log_dir=f"runs/opt_{opt_name}")
        final_loss = 0.0
        for ep in range(1, epochs + 1):
            gen.train()
            ep_loss = 0.0
            for sketch, target in loader:
                sketch, target = sketch.to(device), target.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    pred = gen(sketch)
                    loss = l1(pred, target)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
            final_loss = ep_loss / len(loader)
            writer.add_scalar("Optimizer/L1_Loss", final_loss, ep)
        writer.close()
        print(f"  {opt_name.upper():4s} after {epochs} epochs -> L1 Loss: {final_loss:.4f}")


# ---------------------------------------------------------------------------
# 5. Full Pix2Pix Scratch Training Loop (TensorBoard + LPIPS + Checkpoint)
# ---------------------------------------------------------------------------
def train_pix2pix(epochs: int = 25, batch_size: int = 16, lr: float = 2e-4) -> None:
    os.makedirs("weights", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Training Pix2Pix Doodle Studio on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    dataset = PairedSketchCartoonDataset("datasets/cartoons", size=256)
    val_size = max(16, int(len(dataset) * 0.1))
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [len(dataset) - val_size, val_size], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    # Norm and optimizer checks
    run_norm_parity_proof(device)
    run_sgd_vs_adam_ablation(train_loader, device, epochs=5)

    # Main Pix2Pix Training
    print(f"\n=== [Main Training] Pix2Pix U-Net + PatchGAN ({epochs} epochs) ===")
    gen = Pix2PixGenerator().to(device)
    disc = PatchGANDiscriminator().to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    writer = SummaryWriter(log_dir="runs/pix2pix_main")
    try:
        writer.add_graph(gen, torch.randn(1, 3, 256, 256, device=device))
    except Exception as exc:
        print(f"  [Note] Skipped TorchScript graph log: {exc}")

    fixed_sketch, fixed_target = next(iter(val_loader))
    fixed_sketch, fixed_target = fixed_sketch[:4].to(device), fixed_target[:4].to(device)

    best_val_l1 = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        gen.train()
        disc.train()
        g_losses, d_losses, l1_losses = [], [], []

        for sketch, target in train_loader:
            sketch, target = sketch.to(device), target.to(device)

            # --- Train Discriminator ---
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                fake = gen(sketch)
                pred_real = disc(sketch, target)
                pred_fake = disc(sketch, fake.detach())
                loss_d = 0.5 * (
                    bce(pred_real, torch.ones_like(pred_real))
                    + bce(pred_fake, torch.zeros_like(pred_fake))
                )
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            # --- Train Generator (Adversarial + 100 * L1) ---
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred_fake_for_g = disc(sketch, fake)
                loss_gan = bce(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
                loss_l1 = l1(fake, target)
                loss_g = loss_gan + 100.0 * loss_l1
            scaler.scale(loss_g).backward()
            scaler.step(opt_g)
            scaler.update()

            g_losses.append(loss_g.item())
            d_losses.append(loss_d.item())
            l1_losses.append(loss_l1.item())

        # Validation pass
        gen.eval()
        with torch.inference_mode():
            val_preds = gen(fixed_sketch)
            val_l1 = l1(val_preds, fixed_target).item()

        writer.add_scalar("Loss/Generator_Total", float(np.mean(g_losses)), epoch)
        writer.add_scalar("Loss/Discriminator", float(np.mean(d_losses)), epoch)
        writer.add_scalar("Loss/Train_L1", float(np.mean(l1_losses)), epoch)
        writer.add_scalar("Loss/Val_L1", val_l1, epoch)

        if epoch in (1, 5, 10, 15, 20, epochs):
            # Build comparison triptych: Sketch | Generated | Ground Truth
            grid = make_grid(
                torch.cat([fixed_sketch, val_preds, fixed_target], dim=0),
                nrow=4,
                normalize=True,
                value_range=(-1, 1),
            )
            writer.add_image("Samples/Sketch_Pred_Target", grid, epoch)
            grid_np = (grid.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            cv2.imwrite("outputs/pix2pix_progress.png", cv2.cvtColor(grid_np, cv2.COLOR_RGB2BGR))

        if val_l1 < best_val_l1:
            best_val_l1 = val_l1
            torch.save(gen.state_dict(), "weights/pix2pix_doodle.pth")

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | D: {np.mean(d_losses):.3f} | "
                f"G: {np.mean(g_losses):.3f} | Val L1: {val_l1:.4f}"
            )

    # Final Perceptual LPIPS Evaluation
    lpips_fn = lpips.LPIPS(net="alex").to(device)
    gen.load_state_dict(torch.load("weights/pix2pix_doodle.pth", map_location=device, weights_only=True))
    gen.eval()
    with torch.inference_mode():
        final_lpips = lpips_fn(gen(fixed_sketch), fixed_target).mean().item()
    writer.add_scalar("Metrics/Final_Val_LPIPS", final_lpips, epochs)
    writer.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n[DONE] Saved weights/pix2pix_doodle.pth in {elapsed:.1f}s | Best Val L1: {best_val_l1:.4f} | Val LPIPS: {final_lpips:.4f}")
    print("       Visual grid saved to outputs/pix2pix_progress.png")
    print("       Launch TensorBoard: tensorboard --logdir runs")


if __name__ == "__main__":
    train_pix2pix(epochs=25, batch_size=16)