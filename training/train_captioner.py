import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

CAPTION_BANK = [
    (0, "main character energy unlocked today !"),
    (0, "when the sunlight hits just right !"),
    (0, "smiling like a saturday morning cartoon !"),
    (0, "freshly toonified and ready to roll !"),
    (0, "good vibes only in hd comic style !"),
    (1, "lost inside an anime sunset dream !"),
    (1, "neon skies and midnight anime vibes !"),
    (1, "cinematic frame straight out of shinkai !"),
    (1, "cool shades calm mind anime edition !"),
    (1, "dramatic lighting makes every frame epic !"),
    (2, "boom pow straight from a comic book !"),
    (2, "superhero origin story starts right here !"),
    (2, "when the code compiles on try one !"),
    (2, "unstoppable comic burst energy activated !"),
    (2, "plot twist everybody turned into cartoons !"),
    (3, "squad goals in full ghibli style !"),
    (3, "best friends forever animated edition !"),
    (3, "team photo upgraded to comic legend !"),
    (3, "all smiles across the whole crew !"),
    (3, "weekend memories painted in bold ink !"),
    (4, "from rough doodle to colorful masterpiece !"),
    (4, "hand drawn sketch brought to life !"),
    (4, "pure imagination turned into bright art !"),
    (4, "pixel by pixel magic from sketch !"),
    (4, "doodle studio strikes with vibrant color !"),
]


class ComicCaptionDecoder(nn.Module):
    """Visual-conditioned LSTM or GRU sequence decoder for comic captions."""

    def __init__(
        self,
        vocab_size: int,
        vis_dim: int = 16,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        rnn_type: str = "gru",
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, hidden_dim), nn.Tanh())
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        elif self.rnn_type == "gru":
            self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        else:
            raise ValueError("rnn_type must be 'lstm' or 'gru'")
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, vis_feat: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        h0 = self.vis_proj(vis_feat).unsqueeze(0)
        emb = self.embedding(tokens)
        if self.rnn_type == "lstm":
            c0 = torch.zeros_like(h0)
            out, _ = self.rnn(emb, (h0, c0))
        else:
            out, _ = self.rnn(emb, h0)
        return self.fc(out)


def build_vocab(pairs: list[tuple[int, str]]) -> dict[str, int]:
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for _, text in pairs:
        for word in text.split():
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def make_cluster_feature(cluster_id: int, vis_dim: int = 16, noise: float = 0.08) -> torch.Tensor:
    torch.manual_seed(100 + cluster_id)
    base = torch.zeros(vis_dim)
    base[cluster_id * 3 : cluster_id * 3 + 3] = 1.0
    return base + torch.randn(vis_dim) * noise


def main() -> None:
    os.makedirs("weights", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = build_vocab(CAPTION_BANK)
    inv_vocab = {idx: tok for tok, idx in vocab.items()}

    with open("weights/caption_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)

    max_len = max(len(t.split()) + 2 for _, t in CAPTION_BANK)
    vis_list, inp_list, tgt_list = [], [], []
    for _ in range(12):
        for cid, text in CAPTION_BANK:
            ids = [vocab["<bos>"]] + [vocab[w] for w in text.split()] + [vocab["<eos>"]]
            padded = ids + [0] * (max_len - len(ids))
            vis_list.append(make_cluster_feature(cid, noise=0.12))
            inp_list.append(padded[:-1])
            tgt_list.append(padded[1:])

    vis_t = torch.stack(vis_list).to(device)
    inp_t = torch.tensor(inp_list, dtype=torch.long, device=device)
    tgt_t = torch.tensor(tgt_list, dtype=torch.long, device=device)

    results = {}
    for rnn_type in ("lstm", "gru"):
        torch.manual_seed(42)
        model = ComicCaptionDecoder(vocab_size=len(vocab), rnn_type=rnn_type).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        criterion = nn.CrossEntropyLoss(ignore_index=0)
        writer = SummaryWriter(log_dir=f"runs/captioner_{rnn_type}")

        t0 = time.perf_counter()
        final_loss = 0.0
        for epoch in range(1, 121):
            model.train()
            opt.zero_grad(set_to_none=True)
            logits = model(vis_t, inp_t)
            loss = criterion(logits.reshape(-1, len(vocab)), tgt_t.reshape(-1))
            loss.backward()
            opt.step()
            final_loss = loss.item()
            writer.add_scalar("Captioner/CrossEntropyLoss", final_loss, epoch)
        train_sec = time.perf_counter() - t0
        writer.close()

        model.eval()
        test_vis = make_cluster_feature(2, noise=0.0).unsqueeze(0).to(device)
        t_inf = time.perf_counter()
        with torch.inference_mode():
            for _ in range(50):
                tok = torch.tensor([[vocab["<bos>"]]], device=device)
                words = []
                for _ in range(12):
                    step_logits = model(test_vis, tok)[:, -1, :]
                    nxt = int(step_logits.argmax(dim=-1).item())
                    if nxt == vocab["<eos>"]:
                        break
                    words.append(inv_vocab.get(nxt, ""))
                    tok = torch.cat([tok, torch.tensor([[nxt]], device=device)], dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_ms = (time.perf_counter() - t_inf) * 1000 / 50

        save_path = f"weights/captioner_{rnn_type}.pth"
        torch.save(model.state_dict(), save_path)
        params = sum(p.numel() for p in model.parameters())
        results[rnn_type] = (params, final_loss, train_sec, inf_ms, " ".join(words).upper())

    print("\nLSTM vs. GRU captioner benchmark:")
    for name, (params, loss, t_sec, inf_ms, sample) in results.items():
        print(
            f"  {name.upper():4s} | Params: {params:6d} | Loss: {loss:.4f} | "
            f"Train: {t_sec:.2f}s | Infer: {inf_ms:.2f} ms | Sample: \"{sample}\""
        )


if __name__ == "__main__":
    main()