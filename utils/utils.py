import torch
import os
from tqdm import tqdm


def save_checkpoint(state, save_dir, name='checkpoint.pth'):
    os.makedirs(save_dir, exist_ok=True)
    torch.save(state, os.path.join(save_dir, name))


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total = 0
    correct = 0

    for imgs, labels in tqdm(loader, desc='Val'):
        imgs = imgs.to(device)
        labels = labels.to(device)
        logits = model(imgs)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
        return correct/total
