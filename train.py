import argparse
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from models.efficientvit import EfficientViT
from data.datasets import get_dataloaders
from utils.utils import save_checkpoint, validate
import yaml
from tqdm import tqdm


def train(cfg):
    device = torch.device('cuda' if torch.cuda.is_available()
                          and cfg['device'] == 'cuda' else 'cpu')
    train_loader, val_loader, num_classes = get_dataloaders(
        dataset=cfg['dataset'], root=cfg['data_root'], img_size=cfg['img_size'], batch_size=cfg['batch_size'], num_workers=cfg['num_workers'])
    model = EfficientViT(img_size=cfg['img_size'], num_classes=num_classes, embed_dim=int(
        128*cfg.get('width_mult', 1.0))).to(device)
    opt = optim.SGD(model.parameters(
    ), lr=cfg['lr'], momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    best_acc = 0.0
    for epoch in range(1, cfg['epochs']+1):
        model.train()
        loop = tqdm(train_loader, desc=f'Epoch {epoch}')
        for imgs, labels in loop:
            imgs = imgs.to(device)
            labels = labels.to(device)
            logits = model(imgs)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loop.set_postfix(loss=loss.item())
        sched.step()
        acc = validate(model, val_loader, device)
        print(f'Val Acc: {acc:.4f}')

        if acc > best_acc:
            best_acc = acc
