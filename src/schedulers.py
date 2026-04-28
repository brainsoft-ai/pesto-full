import math

from torch.optim.lr_scheduler import ReduceLROnPlateau, _LRScheduler


class WarmupReduceLROnPlateau(ReduceLROnPlateau):
    """Linear warmup followed by ReduceLROnPlateau."""

    def __init__(self, optimizer, warmup_epochs=5, factor=0.5, patience=5, min_lr=1e-7):
        super().__init__(optimizer, mode='min', factor=factor, patience=patience, min_lr=min_lr)
        self.warmup_epochs = warmup_epochs
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self._warmup_epoch = 0

        if warmup_epochs > 0:
            for pg in optimizer.param_groups:
                pg['lr'] = pg['lr'] / warmup_epochs

    def step(self, metrics=None):
        self._warmup_epoch += 1
        if self._warmup_epoch <= self.warmup_epochs:
            scale = self._warmup_epoch / self.warmup_epochs
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg['lr'] = base_lr * scale
            self._last_lr = [pg['lr'] for pg in self.optimizer.param_groups]
        else:
            super().step(metrics)

    def get_last_lr(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]


class WarmupCosineAnnealingLR(_LRScheduler):
    """Linear warmup followed by cosine annealing.

    LR schedule:
      - Epochs [0, warmup_epochs): linear from max_lr/warmup_epochs to max_lr
      - Epochs [warmup_epochs, T_max): cosine decay from max_lr to min_lr
    """

    def __init__(self, optimizer, T_max, warmup_epochs=25, min_lr=0., last_epoch=-1):
        self.T_max = T_max
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        epoch = self.last_epoch
        if epoch < self.warmup_epochs:
            # linear warmup
            scale = (epoch + 1) / self.warmup_epochs
            return [base_lr * scale for base_lr in self.base_lrs]
        else:
            # cosine annealing
            progress = (epoch - self.warmup_epochs) / max(1, self.T_max - self.warmup_epochs)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            return [self.min_lr + (base_lr - self.min_lr) * cosine for base_lr in self.base_lrs]
