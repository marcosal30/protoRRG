import math


class LinearWarmupCosineLRScheduler:
    """
    Scheduler che preserva i rapporti tra i LR dei diversi param_groups.

    All'inizializzazione memorizza l'LR di ciascun gruppo come 'base_lr'.
    Ad ogni step calcola un moltiplicatore comune (warmup lineare + cosine decay)
    rispetto a init_lr, e lo applica a ciascun base_lr.
    """

    def __init__(
        self,
        optimizer,
        max_epoch,
        min_lr,
        init_lr,
        warmup_steps=0,
        warmup_start_lr=-1,
        **kwargs,
    ):
        self.optimizer = optimizer
        self.max_epoch = max_epoch
        self.min_lr = min_lr
        self.init_lr = init_lr
        self.warmup_steps = warmup_steps
        self.warmup_start_lr = warmup_start_lr if warmup_start_lr >= 0 else init_lr

        # Memorizza l'LR base di ogni gruppo (quello impostato in create_optimizer)
        for pg in self.optimizer.param_groups:
            pg["base_lr"] = pg["lr"]
            # min_lr proporzionale al base_lr di ogni gruppo
            pg["min_lr"] = min_lr * (pg["base_lr"] / init_lr)

    def _set_lr(self, multiplier: float):
        """Applica un moltiplicatore comune (relativo a init_lr) a ciascun gruppo."""
        for pg in self.optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * multiplier

    def step(self, cur_epoch, cur_step):
        if cur_epoch == 1:
            # Warmup lineare: da warmup_start_lr a init_lr
            warmup_lr = min(
                self.init_lr,
                self.warmup_start_lr
                + (self.init_lr - self.warmup_start_lr)
                * cur_step
                / max(self.warmup_steps, 1),
            )
            multiplier = warmup_lr / self.init_lr
        else:
            # Cosine decay: da init_lr a min_lr
            cosine_lr = (
                (self.init_lr - self.min_lr)
                * 0.5
                * (1.0 + math.cos(math.pi * cur_epoch / self.max_epoch))
                + self.min_lr
            )
            multiplier = cosine_lr / self.init_lr

        self._set_lr(multiplier)