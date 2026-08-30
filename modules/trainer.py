import os
from abc import abstractmethod
import copy

import torch
import numpy as np

from .metrics_clinical import CheXbertMetrics
from .optims import LinearWarmupCosineLRScheduler

from models.blip_proto import compute_example_based_f1, STATE_POSITIVE


class BaseTrainer(object):
    def __init__(
        self,
        model,
        criterion_cls,
        metric_ftns,
        args,
        device,
        is_main_process,
        optimizer=None,
    ):
        self.args = args
        self.model = model
        self.device = device
        self.is_main_process = is_main_process

        self.chexbert_metrics = CheXbertMetrics(
            args.chexbert_checkpoint_path,
            args.batch_size,
            device,
        )

        self.criterion_cls = criterion_cls
        self.metric_ftns = metric_ftns

        if optimizer is not None:
            self.optimizer = optimizer
            print("Using external optimizer with component-specific learning rates")
        else:
            self._create_default_optimizer()

        self.epochs = self.args.epochs
        self.mnt_metric = "val_" + args.monitor_metric
        self.mnt_best = 0
        self.log_best = {}

        self.start_epoch = 1
        self.checkpoint_dir = args.save_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _create_default_optimizer(self):
        num_parameters = 0
        p_wd, p_non_wd = [], []

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n:
                p_non_wd.append(p)
            else:
                p_wd.append(p)
            num_parameters += p.data.nelement()

        print(f"number of trainable parameters: {num_parameters}")

        optim_params = [
            {"params": p_wd, "weight_decay": float(self.args.weight_decay)},
            {"params": p_non_wd, "weight_decay": 0.0},
        ]

        self.optimizer = torch.optim.AdamW(
            optim_params,
            lr=float(self.args.init_lr),
            weight_decay=float(self.args.weight_decay),
            betas=(0.9, 0.999),
        )

    @abstractmethod
    def _train_epoch(self, epoch):
        raise NotImplementedError

    def train(self):
        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.args.distributed:
                self.train_dataloader.sampler.set_epoch(epoch)

            result = self._train_epoch_blip(epoch)
            result = self.eval_blip(result)

            log = {"epoch": epoch}
            log.update(result)

            if self.is_main_process:
                if log.get(self.mnt_metric, 0) >= self.mnt_best:
                    self.mnt_best = log[self.mnt_metric]
                    self.log_best = copy.deepcopy(log)
                    best_path = os.path.join(self.checkpoint_dir, "model_best.pth")
                    torch.save(self.model.state_dict(), best_path)
                    print(f"Saving current best to {best_path}")

                latest_path = os.path.join(self.checkpoint_dir, "model_latest.pth")
                torch.save(self.model.state_dict(), latest_path)

            for key, value in log.items():
                print("\t{:15s}: {}".format(str(key), value))

        if self.is_main_process:
            print(f"Best results w.r.t {self.mnt_metric}:")
            for key, value in self.log_best.items():
                print("\t{:15s}: {}".format(str(key), value))


class Trainer(BaseTrainer):
    def __init__(
        self,
        model,
        criterion_cls,
        metric_ftns,
        args,
        train_dataloader,
        val_dataloader,
        test_dataloader,
        device,
        is_main_process,
        optimizer=None,
    ):
        super(Trainer, self).__init__(
            model=model,
            criterion_cls=criterion_cls,
            metric_ftns=metric_ftns,
            args=args,
            device=device,
            is_main_process=is_main_process,
            optimizer=optimizer,
        )

        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

        self.lr_scheduler = LinearWarmupCosineLRScheduler(
            self.optimizer,
            self.args.epochs,
            self.args.min_lr,
            self.args.init_lr,
            decay_rate=None,
            warmup_start_lr=self.args.warmup_lr,
            warmup_steps=self.args.warmup_steps,
        )

    @staticmethod
    def _unpack_batch(batch):
        """
        Expected batch format:
            (images, captions, cls_labels, text_memory, text_mask)
        """
        if len(batch) != 5:
            raise ValueError(
                f"Unexpected batch length: {len(batch)}. Expected 5 "
                "(images, captions, cls_labels, text_memory, text_mask)."
            )

        images, captions, cls_labels, text_memory, text_mask = batch
        return images, captions, cls_labels, text_memory, text_mask

    def _train_epoch_blip(self, epoch):
        train_loss = 0.0
        train_loss_lm = 0.0
        train_loss_cls = 0.0
        train_loss_asl = 0.0
        train_loss_clst = 0.0

        self.model.train()

        if hasattr(self.criterion_cls, "asl_loss") and hasattr(self.criterion_cls.asl_loss, "gamma_lk"):
            g = self.criterion_cls.asl_loss.gamma_lk
            print(f"\tGamma current: mean={g.mean():.4f} min={g.min():.4f} max={g.max():.4f}")

        for batch_idx, batch in enumerate(self.train_dataloader):
            images, captions, cls_labels, text_memory, text_mask = self._unpack_batch(batch)

            images = images.to(self.device)
            cls_labels = cls_labels.to(self.device)
            text_memory = text_memory.to(self.device)
            text_mask = text_mask.to(self.device)

            self.lr_scheduler.step(cur_epoch=epoch, cur_step=batch_idx)

            loss_lm, loss_cls, loss_dict = self.model(
                image=images,
                caption=captions,
                cls_labels=cls_labels,
                criterion_cls=self.criterion_cls,
                text_memory=text_memory,
                text_mask=text_mask,
            )

            loss = loss_lm + self.args.cls_weight * loss_cls

            if batch_idx % 10 == 0:
                asl_val = loss_dict.get("asl", 0.0)
                clst_val = loss_dict.get("cluster", 0.0)

                print(
                    f"{batch_idx}/{len(self.train_dataloader)} "
                    f"loss: {loss.item():.4f}, "
                    f"lm: {loss_lm.item():.4f}, "
                    f"cls: {(self.args.cls_weight * loss_cls).item():.4f} "
                    f"(asl={asl_val:.4f} clst={clst_val:.4f})"
                )

            train_loss += loss.item()
            train_loss_lm += loss_lm.item()
            train_loss_cls += loss_cls.item()
            train_loss_asl += loss_dict.get("asl", 0.0)
            train_loss_clst += loss_dict.get("cluster", 0.0)

            loss.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 0.9)
            self.optimizer.step()
            self.optimizer.zero_grad()

        n_batches = len(self.train_dataloader)
        log = {
            "train_loss": train_loss / n_batches,
            "train_loss_lm": train_loss_lm / n_batches,
            "train_loss_cls": train_loss_cls / n_batches,
            "train_loss_asl": train_loss_asl / n_batches,
            "train_loss_clst": train_loss_clst / n_batches,
        }
        return log

    def eval_blip(self, log):
        self.model.eval()

        with torch.no_grad():
            # ===== VALIDATION =====
            val_gts, val_res = [], []
            val_cls_preds_all = []
            val_cls_labels_all = []

            for batch_idx, batch in enumerate(self.val_dataloader):
                images, captions, cls_labels, text_memory, text_mask = self._unpack_batch(batch)

                images = images.to(self.device)
                cls_labels = cls_labels.to(self.device)
                text_memory = text_memory.to(self.device)
                text_mask = text_mask.to(self.device)

                reports, cls_preds, cls_preds_logits = self.model.generate(
                    image=images,
                    sample=False,
                    num_beams=self.args.beam_size,
                    max_length=self.args.gen_max_len,
                    min_length=self.args.gen_min_len,
                    text_memory=text_memory,
                    text_mask=text_mask,
                )

                val_res.extend(reports)
                val_gts.extend(captions)

                val_cls_preds_all.extend(cls_preds)
                val_cls_labels_all.append(cls_labels.cpu())

            val_met = self.metric_ftns(
                {i: [gt] for i, gt in enumerate(val_gts)},
                {i: [re] for i, re in enumerate(val_res)},
            )
            val_ce = self.chexbert_metrics.compute(val_gts, val_res)

            log.update(**{"val_" + k: v for k, v in val_met.items()})
            log.update(**{"val_" + k: v for k, v in val_ce.items()})

            val_cls_preds_np = np.array(val_cls_preds_all)
            val_cls_labels_t = torch.cat(val_cls_labels_all, dim=0)

            pred_bin = torch.from_numpy((val_cls_preds_np == STATE_POSITIVE).astype(np.int64))
            true_bin = (val_cls_labels_t == STATE_POSITIVE).long()

            cls_prec, cls_rec, cls_f1 = compute_example_based_f1(pred_bin, true_bin)
            log["val_cls_example_precision"] = cls_prec
            log["val_cls_example_recall"] = cls_rec
            log["val_cls_example_f1"] = cls_f1
            print(f"\tVal cls example-based F1: P={cls_prec:.4f} R={cls_rec:.4f} F1={cls_f1:.4f}")

        with torch.no_grad():
            # ===== TEST =====
            test_gts, test_res = [], []
            test_cls_preds_all = []
            test_cls_labels_all = []

            for batch_idx, batch in enumerate(self.test_dataloader):
                images, captions, cls_labels, text_memory, text_mask = self._unpack_batch(batch)

                images = images.to(self.device)
                cls_labels = cls_labels.to(self.device)
                text_memory = text_memory.to(self.device)
                text_mask = text_mask.to(self.device)

                reports, cls_preds, _ = self.model.generate(
                    image=images,
                    sample=False,
                    num_beams=self.args.beam_size,
                    max_length=self.args.gen_max_len,
                    min_length=self.args.gen_min_len,
                    text_memory=text_memory,
                    text_mask=text_mask,
                )

                test_res.extend(reports)
                test_gts.extend(captions)
                test_cls_preds_all.extend(cls_preds)
                test_cls_labels_all.append(cls_labels.cpu())

            test_met = self.metric_ftns(
                {i: [gt] for i, gt in enumerate(test_gts)},
                {i: [re] for i, re in enumerate(test_res)},
            )
            test_ce = self.chexbert_metrics.compute(test_gts, test_res)

            log.update(**{"test_" + k: v for k, v in test_met.items()})
            log.update(**{"test_" + k: v for k, v in test_ce.items()})

            test_cls_preds_np = np.array(test_cls_preds_all)
            test_cls_labels_t = torch.cat(test_cls_labels_all, dim=0)

            pred_bin = torch.from_numpy((test_cls_preds_np == STATE_POSITIVE).astype(np.int64))
            true_bin = (test_cls_labels_t == STATE_POSITIVE).long()

            cls_prec, cls_rec, cls_f1 = compute_example_based_f1(pred_bin, true_bin)
            log["test_cls_example_precision"] = cls_prec
            log["test_cls_example_recall"] = cls_rec
            log["test_cls_example_f1"] = cls_f1
            print(f"\tTest cls example-based F1: P={cls_prec:.4f} R={cls_rec:.4f} F1={cls_f1:.4f}")

        return log