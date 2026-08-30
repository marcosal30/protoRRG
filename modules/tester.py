import logging
from abc import abstractmethod
import numpy as np
import torch

from .metrics_clinical import CheXbertMetrics
from models.blip_proto import compute_example_based_f1, STATE_POSITIVE


class BaseTester(object):
    def __init__(self, model, criterion_cls, metric_ftns, args, device):
        self.args = args
        self.model = model
        self.device = device

        self.chexbert_metrics = CheXbertMetrics(args.chexbert_checkpoint_path, args.batch_size, device)

        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                            datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
        self.logger = logging.getLogger(__name__)


        self.criterion_cls = criterion_cls
        self.metric_ftns = metric_ftns

        self.epochs = self.args.epochs
        self.save_dir = self.args.save_dir

    @abstractmethod
    def test(self):
        raise NotImplementedError

    @abstractmethod
    def plot(self):
        raise NotImplementedError

class Tester(BaseTester):
    def __init__(self, model, criterion_cls, metric_ftns, args, device, test_dataloader):
        super(Tester, self).__init__(model, criterion_cls, metric_ftns, args, device)
        self.test_dataloader = test_dataloader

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

    def test_blip(self):
        self.logger.info('Start to evaluate in the test set.')
        log = dict()
        self.model.eval()
        with torch.no_grad():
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

                if batch_idx % 10 == 0:
                    print('{}/{}'.format(batch_idx, len(self.test_dataloader)))

            test_met = self.metric_ftns({i: [gt] for i, gt in enumerate(test_gts)},
                                        {i: [re] for i, re in enumerate(test_res)})
            test_ce = self.chexbert_metrics.compute(test_gts, test_res)

            log.update(**{'test_' + k: v for k, v in test_met.items()})
            log.update(**{'test_' + k: v for k, v in test_ce.items()})

            test_cls_preds_np = np.array(test_cls_preds_all)
            test_cls_labels_t = torch.cat(test_cls_labels_all, dim=0)

            pred_bin = torch.from_numpy((test_cls_preds_np == STATE_POSITIVE).astype(np.int64))
            true_bin = (test_cls_labels_t == STATE_POSITIVE).long()

            cls_prec, cls_rec, cls_f1 = compute_example_based_f1(pred_bin, true_bin)
            log['test_cls_example_precision'] = cls_prec
            log['test_cls_example_recall'] = cls_rec
            log['test_cls_example_f1'] = cls_f1
        return log

