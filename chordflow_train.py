import os
import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
from pytorch_lightning.loggers.wandb import WandbLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from data.BinderDataset import BaseDataset, dataset_creation, BinderDataModule
from model.chordflow_module import ChordFlowModule
from safetensors.torch import save_file
from pathlib import Path
import pytorch_lightning as pl
from utils.device_utils import available_cuda_device_indices



torch.set_float32_matmul_precision('high')
CUSTOM_TIMEOUT = 3600



def get_pylogger(name=__name__) -> logging.Logger:
    """Initializes multi-GPU-friendly python command line logger."""

    logger = logging.getLogger(name)
    logging_levels = ("debug", "info", "warning", "error", "exception", "fatal", "critical")
    for level in logging_levels:
        setattr(logger, level, rank_zero_only(getattr(logger, level)))

    return logger


def get_available_device(num_device):
    return available_cuda_device_indices(num_device)


log = get_pylogger(__name__)


class ExportWeights(pl.Callback):
    """Atomically refresh a single inference file after each training pass."""

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.is_global_zero:
            config = pl_module.train_cfg.checkpointer
            target = Path(config.dirpath) / config.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".partial")
            save_file(pl_module.state_dict(), str(temporary))
            temporary.replace(target)


class Training:

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.dataset_cfg = cfg.dataset
        self.train_cfg = cfg.Training
        self.model_cfg = cfg.model
        self.setup_dataset()
        self.datamodule: pl.LightningDataModule = BinderDataModule(
            cfg.dataset,
            self.train_dataset,
            self.val_dataset,
        )
        self.train_device_ids = get_available_device(self.train_cfg.num_devices)

        self.model: pl.LightningModule = ChordFlowModule(cfg)

    def setup_dataset(self):
        csv_path = self.dataset_cfg.csv_path
        if not csv_path:
            raise ValueError(
                "dataset.csv_path is not configured. Pass a dataset manifest with "
                "dataset.csv_path=/path/to/dataset.csv."
            )
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Dataset manifest not found: {csv_path}")
        self.train_dataset, self.val_dataset = dataset_creation(
            dataset_class=BaseDataset,
            dataset_cfg=self.dataset_cfg,
        )

    def train(self):
        if self.train_cfg.debug:
            log.info("Debug mode enabled")
            logger = None
            self.train_device_ids = [self.train_device_ids[0]]
            self.dataset_cfg.dataloader_cfg.num_workers = 0
        else:
            logger = WandbLogger(
                **self.train_cfg.wandb
            )

            ckpt_dir = self.train_cfg.checkpointer.dirpath
            os.makedirs(ckpt_dir, exist_ok=True)
            log.info(f'Checkpoints will be saved to {ckpt_dir}')


        trainer = pl.Trainer(
            **self.train_cfg.trainer,
            devices=self.train_device_ids,
            logger=logger,
            enable_checkpointing=False,
            callbacks=[ExportWeights()],
            use_distributed_sampler=False,
            enable_progress_bar=True,
            enable_model_summary=True,
            num_sanity_val_steps=0
        )

        trainer.fit(self.model, datamodule=self.datamodule)




@hydra.main(version_base=None, config_path="config", config_name="chordflow.yaml")
def main(cfg: DictConfig):
    if cfg.Training.warm_start is not None and cfg.Training.warm_start_cfg_override:
        warm_start_cfg_path = os.path.join(
            os.path.dirname(cfg.Training.warm_start), 'config.yaml')
        warm_start_cfg = OmegaConf.load(warm_start_cfg_path)

        OmegaConf.set_struct(cfg.model, False)
        OmegaConf.set_struct(warm_start_cfg.model, False)
        cfg.model = OmegaConf.merge(cfg.model, warm_start_cfg.model)
        OmegaConf.set_struct(cfg.model, True)
        log.info(f'Loaded warm start config from {warm_start_cfg_path}')

    exp = Training(cfg=cfg)
    exp.train()


if __name__ == '__main__':
    main()
