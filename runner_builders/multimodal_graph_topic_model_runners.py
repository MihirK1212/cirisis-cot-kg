"""
Runner builder for CrisisCoT-KG.

Implements the three-stage training schedule from paper Section 4.5:
  Stage 1 — warm-up       (epochs  0-9):  L_cls only
  Stage 2 — contrastive   (epochs 10-29): L_cls + 0.5*L_con
  Stage 3 — full          (epochs 30-59): L_cls + 0.5*L_con + 0.1*L_rat

Total loss (Eq. 19):
    L_total = L_cls + alpha * L_con + beta * L_rat + gamma * ||theta||^2
where gamma = 1e-5 (L2 regularisation handled by AdamW weight_decay).

AdamW: lr=3e-5, weight_decay=1e-5
Gradient clipping at 1.0 (already enforced by PytorchModelInterface).

This package trains CrisisCoT-KG on MEDIC only.
"""

import os
from typing import Dict

import torch

import constants
from data.dataloader_interface import get_dataloader
from data.datasets import MedicDisasterDataset
from data.schemas import PytorchModelOutputSchema
from enums import SplitRunType
from model_interfaces import PytorchModelInterface
from models import CrisisCoTKGModel
from runner_interfaces import PytorchRunnerInterface, RunnerInterface
from utils import config_utils

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_SAVE_DIR = "./models/multimodal_concept_topic_graph/saved_model"
_SAVE_PATH_TEMPLATE = os.path.join(
    _SAVE_DIR,
    "crisis_cot_kg_{dataset}.pth",
)


def _get_save_path() -> str:
    cfg = config_utils.load_config()
    return _SAVE_PATH_TEMPLATE.format(dataset=cfg[constants.FIELD_DATASET_TO_USE])


# ---------------------------------------------------------------------------
# Stage boundaries (paper Section 4.5)
# ---------------------------------------------------------------------------

_STAGE_WARMUP_END = 10       # epochs 0-9   → stage 1
_STAGE_CONTRASTIVE_END = 30  # epochs 10-29 → stage 2
# epochs 30+  → stage 3


def _epoch_to_stage(epoch: int) -> int:
    if epoch < _STAGE_WARMUP_END:
        return CrisisCoTKGModel.STAGE_WARMUP
    if epoch < _STAGE_CONTRASTIVE_END:
        return CrisisCoTKGModel.STAGE_CONTRASTIVE
    return CrisisCoTKGModel.STAGE_FULL


# ---------------------------------------------------------------------------
# Composite loss (Eq. 19)
# ---------------------------------------------------------------------------

class CrisisCoTKGLoss(torch.nn.Module):
    """
    Eq. 19: L_total = L_cls + alpha * L_con + beta * L_rat + gamma * ||theta||^2

    gamma (L2 regularisation) is handled by AdamW weight_decay=1e-5.
    alpha and beta follow the stage schedule.
    """

    _ALPHA = 0.5   # L_con weight (stages 2 & 3)
    _BETA = 0.1    # L_rat weight (stage 3 only)

    def __init__(self, class_weights: torch.Tensor = None) -> None:
        super().__init__()
        self.ce = torch.nn.CrossEntropyLoss(
            weight=class_weights if class_weights is not None else None
        )

    def forward(
        self,
        model_output: PytorchModelOutputSchema,
        target: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        pred_logits = model_output.pred_logits
        assert pred_logits.keys() == target.keys(), (
            f"Logit keys {set(pred_logits.keys())} != target keys {set(target.keys())}"
        )

        # L_cls: cross-entropy over all label keys
        l_cls = torch.tensor(0.0, device=next(iter(pred_logits.values())).device)
        for k in pred_logits:
            device = pred_logits[k].device
            l_cls = l_cls + self.ce(
                pred_logits[k],
                target[k].to(device),
            )

        # Auxiliary losses from model metadata
        meta = model_output.metadata or {}
        l_con = meta.get("l_con", torch.tensor(0.0))
        l_rat = meta.get("l_rat", torch.tensor(0.0))
        stage = meta.get("training_stage", CrisisCoTKGModel.STAGE_WARMUP)

        # Move auxiliary losses to same device as l_cls
        dev = l_cls.device
        if isinstance(l_con, torch.Tensor):
            l_con = l_con.to(dev)
        else:
            l_con = torch.tensor(float(l_con), device=dev)
        if isinstance(l_rat, torch.Tensor):
            l_rat = l_rat.to(dev)
        else:
            l_rat = torch.tensor(float(l_rat), device=dev)

        alpha = self._ALPHA if stage >= CrisisCoTKGModel.STAGE_CONTRASTIVE else 0.0
        beta = self._BETA if stage >= CrisisCoTKGModel.STAGE_FULL else 0.0

        return l_cls + alpha * l_con + beta * l_rat


# ---------------------------------------------------------------------------
# Stage-aware training wrapper
# ---------------------------------------------------------------------------

class StageAwarePytorchModelInterface(PytorchModelInterface):
    """
    Extends PytorchModelInterface to update the model's training stage at
    the start of each epoch based on the epoch number.
    """

    def __init__(self, model: CrisisCoTKGModel, **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.cot_model: CrisisCoTKGModel = model

    def prepare_model(self, split_run_type: SplitRunType) -> None:
        super().prepare_model(split_run_type)
        if isinstance(self.loss_function, torch.nn.Module):
            self.loss_function.to(self.rank)

    def set_epoch(self, epoch: int) -> None:
        """Called by the runner at the start of each epoch."""
        stage = _epoch_to_stage(epoch)
        if self.cot_model.training_stage != stage:
            self.cot_model.set_training_stage(stage)
            print(
                f"[CrisisCoT-KG] Epoch {epoch}: advancing to training stage {stage}"
            )


# ---------------------------------------------------------------------------
# Stage-aware runner
# ---------------------------------------------------------------------------

class StageAwarePytorchRunnerInterface(PytorchRunnerInterface):
    """
    Wraps PytorchRunnerInterface and calls model_interface.set_epoch()
    at the start of each epoch to advance the training stage.
    """

    def __init__(self, stage_model_interface: StageAwarePytorchModelInterface, **kwargs) -> None:
        super().__init__(**kwargs)
        self.stage_model_interface = stage_model_interface

    def run_epoch(self, epoch: int):
        # Advance training stage before epoch begins
        self.stage_model_interface.set_epoch(epoch)
        return super().run_epoch(epoch)


# ---------------------------------------------------------------------------
# Builder function
# ---------------------------------------------------------------------------

def get_multimodal_concept_topic_graph_model_runners(
    use_pretrained_model: bool = False,
    **kwargs,
) -> Dict[SplitRunType, RunnerInterface]:
    """
    Build the CrisisCoT-KG training / validation / test runner set for MEDIC.

    Returns a dict keyed by SplitRunType.
    """
    os.makedirs(_SAVE_DIR, exist_ok=True)
    save_path = _get_save_path()

    cfg = config_utils.load_config()
    dataset_name = cfg[constants.FIELD_DATASET_TO_USE]
    if dataset_name != "medic_disaster":
        raise ValueError(
            f"This package trains CrisisCoT-KG on MEDIC only, got '{dataset_name}'."
        )

    dataset_cls = MedicDisasterDataset
    num_classes = len(constants.LABELS_MEDIC_DISASTER_TYPES)
    category_name = constants.FIELD_DISASTER_TYPE
    class_weights = torch.tensor(
        [0.00136054, 0.00194932, 0.0078125, 0.00362319, 0.00163399, 0.00229885, 0.00027886]
    )

    train_dataloader = get_dataloader(dataset_cls=dataset_cls, split_run_type=SplitRunType.TRAIN)
    validation_dataloader = get_dataloader(dataset_cls=dataset_cls, split_run_type=SplitRunType.VALIDATION)
    test_dataloader = get_dataloader(dataset_cls=dataset_cls, split_run_type=SplitRunType.TEST)

    model = CrisisCoTKGModel(
        num_classes=num_classes,
        category_name=category_name,
        training_stage=CrisisCoTKGModel.STAGE_WARMUP,
    )
    if use_pretrained_model and os.path.isfile(save_path):
        model.load_state_dict(torch.load(save_path, map_location="cpu"))
        print(f"[CrisisCoT-KG] Loaded pretrained weights from {save_path}")

    loss_function = CrisisCoTKGLoss(class_weights=class_weights)

    # AdamW: lr=3e-5, weight_decay=1e-5 (gamma in Eq. 19)  (paper Sec. 4.5)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-5, weight_decay=1e-5
    )
    # No LR scheduler specified in paper; use StepLR as a sensible default
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    model_interface = StageAwarePytorchModelInterface(
        model=model,
        loss_function=loss_function,
        optimizer=optimizer,
        scheduler=scheduler,
        model_save_path=save_path,
    )

    model_interfaces = {constants.FIELD_PYTROCH_MODEL_INTERFACE: model_interface}

    train_runner = StageAwarePytorchRunnerInterface(
        stage_model_interface=model_interface,
        model_interfaces=model_interfaces,
        dataloader=train_dataloader,
        split_run_type=SplitRunType.TRAIN,
    )
    validation_runner = StageAwarePytorchRunnerInterface(
        stage_model_interface=model_interface,
        model_interfaces=model_interfaces,
        dataloader=validation_dataloader,
        split_run_type=SplitRunType.VALIDATION,
    )
    test_runner = StageAwarePytorchRunnerInterface(
        stage_model_interface=model_interface,
        model_interfaces=model_interfaces,
        dataloader=test_dataloader,
        split_run_type=SplitRunType.TEST,
    )

    return {
        SplitRunType.TRAIN: train_runner,
        SplitRunType.VALIDATION: validation_runner,
        SplitRunType.TEST: test_runner,
    }
