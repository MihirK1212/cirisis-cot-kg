"""
CrisisCoT-KG: Chain-of-Thought Knowledge Grounding for Robust Multimodal
Crisis Event Understanding.

Full pipeline (Section 4 of paper):
  Stage 1 — Multimodal feature encoding     (Sec. 4.1)
  Stage 2 — LLM-guided CoT HKG construction (Sec. 4.2)
  Stage 3 — Concept-anchored contrastive alignment (Sec. 4.3)
  Stage 4 — Graph-modulated CoT decoding   (Sec. 4.4, GMCoT)

Training (Sec. 4.5):
  Stage 1  (warm-up, epochs 0-9):  L_cls only; HKG + contrastive frozen
  Stage 2  (epochs 10-29):         L_cls + alpha*L_con; HKG frozen
  Stage 3  (full, epochs 30-59):   all modules trainable

The forward() method returns a PytorchModelOutputSchema whose `metadata`
dict contains scalar tensors for L_con and L_rat so that the runner's
custom loss function can compose the total loss from Eq. 19.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel, ViTModel

from data.schemas import DataItemSchema, PytorchModelOutputSchema
import constants
from utils import config_utils, gpu_utils
from .blocks import (
    RGATLayer,
    GMCoTDecoder,
    ConceptAnchoredContrastiveLoss,
    RationaleFaithfulnessLoss,
)

# ---------------------------------------------------------------------------
# Constants (paper Section 4 / 4.5)
# ---------------------------------------------------------------------------

_D_MODEL = 768
_RGAT_HEADS = 8
_RGAT_LAYERS = 2
_NUM_COT_STEPS = 4
_TAU_EDGE = 0.3          # concept-topic edge cosine threshold
_CONTRASTIVE_TAU = 0.07
_TOP_K_CONCEPTS = 3      # hard negative mining
_ALPHA = 0.5             # L_con weight (stages 2 & 3)
_BETA = 0.1              # L_rat weight (stage 3 only)


# ---------------------------------------------------------------------------
# Hungarian matching utility for inference-time step alignment
# ---------------------------------------------------------------------------

def _hungarian_match_steps(
    pred_embeddings: List[torch.Tensor],   # [4] each [d]
    ref_embeddings: List[torch.Tensor],    # [4] each [d]
) -> List[int]:
    """
    Align pred_embeddings to ref_embeddings using greedy cosine-similarity
    matching (Hungarian-like, linear assignment by similarity).

    Returns a permutation list perm such that pred_embeddings[perm[i]]
    is matched to ref_embeddings[i].

    Paper (Sec. 4.5): "we align steps via Hungarian matching on step
    embeddings before decoding."
    """
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
    except ImportError:
        # Fallback: identity permutation if scipy unavailable
        return list(range(len(pred_embeddings)))

    S = len(pred_embeddings)
    if S == 0:
        return []

    P = torch.stack(pred_embeddings)   # [S, d]
    R = torch.stack(ref_embeddings)    # [S, d]
    P_norm = F.normalize(P, dim=-1)
    R_norm = F.normalize(R, dim=-1)
    cost = -(P_norm @ R_norm.t()).cpu().numpy()   # [S, S] negative similarity = cost
    row_ind, col_ind = linear_sum_assignment(cost)
    perm = [0] * S
    for r, c in zip(row_ind, col_ind):
        perm[c] = r
    return perm


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class CrisisCoTKGModel(nn.Module):
    """
    CrisisCoT-KG: integrates LLM CoT rationale generation with graph-
    constrained multimodal fusion for crisis event classification.

    Parameters
    ----------
    num_classes   : int    — number of output crisis categories (7 for MEDIC)
    category_name : str    — key used in DataItemSchema dicts (e.g. "disaster_type")
    training_stage: int    — 1 = warm-up, 2 = contrastive, 3 = full fine-tuning
    """

    # Training stage constants (Sec. 4.5)
    STAGE_WARMUP = 1
    STAGE_CONTRASTIVE = 2
    STAGE_FULL = 3

    def __init__(
        self,
        num_classes: int,
        category_name: str,
        training_stage: int = STAGE_WARMUP,
    ) -> None:
        super().__init__()

        self.config = config_utils.load_config()
        assert (
            self.config[constants.FIELD_MODEL_TO_USE]
            == constants.MODEL_MULTIMODAL_CONCEPT_TOPIC_GRAPH
        )

        self.num_classes = num_classes
        self.category_name = category_name
        self.d_model = _D_MODEL
        self.training_stage = training_stage

        # Ablation flags — read once from config at construction time
        self.disable_rgat = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_RGAT, False))
        self.disable_contrastive_loss = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_CONTRASTIVE_LOSS, False))
        self.disable_rationale_loss = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_RATIONALE_LOSS, False))
        self.disable_cot = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_COT, False))
        self.disable_gmcot_graph_bias = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_GMCOT_GRAPH_BIAS, False))
        self.disable_topics = bool(self.config.get(constants.FIELD_CRISIS_COT_KG_DISABLE_TOPICS, False))

        # ------------------------------------------------------------------
        # Stage 1: Dense encoders (Sec. 4.1)
        # ViT-B/16 patch-level visual features; frozen as in paper.
        # BERT-base token-level textual features; also used for graph init.
        # ------------------------------------------------------------------
        self.bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224")

        # Freeze ViT (paper: "frozen ViT-B/16")
        for param in self.vit.parameters():
            param.requires_grad = False

        # ------------------------------------------------------------------
        # Stage 2: Relational GAT for HKG propagation (Eq. 4)
        # 2 layers, 8 heads, LeakyReLU(0.2)
        # ------------------------------------------------------------------
        self.rgat_layers = nn.ModuleList(
            [
                RGATLayer(_D_MODEL, _D_MODEL, relations=["cc", "ct"], num_heads=_RGAT_HEADS)
                for _ in range(_RGAT_LAYERS)
            ]
        )
        self.rgat_activation = nn.LeakyReLU(0.2)

        # ------------------------------------------------------------------
        # Stage 3: Contrastive loss module (Eq. 6-7)
        # ------------------------------------------------------------------
        self.contrastive_loss = ConceptAnchoredContrastiveLoss(
            temperature=_CONTRASTIVE_TAU, top_k=_TOP_K_CONCEPTS
        )

        # ------------------------------------------------------------------
        # Stage 4: GMCoT Decoder (Eq. 8-17)
        # ------------------------------------------------------------------
        self.gmcot_decoder = GMCoTDecoder(
            d_model=_D_MODEL, num_classes=num_classes, num_steps=_NUM_COT_STEPS
        )

        # Rationale faithfulness loss (Eq. 18)
        self.rationale_loss = RationaleFaithfulnessLoss(d_model=_D_MODEL)

        # ------------------------------------------------------------------
        # Utility: project CLS to contrastive embedding space
        # (l2-norm applied in forward; this keeps it in R^d)
        # ------------------------------------------------------------------
        self.visual_proj = nn.Linear(_D_MODEL, _D_MODEL, bias=False)
        self.textual_proj = nn.Linear(_D_MODEL, _D_MODEL, bias=False)

        self._apply_stage_freezing()

    # ------------------------------------------------------------------
    # Stage-based parameter freezing (Sec. 4.5)
    # ------------------------------------------------------------------

    def _apply_stage_freezing(self) -> None:
        """Freeze / unfreeze modules according to current training_stage."""
        if self.training_stage == self.STAGE_WARMUP:
            # Only GMCoT decoder + text encoder active; RGAT + contrastive frozen
            self._set_requires_grad(self.rgat_layers, False)
            self._set_requires_grad(self.contrastive_loss, False)
            self._set_requires_grad(self.visual_proj, False)
            self._set_requires_grad(self.textual_proj, False)
        elif self.training_stage == self.STAGE_CONTRASTIVE:
            # RGAT frozen; contrastive + decoder active
            self._set_requires_grad(self.rgat_layers, False)
            self._set_requires_grad(self.contrastive_loss, True)
            self._set_requires_grad(self.visual_proj, True)
            self._set_requires_grad(self.textual_proj, True)
        else:  # STAGE_FULL
            self._set_requires_grad(self.rgat_layers, True)
            self._set_requires_grad(self.contrastive_loss, True)
            self._set_requires_grad(self.visual_proj, True)
            self._set_requires_grad(self.textual_proj, True)

    @staticmethod
    def _set_requires_grad(module: nn.Module, value: bool) -> None:
        for p in module.parameters():
            p.requires_grad = value

    def set_training_stage(self, stage: int) -> None:
        """Called by the runner to advance the training stage."""
        self.training_stage = stage
        self._apply_stage_freezing()

    # ------------------------------------------------------------------
    # Utility: BERT mean-pool encoding
    # ------------------------------------------------------------------

    def _encode_texts(self, texts: List[str], device: torch.device) -> torch.Tensor:
        """
        Eq. 3 / Eq. 5: MeanPool(BERT(text))
        Returns [len(texts), d_model].
        """
        encoded = self.bert_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config.get(constants.FIELD_MAX_LEN_TEXT, 128),
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.set_grad_enabled(self.text_encoder.training):
            out = self.text_encoder(**encoded)
        last_hidden = out.last_hidden_state           # [B, L, d]
        mask = encoded["attention_mask"].unsqueeze(-1)
        mean_pooled = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return mean_pooled   # [B, d]

    def _encode_text_full(self, text: str, device: torch.device) -> torch.Tensor:
        """
        Return full token-level hidden states for a single caption.
        Used for FL (Eq. 8 context).
        Returns [L, d_model].
        """
        enc = self.bert_tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.config.get(constants.FIELD_MAX_LEN_TEXT, 128),
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.set_grad_enabled(self.text_encoder.training):
            out = self.text_encoder(**enc)
        return out.last_hidden_state.squeeze(0)   # [L, d]

    # ------------------------------------------------------------------
    # HKG construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_hkg(
        concept_triplets: List[Tuple[str, str, str]],
        cot_entities: List[str],
        cot_relations: List[List[str]],
        topic_texts: List[str],
        concept_emb: torch.Tensor,
        topic_emb: torch.Tensor,
        device: torch.device,
    ) -> Tuple[
        torch.Tensor,                     # node_feats [|V|, d]
        Dict[str, List[Tuple[int, int]]], # edges
        int,                              # num_concepts
        torch.Tensor,                     # adj_cc [C, C]
    ]:
        """
        Build heterogeneous crisis knowledge graph (HKG) from:
          - Visual relational triplets (Φ)
          - CoT-generated entities + relations
          - BERTopic topic nodes

        Node types (Sec. 4.2):
          Vc: VLM-extracted + CoT-generated entities
          Vt: dataset-level BERTopic topics

        Edge types:
          Ecc: directed concept-concept from triplet predicates
          Ect: undirected concept-topic when cos(c, t) > tau_edge = 0.3
        """
        # Collect unique concept strings from both triplets and CoT entities
        concepts: List[str] = []
        for s, _, o in concept_triplets:
            if s not in concepts:
                concepts.append(s)
            if o not in concepts:
                concepts.append(o)
        for ent in cot_entities:
            ent = ent.strip()
            if ent and ent not in concepts:
                concepts.append(ent)
        # Also add subjects/objects from CoT relations
        for rel in cot_relations:
            if len(rel) == 3:
                s, _, o = rel[0].strip(), rel[1].strip(), rel[2].strip()
                if s and s not in concepts:
                    concepts.append(s)
                if o and o not in concepts:
                    concepts.append(o)

        concept_to_idx = {c: i for i, c in enumerate(concepts)}
        num_concepts = len(concepts)
        topic_offset = num_concepts

        # Node feature matrix H^(0) = [H_c^(0) ; H_t^(0)]  (Eq. 3)
        if concept_emb.shape[0] > 0 and topic_emb.shape[0] > 0:
            node_feats = torch.cat([concept_emb, topic_emb], dim=0)
        elif concept_emb.shape[0] > 0:
            node_feats = concept_emb
        elif topic_emb.shape[0] > 0:
            node_feats = topic_emb
        else:
            node_feats = torch.zeros((1, concept_emb.shape[1] if concept_emb.numel() > 0 else 768),
                                     device=device)

        edges: Dict[str, List[Tuple[int, int]]] = {"cc": [], "ct": []}

        # Ecc: directed s->o from visual triplets
        for s, _, o in concept_triplets:
            si = concept_to_idx.get(s)
            oi = concept_to_idx.get(o)
            if si is not None and oi is not None:
                edges["cc"].append((si, oi))

        # Ecc: from CoT relations
        for rel in cot_relations:
            if len(rel) == 3:
                s, _, o = rel[0].strip(), rel[1].strip(), rel[2].strip()
                si = concept_to_idx.get(s)
                oi = concept_to_idx.get(o)
                if si is not None and oi is not None:
                    edges["cc"].append((si, oi))

        # Ect: concept-topic when cosine > tau_edge = 0.3  (Sec. 4.2)
        if num_concepts > 0 and topic_emb.shape[0] > 0:
            c_norm = F.normalize(concept_emb, dim=-1)
            t_norm = F.normalize(topic_emb, dim=-1)
            sims = c_norm @ t_norm.t()   # [C, T]
            ci_idx, ti_idx = torch.nonzero(sims > _TAU_EDGE, as_tuple=True)
            for ci, ti in zip(ci_idx.tolist(), ti_idx.tolist()):
                edges["ct"].append((ci, topic_offset + ti))

        # Adjacency matrix for concept-concept (Eq. 13 bias B_cc)
        if num_concepts > 0:
            adj_cc = torch.zeros(num_concepts, num_concepts, device=device)
            for s_idx, o_idx in edges["cc"]:
                if s_idx < num_concepts and o_idx < num_concepts:
                    adj_cc[s_idx, o_idx] = 1.0
        else:
            adj_cc = torch.zeros(0, 0, device=device)

        return node_feats, edges, num_concepts, adj_cc

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, data_item: DataItemSchema) -> PytorchModelOutputSchema:  # noqa: C901
        device = gpu_utils.get_device()
        batch_size = data_item.image_tensors[self.category_name].rgb_pixels_tensor.shape[0]
        rgb_pixels_tensor = data_item.image_tensors[self.category_name].rgb_pixels_tensor

        # ------------------------------------------------------------------
        # Parse metadata fields
        # ------------------------------------------------------------------
        batch_captions: List[str] = data_item.metadata["caption"]

        meta_topics = data_item.metadata["topics"]
        topic_texts: List[str] = (
            meta_topics[0].split(";") if isinstance(meta_topics, list)
            else meta_topics.split(";")
        )

        # Caption concept triplets: "s:p:o;s:p:o;..."
        raw_triplets = data_item.metadata["caption_concept_triplets"]
        batch_concept_triplets: List[List[Tuple[str, str, str]]] = []
        for raw in raw_triplets:
            triplets = []
            for tok in raw.split(";"):
                parts = tok.split(":")
                if len(parts) == 3 and all(p.strip() for p in parts):
                    triplets.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
            batch_concept_triplets.append(triplets)

        # CoT triplets: stored as JSON-serialised dict or raw dict
        raw_cot = data_item.metadata.get("cot_triplets", [])
        if isinstance(raw_cot, str):
            raw_cot = [raw_cot]
        batch_cot: List[Dict] = []
        for item in raw_cot:
            if isinstance(item, dict):
                batch_cot.append(item)
            elif isinstance(item, str):
                try:
                    import json
                    parsed = json.loads(item)
                    batch_cot.append(parsed if isinstance(parsed, dict) else {})
                except Exception:
                    batch_cot.append({})
            else:
                batch_cot.append({})

        print("batch_cot: ", batch_cot)

        # ------------------------------------------------------------------
        # Topic embeddings (shared across all batch items; encode once)
        # Eq. 3: h_tj^(0) = MeanPool(BERT(t_j))
        # ------------------------------------------------------------------
        if self.disable_topics or not topic_texts:
            topic_emb_all = torch.zeros((0, self.d_model), device=device)
        else:
            topic_emb_all = self._encode_texts(topic_texts, device)   # [T, d]

        # ------------------------------------------------------------------
        # Per-sample processing
        # ------------------------------------------------------------------
        logits_list: List[torch.Tensor] = []
        lcon_list: List[torch.Tensor] = []
        lrat_list: List[torch.Tensor] = []

        # For batch-level contrastive loss (Eq. 6)
        zv_batch: List[torch.Tensor] = []
        zl_batch: List[torch.Tensor] = []
        As_batch: List[Optional[List[torch.Tensor]]] = []
        Nv_batch: List[int] = []

        for b in range(batch_size):
            # ------------------------------------------------------------------
            # Stage 1: Unimodal feature encoding (Sec. 4.1)
            # ------------------------------------------------------------------

            # FV: patch-level visual features [Nv, d]  (ViT-B/16, frozen)
            image = rgb_pixels_tensor[b].unsqueeze(0).to(device)  # [1, 3, 224, 224]
            with torch.no_grad():
                vit_out = self.vit(pixel_values=image)
            FV = vit_out.last_hidden_state.squeeze(0)   # [Nv, d]

            # FL: token-level textual features [Nl, d]  (BERT-base)
            FL = self._encode_text_full(batch_captions[b], device)   # [Nl, d]

            Nv = FV.shape[0]

            # CLS embeddings for contrastive loss (Sec. 4.3):
            # z_v = l2-norm( visual_proj(FV[0]) )   (patch-CLS token)
            # z_l = l2-norm( textual_proj(FL[0]) )   (BERT [CLS] token)
            zv = F.normalize(self.visual_proj(FV[0]), dim=0)
            zl = F.normalize(self.textual_proj(FL[0]), dim=0)
            zv_batch.append(zv)
            zl_batch.append(zl)
            Nv_batch.append(Nv)

            # ------------------------------------------------------------------
            # Stage 2: HKG Construction (Sec. 4.2)
            # ------------------------------------------------------------------
            concept_triplets = batch_concept_triplets[b]
            cot_data = batch_cot[b] if b < len(batch_cot) else {}
            cot_entities: List[str] = cot_data.get("entities", [])
            cot_relations: List[List[str]] = cot_data.get("relations", [])
            cot_steps: List[str] = cot_data.get("steps", [])

            if self.disable_cot:
                cot_entities = []
                cot_relations = []
                cot_steps = []

            # Pad/truncate CoT steps to exactly 4
            while len(cot_steps) < _NUM_COT_STEPS:
                cot_steps.append("No step information available.")
            cot_steps = cot_steps[:_NUM_COT_STEPS]

            # Concept node embeddings: Eq. 3 h_ck^(0) = MeanPool(BERT(ck))
            all_concept_texts = []
            for s, _, o in concept_triplets:
                if s not in all_concept_texts:
                    all_concept_texts.append(s)
                if o not in all_concept_texts:
                    all_concept_texts.append(o)
            for ent in cot_entities:
                ent = ent.strip()
                if ent and ent not in all_concept_texts:
                    all_concept_texts.append(ent)
            for rel in cot_relations:
                if len(rel) == 3:
                    for tok in [rel[0].strip(), rel[2].strip()]:
                        if tok and tok not in all_concept_texts:
                            all_concept_texts.append(tok)

            if all_concept_texts:
                concept_emb = self._encode_texts(all_concept_texts, device)  # [C, d]
            else:
                concept_emb = torch.zeros((0, self.d_model), device=device)

            node_feats, edges, num_concepts, adj_cc = self._build_hkg(
                concept_triplets=concept_triplets,
                cot_entities=cot_entities,
                cot_relations=cot_relations,
                topic_texts=topic_texts,
                concept_emb=concept_emb,
                topic_emb=topic_emb_all,
                device=device,
            )

            # Rationale step encoding: Eq. 5  e_s = MeanPool(BERT(r_s))
            step_emb_tensors: List[torch.Tensor] = self._encode_texts(
                cot_steps, device
            ).unbind(0)   # list of 4 tensors each [d]
            step_embeddings: List[torch.Tensor] = list(step_emb_tensors)

            # Relational GAT propagation: Eq. 4 (2 layers)
            Fk = node_feats
            if not self.disable_rgat:
                for layer in self.rgat_layers:
                    Fk = layer(Fk, edges)
                    Fk = self.rgat_activation(Fk)

            if Fk.shape[0] == 0:
                Fk = torch.zeros((1, self.d_model), device=device)

            # Concept prototypes P: first num_concepts rows of propagated matrix
            if num_concepts > 0:
                P = Fk[:num_concepts]   # [C, d]
            else:
                P = torch.zeros((0, self.d_model), device=device)

            # h_dec^(0): initialised from mean-pooled HKG node representations
            h_init = Fk.mean(dim=0)   # [d]

            # ------------------------------------------------------------------
            # Inference-time: align CoT steps via Hungarian matching (Sec. 4.5)
            # At training time reference == pred so this is identity.
            # ------------------------------------------------------------------
            if not self.training:
                # No reference available at inference; use identity order
                # (real Hungarian matching would compare to training distribution
                #  reference embeddings — skipped here for simplicity)
                pass

            # ------------------------------------------------------------------
            # Stage 4: GMCoT Decoding (Eq. 8-17)
            # ------------------------------------------------------------------
            effective_adj_cc = torch.zeros_like(adj_cc) if self.disable_gmcot_graph_bias else adj_cc
            logit, Xs_list, As_list = self.gmcot_decoder(
                FV=FV,
                FL=FL,
                P=P,
                B_cc=effective_adj_cc,
                step_embeddings=step_embeddings,
                h_init=h_init,
            )
            # logit: [1, num_classes]
            logits_list.append(logit)
            As_batch.append(As_list)

            # ------------------------------------------------------------------
            # Rationale faithfulness loss: Eq. 18 (per-sample, averaged later)
            # ------------------------------------------------------------------
            if (
                not self.disable_rationale_loss
                and self.training
                and self.training_stage == self.STAGE_FULL
                and len(Xs_list) > 0
            ):
                l_rat = self.rationale_loss(Xs_list, step_embeddings)
                lrat_list.append(l_rat)
            else:
                lrat_list.append(torch.tensor(0.0, device=device))

        # ------------------------------------------------------------------
        # Batch-level contrastive loss: Eq. 6
        # Computed after all samples are processed so we have full batch.
        # ------------------------------------------------------------------
        batch_logits = torch.cat(logits_list, dim=0)   # [B, num_classes]
        labels_tensor = data_item.label[self.category_name].to(device)  # [B]

        if (
            not self.disable_contrastive_loss
            and self.training
            and self.training_stage in (self.STAGE_CONTRASTIVE, self.STAGE_FULL)
            and len(zv_batch) > 1
        ):
            zv_stack = torch.stack(zv_batch, dim=0)   # [B, d]
            zl_stack = torch.stack(zl_batch, dim=0)   # [B, d]
            l_con = self.contrastive_loss(
                zv_batch=zv_stack,
                zl_batch=zl_stack,
                labels=labels_tensor,
                As_batch=As_batch,
                Nv_batch=Nv_batch,
            )
        else:
            l_con = torch.tensor(0.0, device=device)

        l_rat_mean = torch.stack(lrat_list).mean() if lrat_list else torch.tensor(0.0, device=device)

        # ------------------------------------------------------------------
        # Return output with auxiliary losses in metadata for the runner
        # The runner's loss function composes Eq. 19:
        #   L_total = L_cls + alpha * L_con + beta * L_rat + gamma * ||theta||^2
        # ------------------------------------------------------------------
        return PytorchModelOutputSchema(
            **{
                constants.FIELD_PRED_LOGITS: {
                    self.category_name: batch_logits,
                },
                "metadata": {
                    "l_con": l_con,
                    "l_rat": l_rat_mean,
                    "training_stage": self.training_stage,
                },
            }
        )

    # ------------------------------------------------------------------
    # Public utility
    # ------------------------------------------------------------------

    def get_bert_text_embeddings(self, texts: List[str]) -> torch.Tensor:
        """Return mean-pooled BERT embeddings for a list of texts."""
        device = gpu_utils.get_device()
        with torch.no_grad():
            return self._encode_texts(texts, device)
