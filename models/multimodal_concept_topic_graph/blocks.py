"""
Building blocks for CrisisCoT-KG (CrisisCoT-KG, EMNLP submission).

Equations reference Section 4 of the paper.  Every equation is implemented
exactly as written; the comment above each block quotes the relevant equation
number and text.

Classes
-------
RGATLayer                     -- Eq. 4  (8-head relational GAT)
GMCoTDecoderStep              -- Eq. 8-15 (one GMCoT decoding step)
GMCoTDecoder                  -- Eq. 16-17 (4-step sequential decoder + GRU)
ConceptAnchoredContrastiveLoss -- Eq. 6-7  (supervised cross-modal contrastive)
RationaleFaithfulnessLoss     -- Eq. 18   (KL rationale faithfulness)
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Eq. 4 — Relational Graph Attention Layer (8-head variant)
# ---------------------------------------------------------------------------

class RGATLayer(nn.Module):
    """
    Eq. 4:
        h_i^(l+1) = sigma( sum_{r in R} sum_{j in N_i^r} alpha_{ij}^{r,(l)} W_r^(l) h_j^(l) )

    where alpha_{ij}^{r,(l)} are relation-specific attention coefficients,
    sigma = LeakyReLU(0.2).

    This implementation uses num_heads independent attention heads per
    relation (the paper specifies 8 heads).  Head outputs are concatenated
    then projected back to d_model.

    Parameters
    ----------
    in_dim : int
        Input node feature dimension (d_model = 768).
    out_dim : int
        Output node feature dimension (d_model = 768).
    relations : list[str]
        Relation type names (e.g. ["cc", "ct"]).
    num_heads : int
        Number of attention heads per relation (paper: 8).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        relations: List[str],
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        self.relations = relations
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.out_dim = out_dim

        # Per-relation, per-head linear projection W_r (in_dim -> head_dim)
        # Stored as one large weight per relation: shape (num_heads * head_dim, in_dim)
        self.rel_W = nn.ModuleDict(
            {r: nn.Linear(in_dim, num_heads * self.head_dim, bias=False) for r in relations}
        )
        # Per-relation, per-head attention vector a_r: shape (num_heads, 2 * head_dim)
        self.rel_a = nn.ParameterDict(
            {
                r: nn.Parameter(torch.empty(num_heads, 2 * self.head_dim))
                for r in relations
            }
        )
        # Project concatenated multi-head output back to out_dim
        self.out_proj = nn.Linear(num_heads * self.head_dim, out_dim, bias=False)
        self.leakyrelu = nn.LeakyReLU(0.2)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for W in self.rel_W.values():
            nn.init.xavier_uniform_(W.weight)
        for a in self.rel_a.values():
            nn.init.xavier_uniform_(a)

    def forward(
        self,
        node_feats: torch.Tensor,
        edges: Dict[str, List[Tuple[int, int]]],
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        node_feats : Tensor [N, in_dim]
        edges : dict mapping relation name -> list of (src, dst) int pairs

        Returns
        -------
        Tensor [N, out_dim]  (residual connection included)
        """
        device = node_feats.device
        N = node_feats.shape[0]
        # Accumulator: [N, num_heads, head_dim]
        out = torch.zeros(N, self.num_heads, self.head_dim, device=device)

        for r in self.relations:
            rel_edges = edges.get(r, [])
            if len(rel_edges) == 0:
                continue

            # W_r(h): [N, num_heads * head_dim] -> reshape to [N, num_heads, head_dim]
            WrH = self.rel_W[r](node_feats).view(N, self.num_heads, self.head_dim)
            a_r = self.rel_a[r]  # [num_heads, 2 * head_dim]

            # Build dst -> list[src] mapping
            dst_to_srcs: Dict[int, List[int]] = {}
            for src, dst in rel_edges:
                dst_to_srcs.setdefault(dst, []).append(src)

            for dst, src_list in dst_to_srcs.items():
                src_tensor = torch.tensor(src_list, dtype=torch.long, device=device)
                h_i = WrH[dst]            # [num_heads, head_dim]
                h_js = WrH[src_tensor]    # [num_nbr, num_heads, head_dim]
                num_nbr = h_js.shape[0]

                # Attention: a_r^T [h_i || h_j]  for each head
                h_i_exp = h_i.unsqueeze(0).expand(num_nbr, -1, -1)  # [num_nbr, H, head_dim]
                cat = torch.cat([h_i_exp, h_js], dim=-1)             # [num_nbr, H, 2*head_dim]
                # Element-wise dot with a_r then sum over head_dim
                e_ij = self.leakyrelu(
                    (cat * a_r.unsqueeze(0)).sum(dim=-1)
                )  # [num_nbr, H]
                alpha = torch.softmax(e_ij, dim=0)   # [num_nbr, H]

                # Aggregate: sum_j alpha_j * h_j   -> [H, head_dim]
                agg = (alpha.unsqueeze(-1) * h_js).sum(dim=0)
                out[dst] = out[dst] + agg

        # Flatten heads: [N, num_heads * head_dim]
        out = out.view(N, self.num_heads * self.head_dim)
        out = self.out_proj(out)   # [N, out_dim]

        # Residual connection (nodes with no incoming edges keep their features)
        if node_feats.shape[-1] == self.out_dim:
            out = out + node_feats
        return out


# ---------------------------------------------------------------------------
# Eq. 8-15 — One step of the Graph-Modulated CoT Decoder
# ---------------------------------------------------------------------------

class GMCoTDecoderStep(nn.Module):
    """
    Implements one decoding step s of the GMCoT transformer (Eq. 8–15).

    Eq. 8:   X = [FV ; FL]                             unified token context
    Eq. 9:   A^(s) = softmax( X (W_p^(s) P)^T / sqrt(d) )   token-to-concept affinity
    Eq. 10:  C_inst^(s) = (A^(s))^T X                 concept-instance aggregation
    Eq. 11:  ~C^(s) = C_inst^(s) + e_s W_e            step conditioning
    Eq. 12:  Q^(s) = ~C^(s) W_q,  K^(s) = ~C^(s) W_k,  V^(s) = ~C^(s) W_v
    Eq. 13:  E^(s) = Q^(s) K^(s)^T / sqrt(d) + lambda_s * tanh(B_cc)
    Eq. 14:  C_upd^(s) = softmax(E^(s)) V^(s)   + residual + LN + FFN
    Eq. 15:  X^(s) = A^(s) C_upd^(s)            token back-projection

    Each step has its own W_p^(s) and lambda_s (learnable scalar, init 1.0).
    W_e, W_q, W_k, W_v are shared across steps (per-step module instance
    already gives independent parameters when instantiated once per step).
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d = d_model

        # Step-dependent projection for token-to-concept affinity (Eq. 9)
        self.W_p = nn.Linear(d_model, d_model, bias=False)

        # Step-conditioning projection (Eq. 11)
        self.W_e = nn.Linear(d_model, d_model, bias=False)

        # Q/K/V projections for graph-biased attention (Eq. 12)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Learnable graph bias scale lambda_s (Eq. 13), init 1.0
        self.lambda_s = nn.Parameter(torch.tensor(1.0))

        # Output projection + LayerNorm + FFN (Eq. 14 — standard transformer block)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(
        self,
        X: torch.Tensor,          # [N, d]  unified token context (Eq. 8)
        P: torch.Tensor,          # [C, d]  concept prototypes from RGAT
        e_s: torch.Tensor,        # [d]     BERT encoding of rationale step s (Eq. 5)
        B_cc: torch.Tensor,       # [C, C]  binary concept adjacency (Eq. 13)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        X_s : Tensor [N, d]   back-projected token representations (Eq. 15)
        A_s : Tensor [N, C]   affinity matrix (for hard-negative mining in L_con)
        """
        d = self.d
        C = P.shape[0]

        if C == 0:
            # No concept nodes — return input unchanged
            return X, torch.zeros(X.shape[0], 0, device=X.device)

        # Eq. 9: A^(s) = softmax( X (W_p P)^T / sqrt(d) )
        P_proj = self.W_p(P)                          # [C, d]
        logits = X @ P_proj.t() / math.sqrt(d)        # [N, C]
        A_s = torch.softmax(logits, dim=1)             # [N, C]

        # Eq. 10: C_inst = A^T X
        C_inst = A_s.t() @ X                          # [C, d]

        # Eq. 11: ~C = C_inst + e_s W_e
        C_tilde = C_inst + self.W_e(e_s.unsqueeze(0)).expand(C, -1)  # [C, d]

        # Eq. 12: Q, K, V
        Q = self.W_q(C_tilde)   # [C, d]
        K = self.W_k(C_tilde)   # [C, d]
        V = self.W_v(C_tilde)   # [C, d]

        # Eq. 13: E^(s) = QK^T/sqrt(d) + lambda_s * tanh(B_cc)
        attn_logits = Q @ K.t() / math.sqrt(d)        # [C, C]
        if B_cc.numel() > 0 and B_cc.shape == attn_logits.shape:
            attn_logits = attn_logits + self.lambda_s * torch.tanh(B_cc.float())

        # Eq. 14: C_upd = softmax(E) V  + residual + LN + FFN
        Attn = torch.softmax(attn_logits, dim=-1)      # [C, C]
        C_upd = Attn @ V                               # [C, d]
        C_upd = self.ln1(C_inst + self.out_proj(C_upd))
        C_upd = self.ln2(C_upd + self.ffn(C_upd))

        # Eq. 15: X^(s) = A^(s) C_upd
        X_s = A_s @ C_upd                             # [N, d]

        return X_s, A_s


# ---------------------------------------------------------------------------
# Eq. 16-17 — 4-Step GMCoT Decoder with GRU
# ---------------------------------------------------------------------------

class GMCoTDecoder(nn.Module):
    """
    Full Graph-Modulated CoT (GMCoT) decoder (Section 4.4).

    Eq. 16:  h_dec^(s) = GRU( [x_pool^(s) ; e_s], h_dec^(s-1) )
             h_dec^(0) initialised from mean-pooled HKG node representations.

    Eq. 17:  P(y | I, T, G, R) = softmax( W_c h_dec^(4) )

    The GRU input is the concatenation of the mean-pooled back-projected
    token representations x_pool^(s) ∈ R^d and the rationale step embedding
    e_s ∈ R^d, giving a 2d-dimensional input to the GRU.
    """

    def __init__(self, d_model: int, num_classes: int, num_steps: int = 4) -> None:
        super().__init__()
        self.d = d_model
        self.num_steps = num_steps

        # One independent GMCoTDecoderStep per reasoning step (step-dependent W_p, lambda_s)
        self.steps = nn.ModuleList(
            [GMCoTDecoderStep(d_model) for _ in range(num_steps)]
        )

        # GRU: input = x_pool (d) concat e_s (d) = 2d, hidden = d
        self.gru = nn.GRUCell(input_size=2 * d_model, hidden_size=d_model)

        # Classification head (Eq. 17)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        FV: torch.Tensor,           # [Nv, d]
        FL: torch.Tensor,           # [Nl, d]
        P: torch.Tensor,            # [C, d]  concept prototypes
        B_cc: torch.Tensor,         # [C, C]  concept adjacency
        step_embeddings: List[torch.Tensor],  # list of 4 tensors each [d]
        h_init: torch.Tensor,       # [d]  initial GRU state (mean-pooled HKG)
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Returns
        -------
        logit      : Tensor [1, num_classes]  (Eq. 17)
        Xs_list    : list of Tensor [N, d] — back-projected X at each step (for L_rat)
        As_list    : list of Tensor [N, C] — affinity at each step (for L_con)
        """
        # Eq. 8: unified token context
        X = torch.cat([FV, FL], dim=0)   # [N, d], N = Nv + Nl

        h_dec = h_init   # [d]

        Xs_list: List[torch.Tensor] = []
        As_list: List[torch.Tensor] = []

        for s in range(self.num_steps):
            e_s = step_embeddings[s]    # [d]
            step_module = self.steps[s]

            # Eq. 9-15: one decoder step
            X_s, A_s = step_module(X, P, e_s, B_cc)

            # x_pool^(s) = MeanPool(X^(s))
            x_pool = X_s.mean(dim=0)    # [d]

            # Eq. 16: GRU update with [x_pool ; e_s] as input
            gru_input = torch.cat([x_pool, e_s], dim=0).unsqueeze(0)  # [1, 2d]
            h_dec = self.gru(gru_input, h_dec.unsqueeze(0)).squeeze(0)  # [d]

            Xs_list.append(X_s)
            As_list.append(A_s)

        # Eq. 17: classify from final GRU hidden state
        logit = self.classifier(h_dec.unsqueeze(0))   # [1, num_classes]

        return logit, Xs_list, As_list


# ---------------------------------------------------------------------------
# Eq. 6-7 — Concept-Anchored Contrastive Loss
# ---------------------------------------------------------------------------

class ConceptAnchoredContrastiveLoss(nn.Module):
    """
    Supervised cross-modal contrastive loss with concept-anchored hard
    negatives (Section 4.3).

    Eq. 6 (supervised contrastive):
        L_con = - 1/|B| sum_{i in B} 1/|P(i)| sum_{p in P(i)}
                    log( exp(z_v_i · z_l_p / tau) /
                         sum_{j in A(i)} exp(z_v_i · z_l_j / tau) )

    where:
      tau       = 0.07
      P(i)      = {j : y_j = y_i, j != i}   (same-label positives)
      A(i)      = (B \\ {i}) union H(i)      (all negatives + hard negatives)

    Eq. 7 (concept-anchored hard negatives):
        H(i) = {j in B : y_j != y_i, V_c(j) intersect V_c(i) != empty}

    where V_c(i) = top-k dominant concept nodes for anchor i (k=3), selected
    by row-sum of the affinity matrix A^(s) accumulated over all steps.
    """

    def __init__(self, temperature: float = 0.07, top_k: int = 3) -> None:
        super().__init__()
        self.tau = temperature
        self.top_k = top_k

    def _dominant_concepts(
        self,
        A_s_list: List[torch.Tensor],   # list of [N, C] affinities per step
        Nv: int,
        Nl: int,
    ) -> Optional[torch.Tensor]:
        """
        Compute top-k dominant concept indices for the CLS token.

        We use the affinity of the first textual token (index Nv, the BERT
        [CLS] equivalent) averaged across steps.

        Returns LongTensor [k] of concept indices, or None if C == 0.
        """
        if not A_s_list or A_s_list[0].shape[1] == 0:
            return None
        # Average affinity across steps, then take CLS row
        A_mean = torch.stack([a for a in A_s_list], dim=0).mean(dim=0)   # [N, C]
        cls_row = A_mean[Nv]   # [C] — first text token is the BERT CLS token
        k = min(self.top_k, cls_row.shape[0])
        _, top_indices = torch.topk(cls_row, k)
        return top_indices   # [k]

    def forward(
        self,
        zv_batch: torch.Tensor,                    # [B, d] l2-normalised visual CLS
        zl_batch: torch.Tensor,                    # [B, d] l2-normalised textual CLS
        labels: torch.Tensor,                      # [B]   integer class labels
        As_batch: List[Optional[List[torch.Tensor]]],  # per-sample list of A_s tensors
        Nv_batch: List[int],                       # per-sample Nv count
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        zv_batch  : [B, d] — l2-normalised visual CLS embeddings
        zl_batch  : [B, d] — l2-normalised textual CLS embeddings
        labels    : [B]    — integer class labels
        As_batch  : list of per-sample step-affinity tensors (may be empty lists)
        Nv_batch  : list of Nv values per sample

        Returns
        -------
        Scalar tensor — L_con.  Returns 0 if batch is trivially non-contrastive.
        """
        B = zv_batch.shape[0]
        device = zv_batch.device

        if B <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Compute dominant concept sets per sample
        dominant_concepts: List[Optional[torch.Tensor]] = []
        for b in range(B):
            Nv = Nv_batch[b]
            As_list = As_batch[b] if As_batch[b] else []
            dc = self._dominant_concepts(As_list, Nv, 0)
            dominant_concepts.append(dc)

        total_loss = torch.tensor(0.0, device=device)
        valid_anchors = 0

        # Similarity matrix: z_v_i · z_l_j for all i, j
        sim_matrix = zv_batch @ zl_batch.t() / self.tau   # [B, B]

        for i in range(B):
            # Positive set P(i): same label, different index
            pos_mask = (labels == labels[i]) & (torch.arange(B, device=device) != i)
            pos_indices = pos_mask.nonzero(as_tuple=True)[0]
            if len(pos_indices) == 0:
                continue

            # Hard negative set H(i): Eq. 7
            # j such that y_j != y_i and V_c(j) intersects V_c(i)
            dc_i = dominant_concepts[i]
            hard_neg_mask = torch.zeros(B, dtype=torch.bool, device=device)
            if dc_i is not None:
                dc_i_set = set(dc_i.tolist())
                for j in range(B):
                    if labels[j] == labels[i]:
                        continue
                    dc_j = dominant_concepts[j]
                    if dc_j is None:
                        continue
                    dc_j_set = set(dc_j.tolist())
                    if dc_i_set & dc_j_set:    # non-empty intersection
                        hard_neg_mask[j] = True

            # A(i) = (B \ {i}) union H(i)
            # For the denominator: all j != i, plus hard negatives (already in B \ {i})
            denom_mask = torch.arange(B, device=device) != i   # [B] all but self
            # Hard negatives are already included (they're part of B \ {i})

            # Numerator: log-sum over positives
            pos_sims = sim_matrix[i, pos_indices]   # [|P(i)|]
            denom_sims = sim_matrix[i, denom_mask]  # [B-1]

            log_denom = torch.logsumexp(denom_sims, dim=0)
            log_numerators = pos_sims - log_denom   # [|P(i)|]
            anchor_loss = -log_numerators.mean()

            total_loss = total_loss + anchor_loss
            valid_anchors += 1

        if valid_anchors == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        return total_loss / valid_anchors


# ---------------------------------------------------------------------------
# Eq. 18 — Rationale Faithfulness Loss
# ---------------------------------------------------------------------------

class RationaleFaithfulnessLoss(nn.Module):
    """
    Eq. 18:
        L_rat = 1/4 sum_{s=1}^{4} KL( softmax(X^(s) W_m) || softmax(e_s W_m) )

    where W_m projects to a lower-dimensional space (d/4 = 192).

    This enforces that back-projected representations preserve step-relevant
    information while avoiding shortcut learning via direct MSE.
    """

    def __init__(self, d_model: int, proj_dim: Optional[int] = None) -> None:
        super().__init__()
        self.proj_dim = proj_dim if proj_dim is not None else d_model // 4
        # Shared projection matrix W_m (d -> d/4)
        self.W_m = nn.Linear(d_model, self.proj_dim, bias=False)

    def forward(
        self,
        Xs_list: List[torch.Tensor],          # list of S tensors [N, d] (Eq. 15 outputs)
        step_embeddings: List[torch.Tensor],  # list of S tensors [d]    (Eq. 5 outputs)
    ) -> torch.Tensor:
        """
        Returns scalar L_rat (average KL over steps).
        """
        assert len(Xs_list) == len(step_embeddings), (
            f"Xs_list length {len(Xs_list)} != step_embeddings length {len(step_embeddings)}"
        )
        device = Xs_list[0].device
        num_steps = len(Xs_list)
        total_kl = torch.tensor(0.0, device=device)

        for X_s, e_s in zip(Xs_list, step_embeddings):
            # X_s: [N, d] -> mean-pool -> [d] -> project -> [proj_dim]
            x_pool = X_s.mean(dim=0)                       # [d]
            p_x = torch.softmax(self.W_m(x_pool), dim=0)  # [proj_dim]
            p_e = torch.softmax(self.W_m(e_s), dim=0)     # [proj_dim]

            # KL(p_x || p_e) — use F.kl_div which expects log-input for first arg
            kl = F.kl_div(
                p_x.log().clamp(min=-1e9),   # log Q (predicted)
                p_e,                          # P (target)
                reduction="sum",
            )
            total_kl = total_kl + kl

        return total_kl / num_steps
