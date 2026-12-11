"""Module 4: EduGuard SG-FusionNet, the proposed Lab 4 architecture.

SG-FusionNet (Semantic-Group attention Fusion Network) predicts Dropout,
Enrolled or Graduate from the 129 encoded columns produced by the saved Lab 3
preprocessor. It answers three findings of the Lab 3 gap analysis:

1. Feature order is arbitrary for the 1D-CNN.  The tokenizer instead groups
   the columns by meaning (semester 1, semester 2, finances, family, ...) and
   projects every group to one token. Multi-head self-attention then learns
   input-dependent interactions between groups, for example weak second
   semester results combined with unpaid tuition.
2. A global view is still useful and gradients need a short path.  A residual
   dense branch reads all 129 columns at once, and a learned sigmoid gate fuses
   it with the attention branch per student and per channel.
3. Enrolled is the minority class.  Training uses a class-balanced focal loss
   (see src/losses.py), not plain cross-entropy.

The ablation switches (use_attention, use_dense_branch, grouping) let
src/ablation_study.py remove one component at a time. This file defines the
network only. It never reads the dataset, so src/inference.py can import it.
"""

import numpy as np
import torch
from torch import nn


ARCHITECTURE = "EduGuard SG-FusionNet"

# Every raw UCI 697 predictor belongs to exactly one semantic group.
SEMANTIC_GROUPS = {
    "Semester 1 academics": [
        "Curricular units 1st sem (credited)",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 1st sem (without evaluations)",
    ],
    "Semester 2 academics": [
        "Curricular units 2nd sem (credited)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Curricular units 2nd sem (without evaluations)",
    ],
    "Prior education": [
        "Previous qualification",
        "Previous qualification (grade)",
        "Admission grade",
    ],
    "Financial status": [
        "Debtor",
        "Tuition fees up to date",
        "Scholarship holder",
        "Displaced",
    ],
    "Demographics": [
        "Gender",
        "Age at enrollment",
        "Marital status",
        "Nacionality",
        "International",
        "Educational special needs",
    ],
    "Enrollment pathway": [
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
    ],
    "Family background": [
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ],
    "Macroeconomy": [
        "Unemployment rate",
        "Inflation rate",
        "GDP",
    ],
}
GROUP_SHORT_NAMES = {
    "Semester 1 academics": "Sem-1",
    "Semester 2 academics": "Sem-2",
    "Prior education": "Prior edu.",
    "Financial status": "Financial",
    "Demographics": "Demographic",
    "Enrollment pathway": "Enrollment",
    "Family background": "Family",
    "Macroeconomy": "Macro-econ.",
}

# Ablation variants. Each one changes exactly one factor relative to A.
VARIANTS = {
    "A_full": {
        "label": "(A) Full SG-FusionNet",
        "removed": "Nothing (reference)",
        "use_attention": True, "use_dense_branch": True,
        "grouping": "semantic", "loss": "cb_focal",
    },
    "B_no_attention": {
        "label": "(B) w/o multi-head self-attention",
        "removed": "Primary: MHSA token mixing replaced by a static linear mixer",
        "use_attention": False, "use_dense_branch": True,
        "grouping": "semantic", "loss": "cb_focal",
    },
    "C_no_dense_fusion": {
        "label": "(C) w/o residual dense branch + gated fusion",
        "removed": "Secondary: residual dense branch and fusion gate",
        "use_attention": True, "use_dense_branch": False,
        "grouping": "semantic", "loss": "cb_focal",
    },
    "D_plain_ce": {
        "label": "(D) w/o class-balanced focal loss",
        "removed": "Training: CB-Focal loss reverted to plain cross-entropy",
        "use_attention": True, "use_dense_branch": True,
        "grouping": "semantic", "loss": "ce",
    },
    "E_no_semantic_groups": {
        "label": "(E) w/o domain feature grouping",
        "removed": "Tokenizer: 8 semantic groups replaced by 8 contiguous column chunks",
        "use_attention": True, "use_dense_branch": True,
        "grouping": "contiguous", "loss": "cb_focal",
    },
}


def encoded_feature_owners(schema):
    """Return the raw feature that produced each encoded column."""
    owners = []
    for name in schema["encoded_features"]:
        kind, _, rest = name.partition("__")
        if kind == "numeric":
            owner = rest
        elif kind == "nominal":
            matches = [raw for raw in schema["nominal_features"] if rest.startswith(raw + "_")]
            if len(matches) != 1:
                raise ValueError(f"Cannot map encoded column {name!r} to one raw feature.")
            owner = matches[0]
        else:
            raise ValueError(f"Unexpected encoded column {name!r}.")
        if owner not in schema["raw_features"]:
            raise ValueError(f"Encoded column {name!r} has no raw source.")
        owners.append(owner)
    return owners


def feature_groups(schema, grouping="semantic"):
    """Return group names and the encoded column indices in each group."""
    owners = encoded_feature_owners(schema)
    if grouping == "semantic":
        members = [raw for group in SEMANTIC_GROUPS.values() for raw in group]
        if sorted(members) != sorted(schema["raw_features"]):
            raise ValueError("Every raw feature must belong to exactly one semantic group.")
        position = {raw: index for index, group in enumerate(SEMANTIC_GROUPS.values()) for raw in group}
        groups = [[] for _ in SEMANTIC_GROUPS]
        for column, owner in enumerate(owners):
            groups[position[owner]].append(column)
        names = list(SEMANTIC_GROUPS)
    elif grouping == "contiguous":
        # Ablation E keeps the token count but ignores what the columns mean.
        chunks = np.array_split(np.arange(len(owners)), len(SEMANTIC_GROUPS))
        groups = [chunk.tolist() for chunk in chunks]
        names = [f"Columns {chunk[0]}-{chunk[-1]}" for chunk in chunks]
    else:
        raise ValueError(f"Unknown grouping {grouping!r}.")
    if sorted(column for group in groups for column in group) != list(range(len(owners))):
        raise ValueError("Groups must partition the encoded columns.")
    return names, groups


class GroupTokenizer(nn.Module):
    """Project each feature group with its own linear layer to one token."""

    def __init__(self, groups, dim):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(len(group), dim) for group in groups)
        for index, group in enumerate(groups):
            self.register_buffer(
                f"columns_{index}", torch.tensor(group, dtype=torch.long), persistent=False
            )

    def forward(self, features):
        tokens = [
            projection(features.index_select(1, getattr(self, f"columns_{index}")))
            for index, projection in enumerate(self.projections)
        ]
        return torch.stack(tokens, dim=1)


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product attention that also returns its weights for XAI."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError("token_dim must be divisible by heads.")
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).view(batch, length, 3, self.heads, dim // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        weights = ((query @ key.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        mixed = (self.dropout(weights) @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.out(mixed), weights


class TransformerBlock(nn.Module):
    """Pre-norm encoder block. Without attention only the token-wise FFN remains."""

    def __init__(self, dim, heads, ffn_multiplier, dropout, attention_dropout, use_attention):
        super().__init__()
        self.use_attention = use_attention
        if use_attention:
            self.attention_norm = nn.LayerNorm(dim)
            self.attention = MultiHeadSelfAttention(dim, heads, attention_dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_multiplier * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_multiplier * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens):
        weights = None
        if self.use_attention:
            mixed, weights = self.attention(self.attention_norm(tokens))
            tokens = tokens + self.dropout(mixed)
        tokens = tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))
        return tokens, weights


class ResidualDenseBranch(nn.Module):
    """Global view of all encoded columns with one pre-norm residual block."""

    def __init__(self, input_dim, width, dim, dropout):
        super().__init__()
        self.stem = nn.Linear(input_dim, width)
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))

    def forward(self, features):
        hidden = self.stem(features)
        hidden = hidden + self.block(hidden)
        return self.project(hidden)


class GatedFusion(nn.Module):
    """Per-channel sigmoid gate: g * attention_view + (1 - g) * dense_view."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(2 * dim, dim)

    def forward(self, attention_view, dense_view):
        gate = torch.sigmoid(self.gate(torch.cat([attention_view, dense_view], dim=1)))
        return gate * attention_view + (1 - gate) * dense_view, gate


class SGFusionNet(nn.Module):
    def __init__(
        self, input_dim, groups, outputs=3, token_dim=32, heads=4, layers=2,
        ffn_multiplier=2, dense_width=64, dropout=0.1, attention_dropout=0.1,
        use_attention=True, use_dense_branch=True,
    ):
        super().__init__()
        self.use_attention = use_attention
        self.tokenizer = GroupTokenizer(groups, token_dim)
        if use_attention:
            self.cls_token = nn.Parameter(torch.empty(1, 1, token_dim))
            nn.init.normal_(self.cls_token, std=0.02)
        else:
            # Ablation B: cross-group mixing is static, not input-dependent.
            self.static_mixer = nn.Linear(len(groups) * token_dim, token_dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(token_dim, heads, ffn_multiplier, dropout, attention_dropout, use_attention)
            for _ in range(layers)
        )
        self.token_norm = nn.LayerNorm(token_dim)
        if use_dense_branch:
            self.dense_branch = ResidualDenseBranch(input_dim, dense_width, token_dim, dropout)
            self.fusion = GatedFusion(token_dim)
        else:
            self.dense_branch = None
            self.fusion = None
        self.head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, outputs),
        )

    def forward(self, features, return_details=False):
        tokens = self.tokenizer(features)                                  # [B, G, d]
        if self.use_attention:
            cls = self.cls_token.expand(len(features), -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)                       # [B, G + 1, d]
        attention_maps = []
        for block in self.blocks:
            tokens, weights = block(tokens)
            if weights is not None:
                attention_maps.append(weights)                             # [B, H, G + 1, G + 1]
        tokens = self.token_norm(tokens)
        if self.use_attention:
            group_view = tokens[:, 0]                                      # CLS readout [B, d]
        else:
            group_view = self.static_mixer(tokens.flatten(1))              # [B, d]
        gate = None
        if self.dense_branch is not None:
            fused, gate = self.fusion(group_view, self.dense_branch(features))
        else:
            fused = group_view
        logits = self.head(fused)                                          # [B, 3]
        if return_details:
            return logits, {"attention": attention_maps, "gate": gate}
        return logits


def attention_rollout(attention_maps):
    """Attention rollout (Abnar & Zuidema, 2020): CLS relevance of each group token."""
    if not attention_maps:
        raise ValueError("This variant has no attention layers.")
    rollout = None
    for weights in attention_maps:
        averaged = weights.mean(dim=1)
        identity = torch.eye(averaged.shape[-1], dtype=averaged.dtype, device=averaged.device)
        averaged = 0.5 * averaged + 0.5 * identity
        averaged = averaged / averaged.sum(dim=-1, keepdim=True)
        rollout = averaged if rollout is None else averaged @ rollout
    relevance = rollout[:, 0, 1:]
    return relevance / relevance.sum(dim=-1, keepdim=True)


def model_config(schema, settings, variant="A_full"):
    """Everything needed to rebuild the network, stored inside each checkpoint."""
    spec = VARIANTS[variant]
    names, groups = feature_groups(schema, spec["grouping"])
    return {
        "architecture": ARCHITECTURE,
        "variant": variant,
        "input_dim": int(schema["input_dim"]),
        "outputs": len(schema["class_order"]),
        "group_names": names,
        "groups": groups,
        "grouping": spec["grouping"],
        "token_dim": int(settings["token_dim"]),
        "heads": int(settings["heads"]),
        "layers": int(settings["layers"]),
        "ffn_multiplier": int(settings["ffn_multiplier"]),
        "dense_width": int(settings["dense_width"]),
        "dropout": float(settings["dropout"]),
        "attention_dropout": float(settings["attention_dropout"]),
        "use_attention": spec["use_attention"],
        "use_dense_branch": spec["use_dense_branch"],
        "loss": spec["loss"],
        "focal_gamma": float(settings["focal_gamma"]),
        "class_balance_beta": float(settings["class_balance_beta"]),
    }


def build_proposed_model(config):
    return SGFusionNet(
        input_dim=config["input_dim"], groups=config["groups"], outputs=config["outputs"],
        token_dim=config["token_dim"], heads=config["heads"], layers=config["layers"],
        ffn_multiplier=config["ffn_multiplier"], dense_width=config["dense_width"],
        dropout=config["dropout"], attention_dropout=config["attention_dropout"],
        use_attention=config["use_attention"], use_dense_branch=config["use_dense_branch"],
    )


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def load_proposed_checkpoint(path):
    """Rebuild a saved SG-FusionNet in evaluation mode from its .pt file only."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("config", {}).get("architecture") != ARCHITECTURE:
        raise ValueError(f"{path} is not an {ARCHITECTURE} checkpoint.")
    model = build_proposed_model(data["config"])
    model.load_state_dict(data["state_dict"], strict=True)
    return model.eval(), data
