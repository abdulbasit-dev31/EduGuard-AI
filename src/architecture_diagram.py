"""Draw the SG-FusionNet diagram with tensor shapes traced from the saved model.

Run from the project root:  python -m src.architecture_diagram

Forward hooks record the real output shape of every stage of
saved_models/proposed/best_model.pt, so the shapes in the figure are
measured, not typed by hand. Outputs:
  experiments/figures/lab4_architecture.png
  experiments/lab4_architecture_shapes.csv   layer-by-layer shapes and parameters
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

from src.common import PATHS
from src.proposed_model import GROUP_SHORT_NAMES, count_parameters, load_proposed_checkpoint
from src.train_proposed import BEST_MODEL


TRACE_BATCH = 7  # an unusual size so the batch axis is easy to replace with "B"


def shape(tensor):
    dims = ["B" if i == 0 and d == TRACE_BATCH else str(d) for i, d in enumerate(tensor.shape)]
    return "[" + ", ".join(dims) + "]"


def params(module):
    return sum(p.numel() for p in module.parameters())


def trace(model, input_dim):
    """Record each stage's output shape with forward hooks."""
    captured = {}

    def hook(name):
        def store(_, __, output):
            captured[name] = output[0] if isinstance(output, tuple) else output
            if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
                captured[name + ".weights"] = output[1]
        return store

    handles = []
    named = dict(model.named_modules())
    for name in ("progress", "tokenizer", "blocks.0.attention", "blocks.0.ffn.0", "blocks.0", "blocks.1",
                 "token_norm", "dense_branch.stem", "dense_branch.block.1", "dense_branch.block",
                 "dense_branch", "fusion.gate", "fusion", "head"):
        if name in named:
            handles.append(named[name].register_forward_hook(hook(name)))
    for index, projection in enumerate(model.tokenizer.projections):
        handles.append(projection.register_forward_hook(hook(f"tokenizer.projections.{index}")))
    features = torch.randn(TRACE_BATCH, input_dim)
    with torch.inference_mode():
        logits, details = model(features, return_details=True)
    for handle in handles:
        handle.remove()
    captured["input"] = features
    captured["logits"] = logits
    captured["probabilities"] = logits.softmax(dim=1)
    return captured


def layer_table(model, config, captured):
    groups = config["group_names"]
    rows = [("Input", "Encoded student row (saved scaler + one-hot)", shape(captured["input"]), 0)]
    if config.get("progress"):
        rows.append(("Study progress", f"Append {len(config['progress']['names'])} ratios and differences "
                     "(no weights)", shape(captured["progress"]), 0))
    for index, name in enumerate(groups):
        projection = model.tokenizer.projections[index]
        rows.append((f"Tokenizer {index + 1}", f"{name}: Linear({projection.in_features} -> {projection.out_features})",
                     shape(captured[f"tokenizer.projections.{index}"]), params(projection)))
    rows.append(("Tokens", "Stack 8 group tokens", shape(captured["tokenizer"]), 0))
    rows.append(("CLS", "Prepend learnable CLS token", shape(captured["blocks.0"]), model.cls_token.numel()))
    for block in range(config["layers"]):
        prefix = f"blocks.{block}"
        module = model.blocks[block]
        if block == 0:
            rows.append((f"Block {block + 1} MHSA", f"{config['heads']} heads x {config['token_dim'] // config['heads']} dims, attention weights",
                         shape(captured["blocks.0.attention.weights"]), params(module.attention) + params(module.attention_norm)))
            rows.append((f"Block {block + 1} FFN", f"Linear({config['token_dim']} -> {config['ffn_multiplier'] * config['token_dim']}) GELU Linear",
                         shape(captured["blocks.0.ffn.0"]) + " hidden", params(module.ffn) + params(module.ffn_norm)))
        else:
            rows.append((f"Block {block + 1}", "MHSA + FFN, pre-LayerNorm, residual adds",
                         shape(captured[prefix]), params(module)))
    rows.append(("Readout", "LayerNorm, take CLS token", shape(captured["token_norm"][:, 0]), params(model.token_norm)))
    rows.append(("Dense stem", f"Linear({model.dense_branch.stem.in_features} -> {config['dense_width']})",
                 shape(captured["dense_branch.stem"]), params(model.dense_branch.stem)))
    rows.append(("Dense residual", f"LN, Linear({config['dense_width']} -> {2 * config['dense_width']}), GELU, Linear back, + skip",
                 shape(captured["dense_branch.block"]), params(model.dense_branch.block)))
    rows.append(("Dense projection", f"LN, Linear({config['dense_width']} -> {config['token_dim']})",
                 shape(captured["dense_branch"]), params(model.dense_branch.project)))
    rows.append(("Fusion gate", "g = sigmoid(W [z_att ; z_dense] + b)", shape(captured["fusion.gate"]), params(model.fusion)))
    rows.append(("Fused", "g * z_att + (1 - g) * z_dense", shape(captured["fusion"]), 0))
    rows.append(("Head", f"LN, Linear({config['token_dim']} -> {config['token_dim']}), GELU, Dropout, Linear(-> 3)",
                 shape(captured["head"]), params(model.head)))
    rows.append(("Output", "Softmax: P(Dropout, Enrolled, Graduate)", shape(captured["probabilities"]), 0))
    table = pd.DataFrame(rows, columns=["stage", "operation", "output_shape", "params"])
    if table["params"].sum() != count_parameters(model):
        raise ValueError("The layer table does not account for every parameter.")
    return table


def box(axis, x, y, width, height, title, body, face, edge, tag=None):
    axis.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                                  boxstyle="round,pad=0.25,rounding_size=1.2",
                                  facecolor=face, edgecolor=edge, linewidth=1.3))
    axis.text(x, y + height / 2 - 1.55, title, ha="center", va="top", fontsize=8.6,
              fontweight="bold", color="#172C42")
    axis.text(x, y + height / 2 - 4.0, body, ha="center", va="top", fontsize=7.3,
              color="#243B53", linespacing=1.35)
    if tag:
        # Ablation badge just above the top-right corner of the box.
        axis.text(x + width / 2, y + height / 2 + 0.75, tag, ha="right", va="bottom", fontsize=6.6,
                  color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="#B4443C", edgecolor="none"))


def arrow(axis, start, end, text=None):
    axis.annotate("", xy=end, xytext=start,
                  arrowprops=dict(arrowstyle="-|>", color="#4B5563", lw=1.2, shrinkA=0, shrinkB=0))
    if text:
        axis.text((start[0] + end[0]) / 2 + 0.8, (start[1] + end[1]) / 2, text, fontsize=7,
                  color="#7C2D12", ha="left", va="center", fontweight="bold")


def draw(config, captured, model, path):
    fig, axis = plt.subplots(figsize=(10.6, 9.4))
    axis.set(xlim=(0, 100), ylim=(0, 100))
    axis.axis("off")
    sizes = ", ".join(str(len(group)) for group in config["groups"])
    names = ", ".join(GROUP_SHORT_NAMES[name] for name in config["group_names"])
    d, heads, width = config["token_dim"], config["heads"], config["dense_width"]
    tokens = shape(captured["tokenizer"])
    with_cls = shape(captured["blocks.0"])
    attention = shape(captured["blocks.0.attention.weights"])
    hidden = shape(captured["blocks.0.ffn.0"])
    cls_out = shape(captured["token_norm"][:, 0])

    box(axis, 50, 97, 46, 5.2, "Raw student record: 36 UCI 697 fields",
        "", "#F3F4F6", "#9CA3AF")
    box(axis, 50, 88.6, 66, 6.0, "Saved Lab 3 preprocessor (saved_models/preprocessors/preprocessor.pkl)",
        f"27 scaled numeric + 102 one-hot columns  →  x {shape(captured['input'])}"
        + (f",  plus {len(config['progress']['names'])} study-progress values  →  {shape(captured['progress'])}"
           if config.get("progress") else ""), "#F3F4F6", "#9CA3AF")
    arrow(axis, (50, 94.4), (50, 91.6))

    # Attention branch.
    left, right = 29, 79
    box(axis, left, 76, 54, 9.6, "Branch 1 · Semantic group tokenizer (8 domain groups)",
        f"{names}\nn_g = {sizes} columns\n8 × Linear(n_g → {d})  →  tokens {tokens}", "#E6F4F1", "#0D6A64", tag="E: contiguous chunks")
    box(axis, left, 65.2, 54, 5.6, "Prepend learnable CLS token",
        f"{tokens} → {with_cls}", "#E6F4F1", "#0D6A64")
    box(axis, left, 52.2, 54, 13.4, f"Transformer encoder × {config['layers']} (pre-LayerNorm)",
        f"Multi-head self-attention: {heads} heads × {d // heads} dims\n"
        f"attention weights {attention}  (group-to-group interactions)\n"
        f"FFN: Linear {d} → {2 * d} (GELU) → {d}, hidden {hidden}\n"
        f"residual adds, dropout {config['dropout']:.2f}  →  {with_cls}",
        "#E6F4F1", "#0D6A64", tag="B: remove MHSA")
    box(axis, left, 38.6, 54, 5.6, "LayerNorm + CLS readout",
        f"z_att {cls_out}", "#E6F4F1", "#0D6A64")
    arrow(axis, (left, 85.6), (left, 80.8))
    arrow(axis, (left, 71.2), (left, 68.0))
    arrow(axis, (left, 62.4), (left, 58.9))
    arrow(axis, (left, 45.5), (left, 41.4))

    # Residual dense branch.
    box(axis, right, 76, 36, 7.0, "Branch 2 · Residual dense (global view)",
        f"Linear {model.dense_branch.stem.in_features} → {width}\n{shape(captured['dense_branch.stem'])}",
        "#EEF2FB", "#315EA8", tag="C: remove branch")
    box(axis, right, 61.5, 36, 12.0, "Pre-norm residual block",
        f"LN → Linear {width} → {2 * width} → GELU\n→ Dropout → Linear {2 * width} → {width}\n"
        f"+ skip connection\n{shape(captured['dense_branch.block'])}",
        "#EEF2FB", "#315EA8")
    box(axis, right, 47.0, 36, 7.0, "LayerNorm + projection",
        f"Linear {width} → {d}\nz_dense {shape(captured['dense_branch'])}", "#EEF2FB", "#315EA8")
    arrow(axis, (right, 85.6), (right, 79.5))
    arrow(axis, (right, 72.3), (right, 67.8))
    arrow(axis, (right, 55.3), (right, 50.8))

    box(axis, 50, 26.5, 70, 8.4, "Gated fusion (learned per student and channel)",
        f"g = σ(W [z_att ; z_dense] + b)  {shape(captured['fusion.gate'])}\n"
        f"z = g ⊙ z_att + (1 − g) ⊙ z_dense  →  {shape(captured['fusion'])}",
        "#FEF3E2", "#C36926", tag="C: remove gate")
    arrow(axis, (left, 35.6), (40, 30.9))
    arrow(axis, (right, 43.3), (62, 30.9))
    box(axis, 50, 15.4, 70, 6.6, "Classification head",
        f"LN → Linear {d} → {d} → GELU → Dropout → Linear {d} → 3    logits {shape(captured['head'])}",
        "#FEF3E2", "#C36926")
    arrow(axis, (50, 22.2), (50, 18.9))
    box(axis, 50, 5.2, 70, 6.6, f"Softmax → P(Dropout, Enrolled, Graduate)  {shape(captured['probabilities'])}",
        f"Training loss: ½ class-balanced focal (β = {config['class_balance_beta']}, γ = {config['focal_gamma']:g})"
        " + ½ agreement with 15 teacher networks",
        "#FDECEC", "#B4443C", tag="D: plain CE")
    arrow(axis, (50, 12.0), (50, 8.7))
    axis.text(1, 0.4, f"B = batch size (128 in training, 1 in inference). Total trainable parameters: "
              f"{count_parameters(model):,}. Shapes traced from best_model.pt with forward hooks.",
              fontsize=7, color="#486274")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    model, checkpoint = load_proposed_checkpoint(BEST_MODEL)
    config = checkpoint["config"]
    captured = trace(model, config["input_dim"])
    table = layer_table(model, config, captured)
    table.to_csv(PATHS["experiments"] / "lab4_architecture_shapes.csv", index=False)
    figures = PATHS["experiments"] / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    draw(config, captured, model, figures / "lab4_architecture.png")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
