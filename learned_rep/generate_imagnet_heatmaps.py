# ------------------------------------------------------------
# 1) Compute a per-patch class-relevance heatmap for a layer/head
# 2) Plot original image and the heatmap side by side
# 3) Loop over multiple examples from a target class
# ------------------------------------------------------------
import os
import numpy as np
import torch
from torch.nn import functional as F
import einops
from matplotlib import pyplot as plt
from PIL import Image
from datasets import load_dataset
from huggingface_hub import login
from tqdm.auto import tqdm

from prs_hook import hook_prs_logger  # your existing logger
import prs_hook as prs_hook_module
from utils.factory import create_model_and_transforms, get_tokenizer


# ---- Minimal monkey-patch: make PRSLogger.compute_mlps tolerant if mlps is a Tensor ----
if hasattr(prs_hook_module, "PRSLogger"):
    PRSLogger = prs_hook_module.PRSLogger

    @torch.no_grad()
    def _compute_mlps_safe(self, ret):
        mlps_attr = getattr(self, "mlps", None)
        if isinstance(mlps_attr, torch.Tensor):
            self.mlps = [mlps_attr.detach().cpu()]
        elif not isinstance(mlps_attr, list):
            self.mlps = []
        self.mlps.append(ret[:, 0].detach().cpu())  # [b, d]
        return ret

    # (Optional) do the same for attentions if needed
    if not hasattr(PRSLogger, "_patched"):
        PRSLogger.compute_mlps = _compute_mlps_safe
        PRSLogger._patched = True  # avoid double-patching

# Optional: let callers set this once and keep signatures minimal.
CLASS_EMBEDDING = None


def get_or_create_prs_logger(model, device):
    """
    Register PRS hooks only once per model. If already registered, reuse them.
    This prevents stacked hooks (which cause IndexError and shape explosions).
    """
    if hasattr(model, "_prs_logger") and model._prs_logger is not None:
        return model._prs_logger
    prs = hook_prs_logger(model, device)
    model._prs_logger = prs
    return prs


@torch.no_grad()
def head_response_map(model, image, layer: int, head: int, device=None, class_embedding=None, prs=None):
    """
    Returns a (1, H', W') numpy array: the per-patch class-relevance heatmap
    for a specific transformer layer/head, with *no cross-direction scaling*.

    IMPORTANT: we DO NOT re-register hooks here. We reuse an existing PRS logger
    (passed in or retrieved once via get_or_create_prs_logger).
    """
    if device is None:
        device = next(model.parameters()).device
    if class_embedding is None:
        if CLASS_EMBEDDING is None:
            raise ValueError(
                "class_embedding is None and CLASS_EMBEDDING is not set. "
                "Compute a normalized text embedding and pass it in, or set CLASS_EMBEDDING."
            )
        class_embedding = CLASS_EMBEDDING  # [1, D]
    class_embedding = F.normalize(class_embedding, dim=-1)

    # Hook ONCE, reuse each call; clear ONLY buffers/counters each iteration
    prs = prs or get_or_create_prs_logger(model, device)
    prs.reinit()

    # Forward with per-head spatial attention
    representation = model.encode_image(
        image.to(device),
        attn_method='head',
        normalize=False
    )
    attentions, mlps = prs.finalize(representation)  # attentions: [1, L, T, H, D]

    # Pull per-patch feature for the given layer/head and project onto class embedding
    per_patch_feat = attentions[0, layer, 1:, head, :]   # [T_patches, D]
    attn_map = per_patch_feat @ class_embedding.T        # [T_patches, 1]

    # Infer the patch grid size from T_patches (assume square grid)
    T_patches = attn_map.shape[0]
    N = int(np.sqrt(T_patches))
    assert N * N == T_patches, f"Non-square patch grid (T={T_patches})."
    attn_map = einops.rearrange(attn_map, '(B n m) C -> B C n m', B=1, n=N, m=N)  # [1, 1, N, N]

    # Upsample to image space using the model’s patch size (no cross-direction scaling)
    patch = model.visual.patch_size if isinstance(model.visual.patch_size, int) \
            else model.visual.patch_size[0]
    attn_map = F.interpolate(attn_map, scale_factor=patch, mode='bilinear')  # [1, 1, H', W']

    return attn_map[0].detach().cpu().float().numpy()  # -> [1, H', W']


def plot_image_and_heatmap(image_pil, heatmap, layer=None, head=None, source=None):
    """Plots the original image (left) and the heatmap (right) with a colorbar."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    # Left: original
    axs[0].imshow(image_pil)
    axs[0].set_title(f"Original ({source})" if source is not None else "Original")
    axs[0].axis('off')

    # Right: heatmap (no cross-direction normalization; use native min/max)
    im = axs[1].imshow(heatmap[0])  # [H', W']
    title = "Head response"
    if layer is not None and head is not None:
        title += f" • Layer {layer}, Head {head}"
    axs[1].set_title(title)
    axs[1].axis('off')
    cbar = fig.colorbar(im, ax=axs[1])
    cbar.set_label("Response")

    plt.show()


# %%
# ---- Auth + dataset load ----
login(os.environ["HUGGING_FACE_TOKEN"])
hf_token = os.environ["HUGGING_FACE_TOKEN"]
ds_name = "ILSVRC/imagenet-1k"
cache_dir = "./huggingface"
os.makedirs(cache_dir, exist_ok=True)
dataset = load_dataset(ds_name, cache_dir=cache_dir, token=hf_token, trust_remote_code=True)

# %%
# ---- Hyperparams / setup ----
# Use cuda:0 if you know it's available; otherwise fall back automatically.
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print(f">>> Using device: {device}")

pretrained = 'laion2b_s32b_b82k'
model_name = 'ViT-L-14'

# ---- Create model/transforms ONCE; move to device; eval mode ----
model, _, preprocess = create_model_and_transforms(model_name, pretrained=pretrained)
model = model.to(device).eval()

# ---- Register PRS hooks ONCE for this model; reuse them every iteration ----
prs = get_or_create_prs_logger(model, device)

# ---- Build tokenizer BEFORE using it; prepare class text and embedding ONCE ----
tokenizer = get_tokenizer(model_name)
lines = ['An image of an animal']  # customize as needed
texts = tokenizer(lines).to(device)

with torch.no_grad():
    class_embeddings = model.encode_text(texts)  # [1, D]
CLASS_EMBEDDING = F.normalize(class_embeddings, dim=-1)  # set the global used by the function

# %%
# --- pick multiple random examples from a specific class ---
class_ids = [207,16,0,13,15,17,18,20,26,157,208,217,222,250,270,321,326,336,337,389,392,395,444,626,676,751,852,862,880,991,993,994]
# class_ids = [0,13,15,17,18,20,26,157,208,217,222,250,270,321,326,336,337,389,392,395,444,626,676,751,852,862,880,991,993,994]
# class_ids = [207, 16]       # <- change this to any label id you want
num_examples = 10000       # <- how many examples to visualize
save_heatmaps = True

# ---- Choose layer/head ONCE ----
target_layer = 22
target_head  = 6

for class_id in class_ids:
    print("="*100)
    print(f"Working on class_id={class_id}")
    print("="*100)
    class_heatmaps = []
    # (optional) see the human-readable class name
    class_name = dataset["train"].features["label"].int2str(class_id)

    # Efficient batched filter to keep only the desired class
    def _is_target_class(batch, target=class_id):
        return [lbl == target for lbl in batch["label"]]

    subset = dataset["train"].filter(_is_target_class, batched=True)
    if len(subset) == 0:
        raise ValueError(f"No samples found for class_id={class_id}")



    # ---- Loop over random unique indices ----
    n = min(num_examples, len(subset))
    indices = range(n)
    print(f"Available examples: {len(subset)}, working on {n} examples")


    plot_results = False

    for i, idx in tqdm(enumerate(indices, start=1), total=n):
        # ---- Load + preprocess the image ----
        sample = subset[int(idx)]
        pil_image: Image.Image = sample["image"]
        image = preprocess(pil_image)[np.newaxis, :, :, :]  # [1, C, H, W]



        # ---- Compute the map (reuses same hooks; only reinitializes buffers) ----
        heatmap = head_response_map(
            model,
            image,
            target_layer,
            target_head,
            device=device,
            class_embedding=CLASS_EMBEDDING,
            prs=prs,  # pass the already-registered logger to avoid stacking hooks
        )
        class_heatmaps.append(heatmap)

        if plot_results:
            # replace negative values with 0
            heatmap[heatmap < 0] = 0
        # ---- Plot side-by-side ----
            plot_image_and_heatmap(
                pil_image,
                heatmap*100,
                layer=target_layer,
                head=target_head,
                source=f"ImageNet ({i}/{n})"
            )
    class_heatmaps = np.array(class_heatmaps)

    # save the heatmaps
    if save_heatmaps:
        base_path = f"./CLIP-DC/imagenet/L{target_layer}.H{target_head}/{class_id:04d}"
        os.makedirs(base_path, exist_ok=True)
        output_path = f"{base_path}/heatmaps.npy"
        np.save(output_path, class_heatmaps)
        print(f">>>> Saved heatmaps to: {output_path}\n\n")
        
    


