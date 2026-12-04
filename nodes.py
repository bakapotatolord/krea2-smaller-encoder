"""Krea 2 text encoding with Qwen3-VL-2B and a fitted per-tap feature projection to the 4B's 12-layer conditioning."""
import json
import numbers
from pathlib import Path

import torch
from safetensors import safe_open

import folder_paths

ADAPTER_FOLDER = "krea2_encoder_adapters"
ADAPTER_FORMAT = "potatoforge_krea2_encoder_projection_v1"
STUDENT_NAME, TEACHER_NAME = "qwen3vl_2b", "qwen3vl_4b"  # ComfyUI text-encoder names
STUDENT_WIDTH, TEACHER_WIDTH = 2048, 2560
# Krea 2's DiT unpacks 12 stacked 4B hidden states (comfy.text_encoders.krea2.KREA2_TAP_LAYERS).
TAPS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
KEYS = ("weight", "mean_in", "std_in", "mean_out", "std_out")
STUDENT_LAYERS = 28  # Qwen3-VL-2B; hidden state 28 is the final normalized output, 0 the embeddings

# Keep configured model paths and allow a local adapter without copying into ComfyUI.
# The models folder is created so users find it ready for the downloaded adapter.
(Path(folder_paths.models_dir) / ADAPTER_FOLDER).mkdir(parents=True, exist_ok=True)
if ADAPTER_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[ADAPTER_FOLDER] = ([], {".safetensors"})
folder_paths.add_model_folder_path(ADAPTER_FOLDER, str(Path(folder_paths.models_dir) / ADAPTER_FOLDER))
folder_paths.add_model_folder_path(ADAPTER_FOLDER, str(Path(__file__).resolve().parent / "adapters"))


def metadata_json(metadata, key):
    try:
        return json.loads(metadata[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Adapter metadata {key} is missing or not valid JSON.") from None


def load_adapter(path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != ADAPTER_FORMAT:
            raise ValueError("Select a Krea 2 encoder projection adapter, not a LoRA or text encoder.")
        if metadata_json(metadata, "taps") != TAPS:
            raise ValueError(f"Adapter taps must be {TAPS}.")
        sources = metadata_json(metadata, "sources")
        if (not isinstance(sources, list) or len(sources) != len(TAPS)
                or any(not isinstance(group, list) or not group for group in sources)
                or any(type(n) is not int or not 0 <= n <= STUDENT_LAYERS for group in sources for n in group)
                or any(len(set(group)) != len(group) for group in sources)):
            raise ValueError("Adapter sources must list distinct layer numbers in 0..28 for each of the 12 taps.")
        shapes = {}
        for tap, group in zip(TAPS, sources):
            width = STUDENT_WIDTH * len(group)  # source layers are concatenated in the listed order
            shapes.update({f"tap{tap}.weight": (width, TEACHER_WIDTH),
                           f"tap{tap}.mean_in": (width,), f"tap{tap}.std_in": (width,),
                           f"tap{tap}.mean_out": (TEACHER_WIDTH,), f"tap{tap}.std_out": (TEACHER_WIDTH,)})
        if set(handle.keys()) != set(shapes):
            raise ValueError("The adapter has missing or unsupported tensors.")
        for key, shape in shapes.items():
            if tuple(handle.get_slice(key).get_shape()) != shape:
                raise ValueError(f"Adapter tensor {key} must have shape {shape}.")
        tensors = {key: handle.get_tensor(key) for key in shapes}
    for key, value in tensors.items():
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Adapter tensor {key} must contain finite floating-point values.")
        if key.endswith((".std_in", ".std_out")) and not bool((value > 0).all()):
            raise ValueError("Adapter standard deviations must be positive.")
    # Student hidden-state indices to capture, ascending: ComfyUI returns requested layers in layer order.
    return {"sources": sources, "layers": sorted({n for group in sources for n in group}),
            "taps": [{name: tensors[f"tap{tap}.{name}"] for name in KEYS} for tap in TAPS]}


def project_tap(x, model):
    """One tap's prediction, as in the fit: CPU FP32 arithmetic, FP16 output rounding."""
    result = ((x - model["mean_in"]) / model["std_in"]) @ model["weight"].float()
    return (result * model["std_out"] + model["mean_out"]).half().float()


def template_end(token_row):
    """Index of the first kept token; the rule of comfy.text_encoders.krea2.Krea2TEModel.encode_token_weights."""
    end, count = -1, 0
    for i, pair in enumerate(token_row):
        if pair[0] == 151644 and count < 2:  # <|im_start|>
            end, count = i, count + 1
    if len(token_row) > end + 3 and token_row[end + 1][0] == 872 and token_row[end + 2][0] == 198:  # "user", "\n"
        end += 3
    return end


def project(features, token_row, adapter):
    """features: (1, len(adapter["layers"]), tokens, 2048) raw student states -> (1, tokens, 12 * 2560) conditioning."""
    layers = adapter["layers"]
    if features.ndim != 4 or features.shape[0] != 1 or features.shape[1:2] != (len(layers),) \
            or features.shape[-1] != STUDENT_WIDTH or features.shape[2] != len(token_row):
        raise ValueError(f"Expected {len(layers)} layers of {STUDENT_WIDTH}-wide features for each of {len(token_row)} tokens.")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("The text encoder returned non-finite features.")
    device = features.device
    features = features[:, :, template_end(token_row):].to(device="cpu", dtype=torch.float32)
    position = {layer: i for i, layer in enumerate(layers)}
    taps = []
    for tap_index, group, model in zip(TAPS, adapter["sources"], adapter["taps"]):
        x = torch.cat([features[0, position[n]] for n in group], dim=-1)  # (tokens, 2048 * len(group))
        tap = project_tap(x, model)
        if not bool(torch.isfinite(tap).all()):
            raise ValueError(f"The projected conditioning for tap {tap_index} contains non-finite values.")
        taps.append(tap)
    stacked = torch.stack(taps)[None]  # (1, 12, tokens, 2560)
    b, n, seq, h = stacked.shape
    result = stacked.permute(0, 2, 1, 3).reshape(b, seq, n * h)  # tap-major per token, like Krea2TEModel
    return result.to(device)


class Krea2ProjectedCLIP:
    """Keep the adapter on this CLIP branch, including across downstream clones."""

    def __init__(self, clip, adapter, template):
        self._clip = clip
        self._adapter = adapter
        self._template = template

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._clip, name)

    def clone(self, *args, **kwargs):
        return type(self)(self._clip.clone(*args, **kwargs), self._adapter, self._template)

    def tokenize(self, text, return_word_ids=False, **kwargs):
        images = kwargs.get("images")
        if (images is not None and len(images) > 0) or kwargs.get("image") is not None:
            raise ValueError("Image inputs are not supported with the Krea 2 smaller encoder adapter.")
        # The 2B and 4B tokenizers are identical, so the 2B's own tokenizer with Krea 2's template gives the 4B's tokens.
        kwargs.setdefault("llama_template", self._template)
        return self._clip.tokenize(text, return_word_ids=return_word_ids, **kwargs)

    def _token_row(self, tokens):
        row = tokens[self._clip.cond_stage_model.clip_name][0]
        if any(not isinstance(pair[0], numbers.Integral) for pair in row):
            raise ValueError("Only plain text prompts are supported (no embeddings or images).")
        return row

    def _encode(self, method, *args, **kwargs):
        """Run an encode that returns the adapter's raw student layers, then restore the CLIP's own options."""
        stage = self._clip.cond_stage_model
        inner = getattr(stage, stage.clip)
        layers = self._adapter["layers"]
        defaults, layer_idx = inner.options_default, self._clip.layer_idx
        # Comfy resets options and reapplies them when setting the execution device. A layer list makes the encoder
        # return (1, len(layers), tokens, 2048) in ascending layer order, unnormalized (layer_norm_hidden_state=False).
        try:
            inner.options_default = (layers, None, defaults[2])
            self._clip.clip_layer(None)
            return method(*args, **kwargs)
        finally:
            inner.options_default = defaults
            self._clip.clip_layer(layer_idx)
            stage.reset_clip_options()

    def _finish(self, cond, metadata, row):
        """Project the cond and strip the attention mask as Krea2TEModel does. pooled_output stays as the 2B returned it
        (None): Krea 2's DiT takes only c_crossattn (comfy.model_base.Krea2.extra_conds), no pooled/y input."""
        start = template_end(row)
        if "attention_mask" in metadata:
            mask = metadata["attention_mask"][:, start:]
            if bool(mask.all()):
                del metadata["attention_mask"]
            else:
                metadata["attention_mask"] = mask
        return project(cond, row, self._adapter)

    @torch.inference_mode()
    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        row = self._token_row(tokens)
        encoded = self._encode(self._clip.encode_from_tokens, tokens, return_pooled=return_pooled, return_dict=True)
        cond = encoded.pop("cond")
        encoded["cond"] = self._finish(cond, encoded, row)
        if return_dict:
            return encoded
        if return_pooled:
            return encoded["cond"], encoded["pooled_output"]
        return encoded["cond"]

    @torch.inference_mode()
    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        row = self._token_row(tokens)
        conditions = self._encode(self._clip.encode_from_tokens_scheduled, tokens, unprojected=unprojected,
                                  add_dict={} if add_dict is None else add_dict, show_pbar=show_pbar)
        return [[self._finish(cond, metadata, row), metadata] for cond, metadata in conditions]


class Krea2SmallerEncoderAdapter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "adapter_name": (folder_paths.get_filename_list(ADAPTER_FOLDER),),
        }}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "apply"
    CATEGORY = "conditioning/Krea 2"
    DESCRIPTION = "Prepare Qwen3-VL-2B with a Krea 2 adapter before normal CLIP Text Encode."

    def apply(self, clip, adapter_name):
        if isinstance(clip, Krea2ProjectedCLIP):
            raise ValueError("This CLIP already has a Krea 2 encoder adapter. Use one adapter per CLIP branch.")
        name = getattr(clip.cond_stage_model, "clip_name", None)
        if name == TEACHER_NAME:
            raise ValueError("This is already Krea 2's own Qwen3-VL-4B encoder; it does not need the adapter.")
        if name != STUDENT_NAME:
            raise ValueError("Load Qwen3-VL-2B as the CLIP input (Load CLIP type krea2).")
        try:
            from comfy.text_encoders.krea2 import KREA2_TEMPLATE
        except ImportError:
            raise ValueError("Update ComfyUI: Krea 2 support is required.") from None
        adapter = load_adapter(folder_paths.get_full_path_or_raise(ADAPTER_FOLDER, adapter_name))
        stage = clip.cond_stage_model
        layers = getattr(stage, stage.clip).num_layers
        if adapter["layers"][-1] > layers:
            raise ValueError(f"The adapter needs layer {adapter['layers'][-1]}, but the encoder has {layers} layers.")
        return (Krea2ProjectedCLIP(clip.clone(), adapter, KREA2_TEMPLATE),)


NODE_CLASS_MAPPINGS = {"Krea2SmallerEncoderAdapter": Krea2SmallerEncoderAdapter}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2SmallerEncoderAdapter": "Krea 2 Smaller Encoder Adapter"}
