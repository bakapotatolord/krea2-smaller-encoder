"""Run with an existing Python that has Torch and safetensors; no ComfyUI needed."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
folders = types.ModuleType("folder_paths")
models = tempfile.TemporaryDirectory(prefix="krea2-models-")  # the node creates its adapter folder here
folders.models_dir = models.name
folders.folder_names_and_paths = {}
folders.add_model_folder_path = lambda name, path: folders.folder_names_and_paths[name][0].append(path)
folders.get_filename_list = lambda name: ["pilot.safetensors"]
folders.get_full_path_or_raise = lambda name, file: file
spec = importlib.util.spec_from_file_location("krea2_nodes_under_test", ROOT / "nodes.py")
node = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"folder_paths": folders}):
    spec.loader.exec_module(node)

SOURCES = [[2], [4], [6], [9], [11], [13], [16], [18], [20], [23], [25], [27]]
LAYERS = [2, 4, 6, 9, 11, 13, 16, 18, 20, 23, 25, 27]
IM_START, USER, NL = 151644, 872, 198
# system turn, user opening, two prompt tokens, assistant suffix: the first 3 + 3 template tokens are stripped
IDS = [IM_START, 8948, NL, 5, 6, 151645, NL, IM_START, USER, NL, 11, 12, 151645, NL, IM_START, 77091, NL]
START = 10
TOKENS = {"qwen3vl_2b": [[(i, 1.) for i in IDS]]}


def metadata(sources=SOURCES):
    return {"format": node.ADAPTER_FORMAT, "taps": json.dumps(node.TAPS), "sources": json.dumps(sources),
            "source_semantics": "raw hidden states", "prefix_strip": "unused by the node"}


def tensors(sources=SOURCES):
    result = {}
    for tap, group in zip(node.TAPS, sources):
        width = 2048 * len(group)
        result.update({f"tap{tap}.weight": torch.zeros(width, 2560, dtype=torch.float16),
                       f"tap{tap}.mean_in": torch.zeros(width), f"tap{tap}.std_in": torch.ones(width),
                       f"tap{tap}.mean_out": torch.zeros(2560), f"tap{tap}.std_out": torch.ones(2560)})
    return result


def selecting_adapter(sources=SOURCES):
    """In-memory adapter: output feature j of tap k is input feature 0 of the k-th source layer (j = source index)."""
    adapter = {"sources": sources, "taps": [], "layers": sorted({n for group in sources for n in group})}
    for tap, group in zip(node.TAPS, sources):
        width = 2048 * len(group)
        model = {"weight": torch.zeros(width, 2560, dtype=torch.float16), "mean_in": torch.zeros(width),
                 "std_in": torch.ones(width), "mean_out": torch.zeros(2560), "std_out": torch.ones(2560)}
        for index in range(len(group)):
            model["weight"][index * 2048, index] = 1
        adapter["taps"].append(model)
    return adapter


class FakeClip:
    """Mimics the generic Qwen3-VL-2B CLIP: a layer list gives (1, len, tokens, 2048) states and a full attention mask."""

    def __init__(self, fail=False, name="qwen3vl_2b"):
        self.layer_idx = None
        self.fail = fail
        self.schedule = False
        self.mask = None
        self.tokenizer_options = {"base": 1}
        self.tokenize_calls = []
        self.patcher = types.SimpleNamespace(patches={})
        inner = types.SimpleNamespace(layer="hidden", options_default=("hidden", -1, True), num_layers=28)
        self.cond_stage_model = types.SimpleNamespace(clip_name=name, clip="encoder", encoder=inner)
        self.cond_stage_model.reset_clip_options = lambda: setattr(inner, "layer", inner.options_default[0])

    def tokenize(self, text, return_word_ids=False, **kwargs):
        assert text == "hello"
        self.tokenize_calls.append((return_word_ids, kwargs))
        return TOKENS

    def clone(self, *args, **kwargs):
        cloned = copy.copy(self)
        cloned.patcher = copy.deepcopy(self.patcher)
        return cloned

    def clip_layer(self, index):
        self.layer_idx = index

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        inner = self.cond_stage_model.encoder
        assert tokens == TOKENS and return_dict and self.layer_idx is None
        assert inner.options_default[0] == LAYERS
        self.cond_stage_model.reset_clip_options()
        assert inner.layer == LAYERS
        if self.fail:
            raise RuntimeError("encoder failure")
        count = len(IDS)
        cond = torch.zeros(1, len(LAYERS), count, 2048)
        for u, layer in enumerate(LAYERS):  # feature 0 identifies layer and token
            cond[0, u, :, 0] = layer * 10 + torch.arange(count)
        mask = torch.ones(1, count, dtype=torch.long) if self.mask is None else self.mask
        return {"cond": cond, "pooled_output": None, "attention_mask": mask}

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        encoded = self.encode_from_tokens(tokens, return_dict=True)
        features = encoded.pop("cond")
        return [[features.clone(), {**encoded, **add_dict, "clip_start_percent": i * .5,
                                   "clip_end_percent": (i + 1) * .5, "hooks": "existing_hooks"}]
                for i in range(2 if self.schedule else 1)]


class NodeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="krea2-node-test-")
        cls.path = Path(cls.temp.name) / "adapter.safetensors"
        save_file(tensors(), cls.path, metadata=metadata())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def apply(self, clip, path=None):
        krea2 = types.ModuleType("comfy.text_encoders.krea2")
        krea2.KREA2_TEMPLATE = "TEMPLATE {}"
        with patch.dict(sys.modules, {"comfy.text_encoders.krea2": krea2}):
            return node.Krea2SmallerEncoderAdapter().apply(clip, str(path or self.path))[0]

    def selecting(self, clip):
        adapted = self.apply(clip)
        adapted._adapter = selecting_adapter()
        return adapted

    def assert_restored(self, clip):
        self.assertIsNone(clip.layer_idx)
        self.assertEqual(clip.cond_stage_model.encoder.layer, "hidden")
        self.assertEqual(clip.cond_stage_model.encoder.options_default, ("hidden", -1, True))

    def test_node_metadata_and_load(self):
        self.assertEqual(node.Krea2SmallerEncoderAdapter.RETURN_TYPES, ("CLIP",))
        self.assertEqual(node.Krea2SmallerEncoderAdapter.CATEGORY, "conditioning/Krea 2")
        self.assertEqual(node.NODE_DISPLAY_NAME_MAPPINGS["Krea2SmallerEncoderAdapter"], "Krea 2 Smaller Encoder Adapter")
        self.assertNotIn("text", node.Krea2SmallerEncoderAdapter.INPUT_TYPES()["required"])
        adapter = node.load_adapter(self.path)
        self.assertEqual(adapter["sources"], SOURCES)
        self.assertEqual(len(adapter["taps"]), 12)
        self.assertEqual(adapter["layers"], LAYERS)

    def test_multi_source_taps_load_with_wide_inputs(self):
        sources = [[2, 4], [4], [6], [9], [11], [13], [16], [18], [20], [23], [25], [27, 2, 4]]
        path = Path(self.temp.name) / "multi.safetensors"
        save_file(tensors(sources), path, metadata=metadata(sources))
        adapter = node.load_adapter(path)
        self.assertEqual(adapter["taps"][0]["weight"].shape, (4096, 2560))
        self.assertEqual(adapter["taps"][11]["std_in"].shape, (6144,))
        self.assertEqual(adapter["layers"], LAYERS)  # ascending union

    def test_rejects_incompatible_files(self):
        path = Path(self.temp.name) / "bad.safetensors"
        good = tensors()
        for name, meta in (("no metadata", {}), ("lora", {**metadata(), "format": "lora"}),
                           ("taps", {**metadata(), "taps": json.dumps(node.TAPS[:-1])}),
                           ("taps json", {**metadata(), "taps": "nope"}),
                           ("missing sources", {k: v for k, v in metadata().items() if k != "sources"}),
                           ("short sources", {**metadata(), "sources": json.dumps(SOURCES[:-1])}),
                           ("empty group", {**metadata(), "sources": json.dumps(SOURCES[:-1] + [[]])}),
                           ("repeated layer", {**metadata(), "sources": json.dumps(SOURCES[:-1] + [[2, 2]])}),
                           ("negative layer", {**metadata(), "sources": json.dumps(SOURCES[:-1] + [[-1]])}),
                           ("layer above 28", {**metadata(), "sources": json.dumps(SOURCES[:-1] + [[29]])}),
                           ("float layer", {**metadata(), "sources": json.dumps(SOURCES[:-1] + [[2.5]])})):
            with self.subTest(name):
                save_file(good, path, metadata=meta)
                with self.assertRaises(ValueError):
                    node.load_adapter(path)

    def test_rejects_bad_tensors(self):
        path = Path(self.temp.name) / "bad.safetensors"
        nan = torch.zeros(2560)
        nan[0] = float("nan")
        for name, change in (("shape", {"tap5.weight": torch.zeros(2048, 2559, dtype=torch.float16)}),
                             ("one source too wide", {"tap5.mean_in": torch.zeros(4096), "tap5.std_in": torch.ones(4096)}),
                             ("zero std_in", {"tap8.std_in": torch.zeros(2048)}),
                             ("zero std_out", {"tap8.std_out": torch.zeros(2560)}),
                             ("nan", {"tap11.mean_out": nan}),
                             ("int8", {"tap2.weight": torch.zeros(2048, 2560, dtype=torch.int8)}),
                             ("extra", {"extra": torch.zeros(1)})):
            with self.subTest(name):
                save_file({**tensors(), **change}, path, metadata=metadata())
                with self.assertRaises(ValueError):
                    node.load_adapter(path)
        save_file({k: v for k, v in tensors().items() if k != "tap2.weight"}, path, metadata=metadata())
        with self.assertRaises(ValueError):
            node.load_adapter(path)

    def test_prediction_formula(self):
        gen = torch.Generator().manual_seed(23)
        model = {"weight": (torch.randn(2048, 2560, generator=gen) * .01).half(),
                 "mean_in": torch.randn(2048, generator=gen), "std_in": torch.rand(2048, generator=gen) + .5,
                 "mean_out": torch.randn(2560, generator=gen), "std_out": torch.rand(2560, generator=gen) + .5}
        x = torch.randn(7, 2048, generator=gen)
        expected = ((x - model["mean_in"]) / model["std_in"]) @ model["weight"].float()
        expected = (expected * model["std_out"] + model["mean_out"]).half().float()
        self.assertTrue(torch.equal(node.project_tap(x, model), expected))

    def test_template_end_follows_krea2_rule(self):
        row = lambda ids: [(i, 1.) for i in ids]  # noqa: E731
        self.assertEqual(node.template_end(row(IDS)), START)
        # a prompt starting with "\n" merges with the template's "\n" into token 271: only the im_start is skipped
        merged = [IM_START, 8948, NL, 5, 6, 151645, NL, IM_START, USER, 271, 12, 151645, NL, IM_START, 77091, NL]
        self.assertEqual(node.template_end(row(merged)), 7)
        self.assertEqual(node.template_end(row([IM_START, USER, NL])), 0)  # too short for the +3 rule

    def test_projection_strips_prefix_and_flattens_tap_major(self):
        adapter = selecting_adapter()
        count = len(IDS)
        features = torch.zeros(1, 12, count, 2048)
        for u, layer in enumerate(LAYERS):
            features[0, u, :, 0] = layer * 10 + torch.arange(count)
        out = node.project(features, TOKENS["qwen3vl_2b"][0], adapter)
        self.assertEqual(tuple(out.shape), (1, count - START, 12 * 2560))
        self.assertEqual(out.dtype, torch.float32)
        for token in range(count - START):
            for k, layer in enumerate(LAYERS):  # element [token, k * 2560 + 0] is tap k of that token
                self.assertEqual(out[0, token, k * 2560].item(), layer * 10 + START + token)

    def test_multi_source_inputs_are_concatenated_in_listed_order(self):
        sources = [[27, 2, 4]] + SOURCES[1:]
        adapter = selecting_adapter(sources)
        layers = adapter["layers"]
        self.assertEqual(layers, LAYERS)
        features = torch.zeros(1, 12, len(IDS), 2048)
        for u, layer in enumerate(layers):
            features[0, u, :, 0] = layer
        out = node.project(features, TOKENS["qwen3vl_2b"][0], adapter)[0, 0]
        self.assertEqual(out[:3].tolist(), [27., 2., 4.])  # output j reads the j-th listed source of tap 0

    def test_project_rejects_bad_features(self):
        adapter, row = selecting_adapter(), TOKENS["qwen3vl_2b"][0]
        good = torch.zeros(1, 12, len(IDS), 2048)
        for features in (good[:, :11], good[..., :2047], good[:, :, :-1], good[0], torch.full_like(good, float("nan"))):
            with self.assertRaises(ValueError):
                node.project(features, row, adapter)

    def test_node_returns_clip_and_normal_encode_projects(self):
        clip = FakeClip()
        adapted = self.selecting(clip)
        self.assertIsNot(adapted._clip, clip)
        tokens = adapted.tokenize("hello")
        self.assertEqual(tokens, TOKENS)
        cond, extra = adapted.encode_from_tokens_scheduled(tokens)[0]
        self.assertEqual(tuple(cond.shape), (1, len(IDS) - START, 30720))
        self.assertEqual(cond[0, 1, 0].item(), 2 * 10 + START + 1)
        self.assertEqual(cond[0, 1, 11 * 2560].item(), 27 * 10 + START + 1)
        self.assertIsNone(extra["pooled_output"])
        self.assertNotIn("attention_mask", extra)  # all ones, dropped like Krea2TEModel
        self.assert_restored(clip)
        self.assert_restored(adapted)

    def test_attention_mask_is_stripped_like_krea2(self):
        adapted = self.selecting(FakeClip())
        mask = torch.ones(1, len(IDS), dtype=torch.long)
        mask[0, 12] = 0
        adapted._clip.mask = mask
        _, extra = adapted.encode_from_tokens_scheduled(TOKENS)[0]
        self.assertTrue(torch.equal(extra["attention_mask"], mask[:, START:]))

    def test_direct_encoding_return_modes(self):
        adapted = self.selecting(FakeClip())
        cond = adapted.encode_from_tokens(TOKENS)
        pooled_cond, pooled = adapted.encode_from_tokens(TOKENS, return_pooled="unprojected")
        as_dict = adapted.encode_from_tokens(TOKENS, return_dict=True)
        self.assertEqual(tuple(cond.shape), (1, len(IDS) - START, 30720))
        self.assertTrue(torch.equal(cond, pooled_cond))
        self.assertTrue(torch.equal(cond, as_dict["cond"]))
        self.assertIsNone(pooled)
        self.assert_restored(adapted)

    def test_clone_preserves_adapter_and_upstream_lora_patches(self):
        clip = FakeClip()
        clip.patcher.patches["upstream_lora"] = .8
        adapted = self.selecting(clip)
        cloned = adapted.clone(disable_dynamic=True)
        self.assertIsInstance(cloned, node.Krea2ProjectedCLIP)
        self.assertIsNot(cloned._clip, adapted._clip)
        self.assertIs(cloned._adapter, adapted._adapter)
        self.assertEqual(cloned.patcher.patches, {"upstream_lora": .8})
        cloned.patcher.patches["later_patch"] = .5
        self.assertNotIn("later_patch", clip.patcher.patches)
        self.assertNotIn("later_patch", adapted.patcher.patches)
        self.assertEqual(cloned.tokenize("hello", return_word_ids=True, tokenizer_options={"extra": 2}), TOKENS)
        self.assertEqual(cloned._clip.tokenize_calls[-1],
                         (True, {"llama_template": "TEMPLATE {}", "tokenizer_options": {"extra": 2}}))
        cloned.tokenize("hello", llama_template="mine")  # an explicit template wins
        self.assertEqual(cloned._clip.tokenize_calls[-1][1], {"llama_template": "mine"})
        self.assertEqual(cloned.encode_from_tokens(TOKENS).shape[-1], 30720)

    def test_scheduled_entries_keep_metadata(self):
        adapted = self.selecting(FakeClip())
        adapted._clip.schedule = True
        result = adapted.encode_from_tokens_scheduled(TOKENS, unprojected=True, add_dict={"custom": "kept"}, show_pbar=False)
        self.assertEqual(len(result), 2)
        for index, (cond, meta) in enumerate(result):
            self.assertEqual(cond.shape[-1], 30720)
            self.assertEqual(meta["clip_start_percent"], index * .5)
            self.assertEqual(meta["clip_end_percent"], (index + 1) * .5)
            self.assertEqual(meta["custom"], "kept")
            self.assertEqual(meta["hooks"], "existing_hooks")
        self.assert_restored(adapted)

    def test_encoder_options_reset_after_failure(self):
        clip = FakeClip(fail=True)
        adapted = self.selecting(clip)
        for method in (adapted.encode_from_tokens, adapted.encode_from_tokens_scheduled):
            with self.assertRaisesRegex(RuntimeError, "encoder failure"):
                method(TOKENS)
            self.assert_restored(clip)
            self.assert_restored(adapted)

    def test_rejects_wrong_encoder_double_adapter_images_and_embeddings(self):
        with self.assertRaisesRegex(ValueError, "does not need"):
            self.apply(FakeClip(name="qwen3vl_4b"))
        for name in ("qwen3vl_8b", "qwen35_4b", "l"):
            with self.assertRaisesRegex(ValueError, "Qwen3-VL-2B"):
                self.apply(FakeClip(name=name))
        with self.assertRaisesRegex(ValueError, "already has"):
            self.apply(self.apply(FakeClip()))
        adapted = self.selecting(FakeClip())
        self.assertEqual(adapted.tokenize("hello", images=[]), TOKENS)  # the usual empty default is fine
        for images in ([torch.zeros(1, 8, 8, 3)], torch.zeros(1, 8, 8, 3)):  # a bare tensor must not raise "ambiguous"
            with self.assertRaisesRegex(ValueError, "Image inputs"):
                adapted.tokenize("hello", images=images)
        with self.assertRaisesRegex(ValueError, "Image inputs"):
            adapted.tokenize("hello", image=torch.zeros(1, 8, 8, 3))
        with self.assertRaises(AttributeError):
            adapted._missing
        self.assertEqual(adapted.layer_idx, None)  # public names still delegate
        with self.assertRaisesRegex(ValueError, "plain text"):
            adapted.encode_from_tokens({"qwen3vl_2b": [[({"type": "image"}, 1.)]]})

    def test_rejects_encoder_with_too_few_layers_at_apply(self):
        clip = FakeClip()
        clip.cond_stage_model.encoder.num_layers = 24
        with self.assertRaisesRegex(ValueError, "needs layer 27"):
            self.apply(clip)

    def test_old_comfyui_without_krea2_gets_friendly_error(self):
        with patch.dict(sys.modules, {"comfy.text_encoders.krea2": None}):
            with self.assertRaisesRegex(ValueError, "Update ComfyUI"):
                node.Krea2SmallerEncoderAdapter().apply(FakeClip(), str(self.path))

    def test_non_finite_projection_names_the_tap(self):
        adapter = selecting_adapter()
        adapter["taps"][3]["mean_out"][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "tap 11"):
            node.project(torch.zeros(1, 12, len(IDS), 2048), TOKENS["qwen3vl_2b"][0], adapter)


if __name__ == "__main__":
    unittest.main()
