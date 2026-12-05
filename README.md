# Krea 2 Smaller Encoder

Use **Qwen3-VL-2B** instead of Krea 2's original Qwen3-VL-4B text encoder in ComfyUI. A fitted ridge adapter maps the 2B's hidden states onto the 4B's 12-layer conditioning, so Krea 2 (Turbo) receives the conditioning it expects. Select the adapter in a visible node, then write your prompts in the normal **CLIP Text Encode** node.

**Status: experimental.** The adapter is fitted on 4,160 prompts: English captions and tag lists, Chinese captions, and JSON, structured and layout-style rewrites. See [What to expect](#what-to-expect).

**Storage:** Krea 2's 4B INT8 encoder is 4.86 GB. The text-only 2B INT8 encoder plus the adapter is 1.87 GB, a 62% saving (54% against a text-only 4B at 4.05 GB).

**Memory:** while encoding, the 2B plus the adapter uses about 2.3 GiB less VRAM (1.8 GiB vs 4.1 GiB) and 2.1 GB less peak RAM (3.4 GB vs 5.5 GB) than the 4B. See [Memory](#memory).

[Image comparison](#image-comparison) · [Requirements](#what-you-need) · [Install](#install) · [Connect your workflow](#connect-your-workflow)

## Image comparison

Krea 2's original Qwen3-VL-4B encoder is on the left, the projected Qwen3-VL-2B on the right. Each pair uses the same prompt, seed and settings. Click an image to view the original 696 x 1048 PNG.

These are selected, illustrative examples, not an image-quality benchmark.

### Feature accuracy: relative L2 and cosine similarity

On 836 held-out prompts, measured after Krea 2's `txtfusion` and `txtmlp`, the projected 2B reaches **relative L2 0.364** and **cosine similarity 0.931** against the INT8 4B (lower relative L2 and higher cosine are better). The scores cover prompt tokens only, with near-duplicates of training prompts removed from the held-out set; cosine is the mean over tokens. They are feature measurements, not scores for the images below.

### Street portrait

> Street fashion photo of a cute Korean woman in her mid twenties on a Hongdae street in the evening. She has a short black bob with a red hair clip, winks playfully and holds a peace sign beside her cheek. She wears a lavender cardigan, a white pleated skirt and a small yellow crossbody bag, and holds a stick of pink cotton candy. Next to her, a corgi in a blue bandana looks up at the cotton candy. Neon shop signs glow in the background, including one that reads "SWEET NIGHT". Soft front lighting, shallow depth of field, photorealistic.

Seed **13463146136**

| Original Qwen3-VL-4B                                                                            | Projected Qwen3-VL-2B                                                                              |
| ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| [![Street portrait, original 4B](images/street_original_4b.png)](images/street_original_4b.png) | [![Street portrait, projected 2B](images/street_projected_2b.png)](images/street_projected_2b.png) |

### Breakfast table: counting and layout

> Top-down photo of a wooden breakfast table. Exactly three blue ceramic mugs are lined up along the top edge. In the center is a round plate with two fried eggs. To the left of the plate lie a silver fork and a folded red napkin. To the right is a glass jar of honey with a wooden dipper. In the bottom right corner a ginger cat's paw reaches toward a single croissant. Soft window light from the left, sharp focus.

Seed **43634737**

| Original Qwen3-VL-4B                                                                                  | Projected Qwen3-VL-2B                                                                                    |
| ----------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| [![Breakfast table, original 4B](images/breakfast_original_4b.png)](images/breakfast_original_4b.png) | [![Breakfast table, projected 2B](images/breakfast_projected_2b.png)](images/breakfast_projected_2b.png) |

<details>
<summary>More comparisons: market stall, mountain lake and flower shop</summary>

### Market stall: a long, structured prompt

<details>
<summary>Prompt</summary>

> A wide, front-facing documentary photograph of an outdoor market stall with one long wooden counter running horizontally across the frame. There are exactly three people and one dog, clearly separated from each other.
>
> LEFT THIRD, BEHIND THE COUNTER: a bearded male fishmonger in a striped navy apron stands behind the wooden counter, facing the camera. The counter hides his legs. He weighs one silver fish on a brass scale that sits on the left end of the counter.
>
> CENTER, IN FRONT OF THE COUNTER: an elderly woman in a mustard-yellow headscarf stands in front of the wooden counter, on the camera side, facing the camera. Her whole body is visible from head to shoes, and her body blocks part of the counter. She is not behind the counter. She holds a wicker basket filled with orange carrots and green leeks.
>
> RIGHT THIRD, IN FRONT OF THE COUNTER: a young boy in a red hooded jacket stands in front of the wooden counter, facing sideways to the right. He points at a wooden crate of oranges on the right end of the counter.
>
> BOTTOM LEFT CORNER, ON THE GROUND IN FRONT OF THE COUNTER: one small brown dog sits on the pavement.
>
> BACKGROUND, ABOVE AND BEHIND EVERYONE: a green canvas awning spans the top of the stall.
>
> Wet pavement, soft grey overcast light, 35mm lens, everything in focus.

</details>

Seed **5124512515**

| Original Qwen3-VL-4B                                                                         | Projected Qwen3-VL-2B                                                                           |
| -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [![Market stall, original 4B](images/market_original_4b.png)](images/market_original_4b.png) | [![Market stall, projected 2B](images/market_projected_2b.png)](images/market_projected_2b.png) |

### Mountain lake: foreground, midground and background

> Wide shot of a mountain lake at sunrise. In the foreground, a red canoe with two paddles rests on a pebble beach beside a green canvas backpack. In the midground, a woman in an orange life vest stands knee-deep in the water, casting a fishing line, while a moose drinks on the far left. In the background, a small log cabin with smoke rising from its chimney sits under snow-capped peaks. Pink clouds reflected in still water.

Seed **46234626**

| Original Qwen3-VL-4B                                                                      | Projected Qwen3-VL-2B                                                                        |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| [![Mountain lake, original 4B](images/lake_original_4b.png)](images/lake_original_4b.png) | [![Mountain lake, projected 2B](images/lake_projected_2b.png)](images/lake_projected_2b.png) |

### Flower shop

> A young woman with wavy auburn hair and freckles, wearing a cream linen apron over a striped blue shirt, arranges sunflowers in a tin bucket inside a cozy flower shop. A chalkboard sign behind her reads "FRESH TODAY". Morning sunlight through the front window, natural colors, photorealistic.

Seed **4151321**

| Original Qwen3-VL-4B                                                                          | Projected Qwen3-VL-2B                                                                            |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [![Flower shop, original 4B](images/florist_original_4b.png)](images/florist_original_4b.png) | [![Flower shop, projected 2B](images/florist_projected_2b.png)](images/florist_projected_2b.png) |

</details>

All pairs use 696 x 1048, 8 steps, Euler/simple, CFG 1.0, denoise 1.0, `krea2_turbo_int8_convrot.safetensors` and `qwen_image_vae.safetensors`. The 4B is `qwen3vl_4b_int8_convrot.safetensors`; the 2B is the text-only INT8 ConvRot file plus the adapter. Full prompts, settings and image hashes are in [images/comparisons.json](images/comparisons.json), and each PNG embeds its ComfyUI workflow.

## What you need

- A working Krea 2 (Turbo) workflow and a ComfyUI installation that supports Krea 2 and Qwen3-VL.
- The **text-only Qwen3-VL-2B INT8 ConvRot** text encoder (1.74 GB): [qwen3vl_2b_int8_convrot_text_only.safetensors](https://huggingface.co/PotatoForge/qwen3-vl-2b-int8-convrot/resolve/main/qwen3vl_2b_int8_convrot_text_only.safetensors?download=true).
  - It is the full 2B INT8 ConvRot with the vision tower removed. Krea 2 conditions on text only, so the conditioning is bit-identical to the full 2B's. The [full file](https://huggingface.co/PotatoForge/qwen3-vl-2b-int8-convrot/resolve/main/qwen3vl_2b_int8_convrot.safetensors?download=true) (2.54 GB) also works with the same adapter.
  - Two small vision tensors are kept so that ComfyUI recognises the file as Qwen3-VL-2B. **ComfyUI logs about 100 "Missing weight for layer visual..." warnings and a "clip missing" list when it loads this file. They are expected and harmless for text prompts.** The file cannot be used for image inputs such as captioning an image with the encoder.
- The projection adapter (~126 MB), fitted on features of that INT8 ConvRot 2B: [krea_qwen3vl_2b_to_4b_adapter.safetensors](https://github.com/bakapotatolord/krea2-smaller-encoder/releases/download/adapter-4160-train/krea_qwen3vl_2b_to_4b_adapter.safetensors). It is also on [Hugging Face](https://huggingface.co/PotatoForge/krea2-qwen3vl-2b-encoder-adapter).

The adapter works only with the 2B. If you load Krea 2's own 4B encoder, the node tells you that the adapter is not needed.

<details>
<summary>Verify the downloads</summary>

SHA-256:

```text
cbeea0f6dad13dc5ae761bb4994de3ccfb076dfbe0d9acc327c2fdaa1ada22a4  qwen3vl_2b_int8_convrot_text_only.safetensors
560e4fdbcd18ba4b64c150438d13218bb99ea2e567ea02e4840ad09ce0f49982  qwen3vl_2b_int8_convrot.safetensors
89fcbe861e317877a8aaaccaf4f76bab771f0ffbdda4503bd708373c29ccb644  krea_qwen3vl_2b_to_4b_adapter.safetensors
```

</details>

## Install

1. Place this repository in `ComfyUI/custom_nodes/krea2-smaller-encoder`. With Git, run this from your `ComfyUI/custom_nodes` folder:

   ```bash
   git clone https://github.com/bakapotatolord/krea2-smaller-encoder.git
   ```

2. Start (or restart) ComfyUI once. The node creates the `ComfyUI/models/krea2_encoder_adapters/` folder for you.
3. Put the two downloads here:

   ```text
   ComfyUI/
   └── models/
       ├── text_encoders/
       │   └── qwen3vl_2b_int8_convrot_text_only.safetensors   <- 2B encoder
       └── krea2_encoder_adapters/
           └── krea_qwen3vl_2b_to_4b_adapter.safetensors       <- adapter
   ```

4. Restart ComfyUI.

The adapter is not a LoRA or a text encoder, so don't put it in `loras/` or `text_encoders/`: the node won't list it there.
The node uses ComfyUI's existing Torch, safetensors and tokenizer dependencies. No additional packages are required.

## Connect your workflow

The included [workflow.json](workflow.json) is a ready-made reference: drag it into ComfyUI. It is the setup used for the street portrait above (Krea 2 Turbo, 8 steps, Euler/simple, CFG 1.0) and expects `krea2_turbo_int8_convrot.safetensors` in `models/diffusion_models/`, `qwen_image_vae.safetensors` in `models/vae/`, and the 2B encoder and adapter from [Install](#install). If your file names differ, select your own in the loader nodes.

To wire it into your own workflow:

**Load CLIP -> Krea 2 Smaller Encoder Adapter -> CLIP Text Encode -> KSampler**

1. In **Load CLIP**, select the 2B checkpoint and set **type** to **krea2**. (ComfyUI treats it as a generic Qwen3-VL-2B; the node supplies the Krea 2 prompt template and layer taps itself.)
2. Add **Krea 2 Smaller Encoder Adapter** from `conditioning/Krea 2`.
3. Connect the CLIP output of **Load CLIP** to the adapter node and select the adapter in **adapter_name**.
4. Connect the adapter's CLIP output to the normal **CLIP Text Encode** node. Enter your prompt there.
5. Connect the CONDITIONING output to KSampler's positive input; for a CFG 1 workflow use **ConditioningZeroOut** for the negative input.

Keep your Krea 2 diffusion model, VAE and sampling setup.

## Compatibility

The node accepts `.safetensors` files with the `potatoforge_krea2_encoder_projection_v1` format: one ridge per Krea 2 tap (4B hidden states 2, 5, ..., 35), each reading one or more raw hidden states of the 2B (the current adapter reads layers 2, 4, 6, 9, 11, 13, 16, 18, 20, 23, 25, 27) and predicting 2560 features. The node checks the format, tensor shapes, finite values and the tap and source-layer lists.

Use text-only prompts with the standard CLIP Text Encode node. Prompt-weight syntax such as `(word:1.2)` is treated as literal text, as in Krea 2's own encoder. Image inputs, embeddings and nodes that bypass CLIP's encoding methods are unsupported. **CLIPSetLastLayer has no effect** on the adapter path.

LoRAs: text-encoder LoRAs made for the 4B are unsupported. A LoRA patched onto the 2B shifts its features away from what the adapter was fitted on, and this is untested.

**Set CLIP Hooks:** if you use it, place it before the adapter node. Placed after, some of its settings are ignored without an error.

## What to expect

On the held-out set, through Krea 2's `txtfusion` and `txtmlp`: **relative L2 0.364, cosine similarity 0.931** against the INT8 4B (see [how this is measured](#feature-accuracy-relative-l2-and-cosine-similarity)). These are feature measurements, not image-quality scores.

In the [five single-seed pairs above](#image-comparison), the 2B comes close to the 4B in composition and subject, but details differ. **Rendered text is the weakest point**: Chinese signage can come out with a wrong character where the 4B gets it right. Among prompt styles, layout-style prompts and Chinese captions have the largest feature error. Prompts over 640 tokens are untested (the longest training prompt is 612 tokens). Higher CFG and other quantizations have not been evaluated.

## Memory

- **The 2B is lighter while encoding.** It needs less VRAM and RAM than the 4B. Removing the vision tower only saves disk space: ComfyUI never loads those weights for text prompts.
- **Over a whole run, the diffusion model dominates memory.** Peak RAM and VRAM are about the same with either encoder.

## How it works

The adapter node prepares a cloned CLIP branch that asks the 2B for its hidden states at the adapter's source layers, tokenizing with Krea 2's prompt template (the 2B and 4B tokenizers are identical). It then strips the template prefix exactly as Krea 2's encoder does, applies each tap's ridge (`((x - mean_in) / std_in) @ weight * std_out + mean_out`, CPU FP32 with FP16 output rounding), and stacks and flattens the 12 taps into the `(tokens, 12 x 2560)` layout Krea 2 expects. The encoder and diffusion-model weights stay unchanged, and you can still use the original CLIP branch separately.

## Troubleshooting

- **The adapter list is empty:** check the adapter's folder and `.safetensors` extension, then restart ComfyUI.
- **The node says the 4B does not need the adapter:** you loaded Krea 2's own encoder; use it directly, or load the 2B.
- **The node asks for Qwen3-VL-2B:** check the selected text encoder.
- **The adapter format or shape is rejected:** use a compatible Krea 2 projection file. Renaming another adapter or LoRA will not convert it.
- **Many "Missing weight for layer visual..." warnings at load:** expected with the text-only 2B; see [What you need](#what-you-need).
- **ComfyUI cannot load the encoder checkpoint:** check that your installation supports the checkpoint's quantization format. This node applies the projection after encoder loading.

## Credits

This project was inspired by [ComfyUI-ClipProj](https://github.com/nicolab28/ComfyUI-ClipProj) by [nicolab28](https://github.com/nicolab28), which demonstrated replacing a larger text encoder with a smaller encoder and a learned feature projection. Thanks to nicolab28 for sharing the approach, calibration methods and experiments that motivated this Krea 2 adaptation.

### Prompt datasets

Sources of the fitting and evaluation prompts include:

| Dataset | Used for | License listed on Hugging Face |
| --- | --- | --- |
| [google/docci](https://huggingface.co/datasets/google/docci) (DOCCI) | Long image descriptions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [CHang/ROVI](https://huggingface.co/datasets/CHang/ROVI) (ROVI) | Layout-style and structured prompts | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [OpenGVLab/InternVL-SA-1B-Caption](https://huggingface.co/datasets/OpenGVLab/InternVL-SA-1B-Caption) | Chinese captions | MIT |
| [fancyfeast/joy-captioning-20250408a](https://huggingface.co/datasets/fancyfeast/joy-captioning-20250408a) (JoyCaption) | Long captions, mostly adult | MIT |
| [jtatman/stable-diffusion-prompts-stats-full-uncensored](https://huggingface.co/datasets/jtatman/stable-diffusion-prompts-stats-full-uncensored) | Short tag-style prompts, SFW and adult | None listed |

The source text was screened and subsampled, and partly modified: ROVI labels and boxes were converted into layout-style prompts, markup was cleaned from some tag prompts, and some prompts were rewritten into other formats with a local language model. The dataset authors do not endorse this project. The prompts themselves are not distributed here.

## How this project is built

This project is **vibe coded-ish**: I use AI to help research, write code and run experiments, while I review the proposed steps, verify the work and inspect the results as development progresses. It's an AI-assisted project with hands-on human oversight, and the testing limits are documented above.

## License

- **Code** (the custom node, tests and workflow): [GPL-3.0](LICENSE).
- **Adapter weights** (`krea_qwen3vl_2b_to_4b_adapter.safetensors`): distributed under the [Krea 2 Community License Agreement](https://www.krea.ai/krea-2-licensing), with a [copy](LICENSE-KREA.pdf) and the required [Notice](Notice). Among other terms, it limits commercial use and requires following Krea's Acceptable Use Policy; read it before using or redistributing the weights.

This is an independent project, not endorsed by or affiliated with Krea. The Qwen3-VL encoder and the Krea 2 models have their own licenses.

## Tests

`python -B -m unittest discover -s tests` with any Python that has Torch and safetensors; ComfyUI is not needed.
