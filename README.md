# ComfyUI-Orvado

Custom ComfyUI nodes for **[Orvado](https://orvado.dev)** — one API key with multi-supplier failover and automatic refunds on failed generations.

## Nodes

- **Orvado Video Generate** (`OrvadoVideoGenerate`) — Kling 4.0, Kling 4.0 Flash, Kling 4.5 Preview, MAGI-2, Runway Gen-4.5, Runway Gen-4 Turbo, Seedance 2.6 / 2.6 Flash / 2.5 / 2.0 / 2.0 Fast / 2.0 Mini
- **Orvado Image Generate** (`OrvadoImageGenerate`) — GPT Image 2.6 Sunburst & Flare, GPT Image 2.5, Nano Banana 3, Nano Banana Pro, Nano Banana 2.1 / 2 / 2 Lite

## Workflow Templates

Ready-to-load ComfyUI workflow JSONs live in [`workflows/`](./workflows):

| Workflow | Description | Model | Live Pricing Highlight | File |
| --- | --- | --- | --- | --- |
| **Kling 4.0 Video** | Generate a 5s 720p 16:9 video and save MP4 directly to `ComfyUI/output/` | `kling-4.0` | `$0.107/s` (720p) | [`orvado_kling4_video.json`](./workflows/orvado_kling4_video.json) |
| **GPT Image 2.6** | Generate a 1024x1024 studio product shot and save via `SaveImage` | `gpt-image-2.6-sunburst` | `$0.02` per 1K image | [`orvado_gpt_image_2_6.json`](./workflows/orvado_gpt_image_2_6.json) |

To use a template, drag and drop the `.json` file onto your ComfyUI canvas (or click **Load** in ComfyUI).

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SwiftAdviser/ComfyUI-Orvado.git
```

Set `ORVADO_API_KEY` in your environment (or pass `api_key` directly in the node).

Live retail pricing in USD: [`https://orvado.dev/v1/pricing`](https://orvado.dev/v1/pricing)
