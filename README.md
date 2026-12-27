# ComfyUI-Orvado

Custom ComfyUI nodes for **[Orvado](https://orvado.dev)** — one API key with multi-supplier failover and automatic refunds on failed generations.

## Nodes

- **Orvado Video Generate** (`OrvadoVideoGenerate`) — Kling 4.0, Kling 4.0 Flash, Kling 4.5 Preview, MAGI-2, Runway Gen-4.5, Runway Gen-4 Turbo, Seedance 2.6 / 2.6 Flash / 2.5 / 2.0 / 2.0 Fast / 2.0 Mini
- **Orvado Image Generate** (`OrvadoImageGenerate`) — GPT Image 2.6 Sunburst & Flare, GPT Image 2.5, Nano Banana 3, Nano Banana Pro, Nano Banana 2.1 / 2 / 2 Lite

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SwiftAdviser/ComfyUI-Orvado.git
```

Set `ORVADO_API_KEY` in your environment (or pass `api_key` directly in the node).

Live retail pricing in USD: [`https://orvado.dev/v1/pricing`](https://orvado.dev/v1/pricing)
