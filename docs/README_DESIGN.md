# README design and media

Both languages use a compact Porcelain logotype and a documented workflow capture in the hero. The reading order starts with product and evidence, then architecture, evaluation and setup. Theme variants use a GitHub-compatible picture element. Warm neutral SVG backgrounds keep charts and architecture legible independently of GitHub's theme.

Research considered the ten requested READMEs. Transformers provides a concise theme-aware mark, Ultralytics offers visible navigation, and SAM 2, MoGe and Depth Anything foreground visual output. Rerun leads with a strong spatial walkthrough. LangGraph presents runtime concepts briefly. Open WebUI links quickly to product and setup. ComfyUI centers graph-driven examples. Anthropic's Skills repository provides concise extension and navigation patterns. [Transformers](https://github.com/huggingface/transformers) · [Ultralytics](https://github.com/ultralytics/ultralytics) · [SAM 2](https://github.com/facebookresearch/sam2) · [MoGe](https://github.com/microsoft/MoGe) · [Depth Anything](https://github.com/DepthAnything/Depth-Anything-V2) · [Rerun](https://github.com/rerun-io/rerun) · [LangGraph](https://github.com/langchain-ai/langgraph) · [Open WebUI](https://github.com/open-webui/open-webui) · [ComfyUI](https://github.com/Comfy-Org/ComfyUI) · [Skills](https://github.com/anthropics/skills)

Regenerate the compact product media from isolated browser captures with `python -m scripts.package_showcase`. The GIFs sequence genuine workflow screenshots. `python -m benchmarks.charts` generates the two measured SVG charts. The social preview is 1280 × 640 and uses the actual workspace capture. [Media directory](assets/) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Render verification

The first local GitHub-compatible rendering exposed a wordmark overlap in both themes. The second version widened the wordmark canvas, reserved space between its words, shortened each introduction and matched the two languages' badge rows. Edge rendered both languages at 1440 px and checked the 435 px dark mobile layout. The preview confirmed theme-specific SVG selection, no missing assets and no horizontal document overflow. The 1440 px hero begins around y=280. Local render evidence is under `var/step4` as `README*-r1-*.png` and `README*-r2-*.png`.

The video showcase uses the bundled public video with actual application tracks. The higher-density traffic evidence remains within the local screenshots directory. For this sample the animated screenshots and all associated media total under 2 MiB.
