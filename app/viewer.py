"""View saved local FloodSight cases without network requests or training."""

import argparse
import json
from pathlib import Path


PANEL_NAMES = ("rgb", "vh", "prediction", "reference", "error")


def load_gallery(root):
    root = root.resolve()
    manifest = root / "cases.json"
    if not manifest.is_file():
        raise ValueError(f"Missing gallery manifest at {manifest}. Generate the Phase 3 gallery first.")
    cases = {}
    for row in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        chip = row["chip_id"]
        if chip in cases:
            raise ValueError(f"Duplicate gallery chip {chip}")
        files = {}
        for name in PANEL_NAMES:
            path = (root / row["files"][name]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or invalid preview for {chip}: {name}")
            files[name] = path
        cases[chip] = {**row, "files": files}
    if not cases:
        raise ValueError("The gallery has no cases.")
    return cases


def create_demo(root):
    import gradio as gr
    from PIL import Image

    cases = load_gallery(root)

    def display_case(chip):
        item = cases[chip]
        description = (
            f"**{item['event']} · {item['group']} · candidate floodwater IoU {item['flood_iou']:.3f}**\n\n"
            f"Predicted {item['predicted_flood_km2']:.3f} km² · "
            f"Proxy label {item['labeled_flood_km2']:.3f} km² · "
            f"Evaluable footprint {item['valid_km2']:.3f} km²"
        )
        images = []
        for name in PANEL_NAMES:
            with Image.open(item["files"][name]) as image:
                images.append(image.copy())
        return description, *images

    with gr.Blocks(title="FloodSight · Phase 3", analytics_enabled=False) as demo:
        gr.Markdown("# FloodSight\nReview saved Phase 3 predictions on local satellite chips.")
        first = next(iter(cases))
        chooser = gr.Dropdown(choices=list(cases), value=first, label="Chip")
        summary = gr.Markdown()
        with gr.Row():
            rgb = gr.Image(label="Optical RGB", interactive=False)
            radar = gr.Image(label="Radar VH", interactive=False)
        with gr.Row():
            prediction = gr.Image(label="Prediction", interactive=False)
            target = gr.Image(label="Proxy label", interactive=False)
            errors = gr.Image(label="Candidate floodwater errors", interactive=False)
        gr.Markdown(
            "Blue is candidate floodwater, cyan is permanent water, and gray is outside evaluation. "
            "The error panel uses green for agreement, gold for false positives, and pink for misses."
        )
        outputs = [summary, rgb, radar, prediction, target, errors]
        chooser.change(display_case, chooser, outputs, api_name="case")
        demo.load(display_case, chooser, outputs, api_name=False)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        demo = create_demo(args.gallery)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
