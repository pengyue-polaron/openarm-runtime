"""Local human review and offline VLM interchange. Never accesses hardware."""

import argparse
import json
from pathlib import Path

from openarm_runtime.collection import segmenter as seg
from openarm_runtime.collection.configuration import load_collection_config
from openarm_runtime.collection.raw_export import export_selected_segments
from openarm_runtime.collection.raw_recording import recover_recording


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path)
    parser.add_argument(
        "action", choices=["recover", "detect", "show", "save", "filmstrips", "import-ai", "export"]
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--destination")
    parser.add_argument("--allow-gaps", action="store_true")
    args = parser.parse_args()
    take = args.take.resolve()
    data = seg.load_segments(take)
    if args.action == "recover":
        data = recover_recording(take)
    elif args.action == "detect":
        if data["segments"]:
            parser.error(
                "Annotations already exist. Use show, edit the JSON, then use save --json FILE."
            )
        data = seg.save_segments(take, seg.propose_segments(take), data["revision"])
    elif args.action == "filmstrips":
        data = {"path": str(seg.export_segment_filmstrips(take, args.output))}
    elif args.action in ("save", "import-ai"):
        if not args.json:
            parser.error("--json is required")
        doc = json.loads(args.json.read_text())
        if doc["bag_id"] != take.name:
            parser.error("Wrong recording")
        data = (
            seg.import_ai(take, doc)
            if args.action == "import-ai"
            else seg.save_segments(take, doc["segments"], doc["revision"])
        )
    elif args.action == "export":
        cfg = load_collection_config(
            args.config or Path(__file__).resolve().parents[1] / seg.manifest(take)["config_path"]
        )
        data = export_selected_segments(
            take,
            data["segments"],
            config=cfg,
            destination=args.destination,
            allow_gaps=args.allow_gaps,
            progress=print,
        )
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
