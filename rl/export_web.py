"""Prepares a trained agent for docs/play.html, where it plays Snake in a web browser.

    pip install onnx onnxscript
    python -m rl.export_web                  write docs/play/network.onnx from models/snake-999
    python -m rl.export_web --run snake      use another run

The page has its own copy of the rules and the observation, in docs/play/snake.js.
The weights are stored in half precision, which halves the download.
"""

import argparse
import sys
from pathlib import Path

from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HALF, FULL = 10, 1      # ONNX's numbers for float16 and float32


class Policy(nn.Module):
    """The part of the agent that picks moves: observations in, one score per move out."""

    def __init__(self, policy):
        super().__init__()
        self.features, self.extractor, self.action_net = policy.features_extractor, policy.mlp_extractor, policy.action_net

    def forward(self, observations):
        return self.action_net(self.extractor.forward_actor(self.features(observations)))


def export(network, path, size=12):
    import numpy as np
    import onnx
    import torch
    from onnx import helper, numpy_helper

    program = torch.onnx.export(network, (torch.zeros(1, 5, size, size),), dynamo=True, opset_version=18,
                                input_names=["board"], output_names=["move_scores"])
    model = program.model_proto
    graph = model.graph
    casts = []
    for tensor in graph.initializer:
        if tensor.data_type == FULL and len(tensor.dims) and np.prod(tensor.dims) > 64:
            name, values = tensor.name, numpy_helper.to_array(tensor)
            tensor.CopyFrom(numpy_helper.from_array(values.astype(np.float16), name + "_half"))
            casts.append(helper.make_node("Cast", [name + "_half"], [name], to=FULL))
    nodes = casts + list(graph.node)
    del graph.node[:], graph.value_info[:]
    graph.node.extend(nodes)
    del model.metadata_props[:], graph.metadata_props[:]
    for node in graph.node:             # notes about the source code, including local file paths
        del node.metadata_props[:]
        node.doc_string = ""
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())


def main():
    from sb3_contrib import MaskablePPO

    sys.stdout.reconfigure(encoding="utf-8")   # the exporter prints emoji, which a Windows console can't show
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="snake-999")
    args = parser.parse_args()
    model = MaskablePPO.load(ROOT / "models" / args.run / "latest.zip", device="cpu")
    folder = ROOT / "docs" / "play"
    folder.mkdir(exist_ok=True)
    path = folder / "network.onnx"
    export(Policy(model.policy).eval(), path)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB) from run '{args.run}'")


if __name__ == "__main__":
    main()
