"""Make maia3-*.onnx from the published Maia 3 weights and check it against PyTorch.

This is how the model file in this repository was made (PyTorch 2.8.0, opset 17).

Run:  python -I export_onnx.py <maia3 code dir> <checkpoint.pt> <5m|23m> <out dir>
The checkpoint is loaded with weights_only=True, so it cannot run code.
"""

import copy
import hashlib
import json
import random
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

code_dir, checkpoint, size, out_dir = sys.argv[1:5]
sys.path.append(code_dir)

import chess
import numpy as np
import onnx
import onnxruntime as ort
import torch

from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import apply_model_config, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, mirror_move

cfg = SimpleNamespace(use_amp=False, device="cpu")
apply_model_config(cfg, resolve_model_spec(f"maia3-{size}"))

model = MAIA3Model(cfg)
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
state = state.get("model_state_dict", state)
state = {k.replace("smolgen", "gab"): v for k, v in state.items()}
missing, unexpected = model.load_state_dict(state, strict=False)
model.eval()
params = sum(p.numel() for p in model.parameters())


class Exported(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, tokens, self_elo, oppo_elo):
        move, value, _ = self.inner(tokens, self_elo, oppo_elo)
        return move, value


class PlainRMSNorm(torch.nn.Module):
    """torch.nn.RMSNorm written with basic operators, which the exporter knows."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def replace_rms_norms(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.RMSNorm):
            setattr(module, name, PlainRMSNorm(child))
        else:
            replace_rms_norms(child)


original = copy.deepcopy(model)  # the reference: untouched
replace_rms_norms(model)

torch.backends.mha.set_fastpath_enabled(False)
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
fp32 = out / f"maia3-{size}-fp32.onnx"
example = (
    torch.zeros(1, 64, 12 * cfg.history),
    torch.tensor([1500]),
    torch.tensor([1500]),
)
with torch.no_grad():
    torch.onnx.export(
        Exported(model),
        example,
        str(fp32),
        input_names=["tokens", "self_elo", "oppo_elo"],
        output_names=["policy", "value"],
        dynamic_axes={n: {0: "batch"} for n in ["tokens", "self_elo", "oppo_elo", "policy", "value"]},
        opset_version=17,
        dynamo=False,
    )
onnx.checker.check_model(str(fp32))

files = {"fp32": fp32}
def store_weights_as_fp16(source, target):
    """Keep weights in half precision and widen them while computing."""
    graph_model = onnx.load(str(source))
    graph = graph_model.graph
    casts, weights = [], []
    for tensor in graph.initializer:
        values = onnx.numpy_helper.to_array(tensor)
        if values.dtype != np.float32 or values.size < 256:
            weights.append(tensor)
            continue
        half = values.astype(np.float16)
        if not np.isfinite(half).all():
            weights.append(tensor)
            continue
        stored = tensor.name + "__fp16"
        weights.append(onnx.numpy_helper.from_array(half, stored))
        casts.append(onnx.helper.make_node("Cast", [stored], [tensor.name], to=onnx.TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(weights)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(graph_model)
    onnx.save(graph_model, str(target))


fp16 = out / f"maia3-{size}-fp16.onnx"
store_weights_as_fp16(fp32, fp16)
files["fp16"] = fp16

all_moves = get_all_possible_moves()
index = {m: i for i, m in enumerate(all_moves)}


def legal_probabilities(logits, board):
    mask = get_legal_moves_mask(board, index).numpy()
    scores = np.where(mask, logits, -np.inf)
    scores -= scores.max()
    probs = np.exp(scores)
    return probs / probs.sum()


def real_name(i, board):
    move = all_moves[i]
    return mirror_move(move) if board.turn == chess.BLACK else move


def tokens_for(board):
    """Real history: the last 8 positions of this game, oldest first."""
    history, replay = deque(maxlen=cfg.history), board.root()
    history.append(tokenize_board(replay))
    for move in board.move_stack:
        replay.push(move)
        history.append(tokenize_board(replay))
    return get_historical_tokens(history, cfg, 0.0, 0.0, 0.0, 0.0)[:, : 12 * cfg.history]


rng = random.Random(20261220)
positions = []
while len(positions) < 300:
    board = chess.Board()
    for _ in range(rng.randint(0, 80)):
        if board.is_game_over():
            break
        board.push(rng.choice(list(board.legal_moves)))
    if not board.is_game_over():
        positions.append((board, rng.choice([400, 700, 1000, 1500, 2000, 2600])))

torch.set_num_threads(1)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
report = {"size": size, "parameters": params, "missing": list(missing), "unexpected": list(unexpected), "files": {}}

reference = []
with torch.no_grad():
    for board, elo in positions:
        e = torch.tensor([elo])
        move, _, _ = original(tokens_for(board).unsqueeze(0), e, e)
        reference.append(legal_probabilities(move[0].numpy(), board))

for name, path in files.items():
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    largest, same_first, times = 0.0, 0, []
    for (board, elo), want in zip(positions, reference):
        feed = {
            "tokens": tokens_for(board).unsqueeze(0).numpy(),
            "self_elo": np.array([elo], dtype=np.int64),
            "oppo_elo": np.array([elo], dtype=np.int64),
        }
        start = time.perf_counter()
        policy = session.run(["policy"], feed)[0][0]
        times.append((time.perf_counter() - start) * 1000)
        got = legal_probabilities(policy, board)
        largest = max(largest, float(np.abs(got - want).max()))
        same_first += int(got.argmax() == want.argmax())
    report["files"][name] = {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "same_first_move": f"{same_first}/{len(positions)}",
        "largest_probability_difference": largest,
        "median_ms_one_thread_this_pc": float(np.median(times)),
    }

# How it opens, with the real history, at several ratings.
session = ort.InferenceSession(str(fp32), options, providers=["CPUExecutionProvider"])


def top_moves(sans, elo, count=5):
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    feed = {
        "tokens": tokens_for(board).unsqueeze(0).numpy(),
        "self_elo": np.array([elo], dtype=np.int64),
        "oppo_elo": np.array([elo], dtype=np.int64),
    }
    probs = legal_probabilities(session.run(["policy"], feed)[0][0], board)
    best = np.argsort(-probs)[:count]
    return [f"{board.san(chess.Move.from_uci(real_name(i, board)))} {probs[i] * 100:.0f}%" for i in best]


report["openings"] = {
    str(elo): {
        "first move": top_moves([], elo),
        "after 1.e4": top_moves(["e4"], elo),
        "after 1.e4 e5": top_moves(["e4", "e5"], elo),
    }
    for elo in (400, 700, 1000, 1500, 2000)
}
(out / f"check-{size}.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
