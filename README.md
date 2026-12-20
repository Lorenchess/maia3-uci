# maia3-uci

[Maia 3](https://github.com/CSSLab/maia3), a human-like chess model, run in a web browser and spoken to in UCI.

It is its own program: a Web Worker that a page talks to with text lines. It judges no move; the caller sends the moves it may choose from and receives how likely Maia 3 finds each. The protocol is described at the top of `maia3-worker.js`.

| File | What it is |
|---|---|
| `maia3-worker.js` | The worker |
| `maia3-5m-fp16.onnx` | The 5M model, converted to ONNX |
| `maia3-23m-fp16.onnx` | The 23M model, converted to ONNX; used with `maia3-worker.js?model=23m` |
| `tools/export_onnx.py` | How the model files were made |
| `NOTICE.txt` | Origin, changes and versions |
| `LICENSE` | GNU Affero General Public License version 3 |

To serve it, put these files in one folder together with `ort.wasm.min.js`, `ort-wasm-simd-threaded.mjs` and `ort-wasm-simd-threaded.wasm` from the npm package `onnxruntime-web@1.31.1`.

Licensed under AGPL-3.0, as Maia 3 is. This project is not affiliated with or endorsed by the Maia authors.
