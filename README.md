# LLM Live

**Watch a real language model pick every next word, right in your browser.**

Pick a brain size (260K, 15M or 135M parameters), then ask a question or start a sentence. The model writes token by token, and for every token you see the top candidates, their odds, which ones were cut by top-k / top-p, and where the dice landed. Tap any word in the answer to see what else the model could have said, then tap an alternative to rewrite the rest of the answer from that point.

**Try it:** https://perevozchiko.github.io/llmlive/

## What it shows

- **Odds for every step.** The model scores every token in its vocabulary (512 to 49,152, depending on the model); the top eight are shown with their probabilities.
- **The dice roll.** A strip shows the tokens that survived temperature, top-k and top-p, and a marker shows where the random number landed.
- **Every word is a fork.** Tap a word, pick another candidate, and the model continues from your choice.
- **Live knobs.** Change temperature, top-k or top-p mid-answer and the rest of the answer is regenerated with the new settings.
- **Shareable paths.** "Share this path" makes a link that replays the exact same answer, token by token, on anyone's device.
- **Tokenizer view.** See how your text, including the hidden chat template, is cut into tokens.
- **Brain size switch.** Run the same text on a 260K, a 15M and a 135M model and watch the odds get sharper as the model grows.

## How it works

### Tiny models: our own C++ engine

- Models: [tinyllamas](https://huggingface.co/karpathy/tinyllamas) stories260K (1 MB) and stories15M (61 MB) by Andrej Karpathy (MIT), trained on TinyStories, in the llama2.c checkpoint format.
- Engine: [`engine/tiny.cpp`](engine/tiny.cpp), a Llama forward pass (RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU) in freestanding C++ with WebAssembly SIMD. No libc, no Emscripten: `clang++ --target=wasm32` straight to a 13 KB `tiny.wasm` (`engine/build.sh`).
- Checked against a NumPy reference forward pass (max error 1e-4 on logits up to 18), and the tokenizer passes llama2.c's own encoding tests. Open the site with `?selftest` to run llama2.c's greedy 200-token test for stories260K in your browser.
- About 5 ms per token for the 15M model on a laptop CPU, single thread.

### 135M model

- Model: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging Face (Apache 2.0), 8-bit ONNX weights, about 137 MB. Downloaded once from the Hugging Face CDN and cached by the browser.
- Runtime: [Transformers.js](https://github.com/huggingface/transformers.js) 4.3.2 with ONNX Runtime WebAssembly, inside a Web Worker so the page stays smooth.
- Generation runs ahead in the worker. A custom logits processor reads the raw scores at each step, applies temperature / top-k / top-p with a seeded random generator, and forces the chosen token, so the page can animate the decision at human speed.
- No server and no build step: plain HTML, CSS and JavaScript modules, hosted on GitHub Pages. Nothing you type leaves your device.
- While the model downloads on the first visit, a short replay recorded from the same model (`demo.json`) plays so there is something to watch right away.

## Run locally

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

## License

MIT for the code in this repository. SmolLM2 weights are Apache 2.0 (Hugging Face). tinyllamas weights and `models/tokenizer-32k.bin` (from llama2.c) are MIT, Andrej Karpathy.
