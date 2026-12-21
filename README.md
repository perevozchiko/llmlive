# LLM Live

**Watch a real language model pick every next word, right in your browser.**

Ask a question or start a sentence. A small AI model writes the answer token by token, and for every token you see the top candidates, their odds, which ones were cut by top-k / top-p, and where the dice landed. Tap any word in the answer to see what else the model could have said, then tap an alternative to rewrite the rest of the answer from that point.

**Try it:** https://perevozchiko.github.io/llmlive/

## What it shows

- **Odds for every step.** The model scores all 49,152 tokens in its vocabulary; the top ten are shown with their probabilities.
- **The dice roll.** A strip shows the tokens that survived temperature, top-k and top-p, and a marker shows where the random number landed.
- **Every word is a fork.** Tap a word, pick another candidate, and the model continues from your choice.
- **Live knobs.** Change temperature, top-k or top-p mid-answer and the rest of the answer is regenerated with the new settings.
- **Shareable paths.** "Share this path" makes a link that replays the exact same answer, token by token, on anyone's device.
- **Tokenizer view.** See how your text, including the hidden chat template, is cut into tokens.

## How it works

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

MIT for the code in this repository. The model weights are Apache 2.0 (Hugging Face).
