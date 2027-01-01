<p align="center"><img src="docs/banner.svg" alt="partial-load: decide how much of a model is really loaded, while it runs" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="engine: Gufo" src="https://img.shields.io/badge/engine-Gufo-5fd0ff">
<img alt="models: mixture of experts, GGUF" src="https://img.shields.io/badge/models-MoE%20GGUF-5fe08a">
<a href="https://github.com/Aero-by-AI/partial-load/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Aero-by-AI/partial-load/actions/workflows/tests.yml/badge.svg"></a>
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**partial-load** decides how much of a language model is really loaded, while the engine runs. It does three things, and you can use each one alone:

- **Skeleton:** start the engine from a copy of the model that is almost empty, then pull in only the weights you want, by layer or by type, and take them out again.
- **Layers:** send the last layers from VRAM to system memory, and bring them back, without reloading the model.
- **Expert use:** record which experts a mixture-of-experts model picks while it answers you, and see whether a few of them do most of the work.

<p align="center"><img src="docs/page.jpg" alt="The page: layers in VRAM with a table of measurements, recordings of expert use, and the skeleton as a grid of full and empty parts by layer" width="100%"></p>
<p align="center"><sub>A skeleton with 43 of 82 parts pulled in. Green is full, dashed is empty. This picture uses the small fake engine that comes with the project, so its sizes and speeds mean nothing.</sub></p>

[Try it without a GPU](#try-it-without-a-gpu) · [Skeleton](#skeleton) · [Layers](#layers) · [Expert use](#expert-use) · [From Python](#from-python) · [How it works](#how-it-works) · [What was tested](#what-was-tested) · [Limits](#limits) · [Credits](#credits)

| | Needs a patched engine | Made for |
| --- | --- | --- |
| Skeleton | no | Gufo on Linux with an AMD GPU |
| Layers and expert use | yes, [the patch in `engine/`](engine/README.md) | Gufo 0.37.0 with Qwen3.8-Flash-Next |
| Creating a skeleton, analyzing a recording | no engine at all | any system with Python |

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. Here, for example, a *skeleton* is a sparse GGUF. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## Try it without a GPU

You need Python 3.9 or newer and numpy. The project brings a fake engine with a small random model:

```
git clone https://github.com/Aero-by-AI/partial-load
cd partial-load
pip install -r requirements.txt
python engine/fake_engine.py make-model model.gguf
python engine/fake_engine.py serve --machine fake --control control --movable 4 --model model.gguf
```

In another terminal:

```
python server.py --machine fake
```

Open the address it prints. The words of the fake engine are nonsense, but they are computed from the weights in its memory: with a part missing the answer changes, and with everything back it is the same again.

To try the skeleton, open **Create a skeleton**, set **Left empty from** to `0.05` MB because this model is tiny, click **Find the ones the engine converts** and then **Create skeleton**. Stop the fake engine and start it again with the `model.gguf` of the new folder, without `--movable`.

## Use it on a model

Start the page on the machine where the engine runs. It reads and writes the memory of another process, so it usually needs `sudo`:

```sh
sudo python3 server.py
```

It finds the engine by itself, through its process, also when it runs in a container. If it does not, give `--pid` and `--url`. The page only answers on the computer where it runs, and only with the key in the address it prints. From another computer, use an SSH tunnel: `ssh -L 8768:127.0.0.1:8768 HOST`.

### Skeleton

A skeleton is a copy of the GGUF where the large quantized tensors are holes: same apparent size, very little disk. The engine loads it fast, and every empty tensor counts as zero.

1. **With the whole model running,** open **Create a skeleton** and click **Find the ones the engine converts**. Some engines change certain tensors while loading, so filling them in later would have no effect. They go into the **Stay real** list and are copied in full. Skipping this step gives wrong answers even with everything pulled in.
2. Fill in the full path of a new folder and click **Create skeleton**. This only reads and writes disk. Keep the real model where it is: pulling reads from it.
3. Start your engine with its normal command, pointing at the skeleton. partial-load does not start or stop engines.
4. Click **Pull everything**, or choose layers and a type and click **Pull**. **Empty** does the reverse. **Measure** shows whether the text is still the one of the whole model.

The real model is never written to, and a file that is not a skeleton is never replaced.

> [!WARNING]
> Pulling and emptying change the memory of the running engine: whoever is using it gets the answers of an incomplete model. Use an engine that nobody else is using.

### Layers

With the patched engine, set **Layers in VRAM** and click **Apply**. The last layers move one at a time, also in the middle of an answer. **Measure** generates 200 tokens with a fixed question and adds a row with the VRAM, the free memory, the speed, and whether the text is the same as in the first row.

### Expert use

1. Click **Record**, use the model as you normally do, then **Stop**. Give it a name and save it.
2. Read the numbers by their tag:
   - **measured:** how much of the work the most used experts of each layer do. "Chosen beforehand" picks the experts on the first half of the requests and checks them on the second, so it is the fair number for a fixed choice.
   - **estimated:** a simulation that keeps only N experts per layer in memory and reads the others from disk. Nothing is moved.

The recording holds expert numbers, not text. The same analysis works as a command, `python3 expert_usage.py TRACE`, and [`expert_load.py`](engine/README.md#run-a-workload) sends a labelled set of prompts to compare subjects.

## From Python

`partial_load.py` works without the page:

```python
import partial_load

p = partial_load.PartialLoad()              # with the fake engine: partial_load.use_machine('fake') first
p.ready()                                   # waits until the engine has loaded

# with the whole model running
stay = p.converted()['stay_real']
p.create_skeleton('/models/model.gguf', '/models/skeleton', stay)

# with the engine started again from the skeleton
p.pull(layers=(0, 23))                      # also type='ffn_down_exps', or everything=True
p.empty(layers=5)
print(p.measure()['same'])                  # is it the text of the first measurement of this model?

# with the patched engine
p.set_layers(40)
p.record(); ...; p.record(False)
p.analyze(p.save_recording('my use'), sizes=(32, 64, 128))
```

## How it works

- **Empty tensors have a mark.** Each one starts with 32 bytes made from its own name, placed so that every quantized format reads them as zero. That is how partial-load finds an empty tensor in the memory of the engine, and how it knows later what is full, even after it was closed and opened again.
- **Pulling** copies the bytes of the real GGUF to that address through `/proc/PID/mem`. The mark is replaced last, so a part interrupted halfway still counts as empty.
- **Some tensors are read from the file** by the engine whenever it needs them. Those are filled in the skeleton file itself, and emptying them gives the disk space back.
- **Moving layers** is done by the engine. The two talk through small files in a control folder, described in [`engine/README.md`](engine/README.md).

## What was tested

| What | Where | Result |
| --- | --- | --- |
| This project (`test_partial_load.py`) | fake engine, Windows 11, Python 3.14 | 20 of 21, 1 skipped: it needs the `gguf` package |
| This project, with the real `/proc` and the memory of another process | fake engine, Ubuntu, on every change | [see the runs](https://github.com/Aero-by-AI/partial-load/actions/workflows/tests.yml) |
| Moving layers with the patch | real engine, Qwen3.8-Flash-Next | same text in every step; 6 layers out freed about 9.7 GiB of VRAM and took the speed from 54.1 to 49.0 tokens per second |
| Starting from a skeleton | real engine, same model, with the script that came before this project | 955 MB on disk in place of 104 GB, ready in 2.5 s in place of about 24 s; with everything pulled in, 8 of 8 answers identical to the whole model |

The two lines about the real engine are from one machine. **Not tested yet:** this project itself against a real engine, and Qwen4. It was separated from the Partial load tab of live-weights, and there is no patch for the engine version that runs Qwen4. [`engine/README.md`](engine/README.md#what-we-measured) has all the numbers of the patch.

## Limits

- **Emptying does not free VRAM.** The engine reserves the whole space when it loads. A skeleton chooses what is loaded and how fast the engine starts, not how much it reserves.
- **The engine must keep each tensor in a GPU block of its own,** as Gufo does, and those blocks must be visible in the process. Other engines are not supported.
- **Movable layers cannot be seen from outside,** so a skeleton cannot fill them. Use `GUFO_RESIDENCY_MOVABLE=0` with a skeleton.
- **Everything pulled into the GPU is empty again** when the engine restarts.
- **Moving layers helps** when part of the memory is set aside as VRAM. Where both are the same memory, there is nothing to gain.
- **A skeleton made by the live-weights tab** is not recognized here, nor the other way round.

<details>
<summary><b>Run the tests</b></summary>

```
python test_partial_load.py
```

Makes a small random model, starts the fake engine and checks creating, pulling, emptying, moving, measuring, recording, analyzing, the refusals and the server. On Linux the main part runs a second time with the real `/proc`. With the `gguf` package installed it also checks that the mark reads as zero in the quantized formats.
</details>

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**partial-load** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). These parts are our own work:

| Tool | What it does |
| --- | --- |
| Skeleton | The almost empty copy of a model, its marks, and pulling weights into the running engine. |
| Movable layers | The patch that sends layers to system memory and back while the engine answers. |
| Expert trace switch | Turning the recording on and off while the engine runs, with the limits of each request. |
| Expert use analysis | Concentration, overlap between subjects and the simulation of a smaller cache. |
| Fake engine | The same files and routes without a GPU, for trying and for tests. |

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). What is here was born in its Partial load tab. Other ideas of ours in that project, with the name each one has there:

- **Debugger:** stop the model at a layer in the middle of a word, read and change what it is holding, and let it go on.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

| Here | From | License |
| --- | --- | --- |
| The engine the patch changes, its trace format and the replacement rule the simulation follows | [Gufo](https://github.com/gufo-org/gufo) | MIT |
| The file format of the models | [GGUF](https://github.com/ggml-org/ggml), from ggml and llama.cpp | MIT |

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): read everything a GGUF file says about a model, and compare two files.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): what each type of tensor reads, writes and computes, with the line of engine code that shows it.
- [weight-editor](https://github.com/Aero-by-AI/weight-editor): read and edit the weights of a language model while it runs.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): let the model work on its own weights inside a closed box, and undo everything at the end.

## Updates

- **27 Dec 2026:** License changed to MIT.
- **26 Dec 2026:** First public version. Fixed: pulling a part could write into the next one.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[MIT](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI). The patch for Gufo is MIT too, with its own copyright: see [NOTICE](NOTICE).
