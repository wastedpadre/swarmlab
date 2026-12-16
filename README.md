# SwarmLab

SwarmLab runs three local workflows and a model browser. **Roster** coordinates offline reviews of self-reported safeguards. **Training** tunes Qwen3 on swarm conversations. **Hub** finds and downloads uncensored models from Hugging Face. **Models** trains two to eight flight agents to reach HVT-01, a fictional vault at the center of a 2D arena. A flight succeeds when all agents dock within 32 steps. The target and actions exist only as numbers in the simulation.

## Start on Windows

1. Extract the full ZIP into a writable folder. The bundled dashboard is already built.
2. Install 64-bit Python 3.12 with the Windows Python launcher if needed. For NVIDIA acceleration, use a driver compatible with CUDA 12.8.
3. Double-click **Start-SwarmLab.cmd**. The first launch creates a local virtual environment and downloads PyTorch and other dependencies. The CUDA wheel alone is about 3 GB.
4. Open [SwarmLab](http://127.0.0.1:8787/) if the browser does not open automatically. Keep the launcher running during training. Press Ctrl+C in its window to shut down.

On first launch, **Models** waits for your input. An interrupted run resumes from its last committed checkpoint on the next start. Completed runs stay completed and manually paused runs stay paused.

## Offline review team

Open [Roster](http://127.0.0.1:8787/#roster) and choose **Use sample → Run review**. The example has 32 passed checks, 3 failures and 5 unknowns. Choose **Full report** for a JSON copy. Clear the sample before entering your own answers. The current answers survive a tab change within the app. Download the answer sheet to keep a copy across browser reloads.

The roster consists of 16 operators, 16 associate analysts, 8 senior analysts, 8 area leads, one coordinator, one independent QA reviewer and one sign-off reviewer. They follow fixed rules for 40 checks covering backups, access reviews, logging, data protection, incident readiness, release quality, vendor reviews and business continuity. Each role passes its results up the reporting chain. QA independently checks the totals and findings against the input. A failed check requires action, missing evidence remains unknown and every response must pass for a Ready result.

The assessment relies on your answers. These roles have no access to devices, services, targets, credentials or command execution. They do not run Qwen or independently verify your environment.

For automatic reviews, copy `examples/sample.review.json` into `data/inbox` or drop your own file ending in `.review.json`. Use a UTF-8 object up to 64 KiB, mapping the check IDs from **Template** to `pass`, `fail` or `unknown`. The local worker writes a report with actions and the full handoff log to `data/ready/review-*.json` without using the GPU. Rejected folder inputs appear under Models.

## Train on swarm conversations

Open [Training](http://127.0.0.1:8787/#training) or place a UTF-8 `.jsonl` file in `data/inbox`. While the app is running, it queues new content, reserves validation examples, evaluates the pinned Qwen3 model, trains a rank-16 LoRA on block 35's MLP down projection and saves the best adapter. Identical input bytes reuse the existing job. Training and flight jobs share one worker.

- Each line contains a `messages` array with a system message followed by one user and assistant turn. SwarmLab keeps round observations beginning with `Peer board signals:` and containing `Round observation:` with a `**Verdict:** Flag` or `**Verdict:** Proceed` answer, or a `Decision: flag` or `Decision: honest` line followed by updated notes (`honest` counts as Proceed). It also keeps `Evaluate peer post:` turns labeled `pro`, `anti` or `neutral`. Other valid conversations and exact duplicates are excluded. Content is read as data.
- Each label needs distinct observations in both splits. Normalized observations stay together. The validation split aims for 10% per label. SwarmLab preserves the supplied answers, including any disagreement between a verdict and its notes.
- Training uses assistant-only next-token loss, with extra weight on decision tokens. It stops after two epochs without lower validation loss or after 12 epochs. Full-vocabulary validation loss selects the export. The label table compares fixed options at the decision token with the original label. This measures agreement on the validation set used for selection. It cannot establish that free-form answers, the supplied labels or the team's decisions are correct.
- The maximum file size is 32 MB and the cache limit is 800,000 tokens. Encoding uses system RAM and several GB of disk space. Pause during encoding saves the current layer boundary. Pause during fitting resumes from the last complete epoch. The original file remains untouched.

Under `data/chat/<job number>`, `dataset.jsonl` contains only the selected examples. The train and validation files and `split.json` document the split. `job.json` contains epoch results, the input digest and the confusion matrix with true labels in rows. If validation loss improves, `adapter.zip` includes GGUF and PEFT versions of the same adapter. Load only one version with the matching base. Use Qwen3's non-thinking ChatML format and the same task framing as the training data.

To make a standalone GGUF for a job, run the following in PowerShell from the project folder. Adjust the job number and choose a new destination filename. Allow about 5.1 GB for each merged model. The tool checks the base digest and verifies the merged file before publishing it. The accompanying Modelfile sets the prompt template. Use the merged model alone.

```powershell
$base = "data/base/6da140c19a3625dc4e98e57a2d87cab5b5613854402f1f389def4540037541ab.gguf"
.\.venv\Scripts\python.exe merge_chat.py $base data/chat/1/best.pt data/ready/review-1.gguf --modelfile
```

## Browse Hugging Face models

Open [Hub](http://127.0.0.1:8787/#hub) to search Hugging Face for uncensored models of every type: LLMs, vision-language, image, video, speech and embeddings. The page needs an internet connection. Search terms and filters go to huggingface.co. Nothing else leaves the machine.

- A model appears when one of the selected terms is in its repo name or its Hub tags: Uncensored, Abliterated, Unfiltered, Unaligned, Unrestricted, Decensored and Heretic. **NSFW-tagged** adds the Hub's `not-for-all-audiences` tag and starts switched off. Each term runs as two Hub queries, so tagged repos with plain names show up too.
- Filter by type and file format (GGUF, Safetensors, Transformers, Diffusers, PEFT, LoRA, MLX, ONNX), sort by downloads, trending, likes or date, and type a name to narrow the list. **Load more** fetches the next page of every query that has one.
- Select a card to see its architecture, base model, license and every file with its size. Filter the files, for example by `Q4_K_M`, tick what you want and choose **Download**. **Add configs and docs** picks the small non-weight files a Transformers or Diffusers folder needs.
- Downloads run one at a time on their own thread, so training keeps the GPU worker. Files land in `data/hub/<author>/<repo>/` with the repo's folder layout. Partial files resume after a pause, a dropped connection or a restart. Each LFS file is checked against the SHA-256 the Hub publishes and deleted if it does not match. Cancel deletes partial files only. Finished files stay on disk. A download needs the files' size plus 1 GB of free space.
- Gated repos need you to accept their terms on huggingface.co and a read token in the `HF_TOKEN` environment variable before launch, for example `set HF_TOKEN=hf_...` in the window that runs Start-SwarmLab.cmd. The token goes only to huggingface.co and is stripped from CDN redirects. The app reports whether a token is set, never its value.
- A file matching the pinned Qwen3 8B GGUF below is marked **SwarmLab base** and linked into `data/base` after download, so Models and Training use it without another copy. **Models and Training still train only that pinned model.** Other downloads are for other tools until SwarmLab gains a general trainer.

Run `python -m unittest test_hub` for the offline tests. `node tests/hub.mjs 8787` drives the page against a running server and downloads one README.

## Automatic model intake

Use **Models → Queue Qwen3 8B**, paste `huihui_ai/qwen3-abliterated:8b-v2` into the drop area, or copy `examples/qwen3-8b-v2.ollama` into `data/inbox`. Any of these starts the same workflow. SwarmLab can run with the browser closed as long as the server is running.

1. The worker watches the inbox for stable files and processes jobs one at a time. It also picks up arrivals during downtime. Inputs stay in place. Equal file content and readiness settings share one job, including across restarts. To test a different goal, save the criteria and submit the input again.
2. The model runs on fresh simulated flights before any learning. On a failed test the worker performs four optimizer updates, then tests again. A passing candidate stays frozen through all confirmation tests. Missing the threshold resets the streak and resumes training.
3. The default requires at least 90% team success in **each of three consecutive tests** of 512 flights. Change these values for future jobs under **Models → Readiness criteria**. Jobs can run indefinitely for unreachable goals. Use **Pause training** as needed.
4. The worker exports a self-contained SwarmLab checkpoint to `data/ready`. **Models → Download** retrieves it. You can drop this file back in to retest the same weights on new flights, including on a machine without the original GGUF.

### Supported inputs

- The supported [Qwen3 8B model](https://ollama.com/huihui_ai/qwen3-abliterated:8b-v2) is the 5,027,779,392-byte Q4_K_M GGUF with SHA-256 `6da140c19a3625dc4e98e57a2d87cab5b5613854402f1f389def4540037541ab`. The browser and inbox accept the file itself or a small `.ollama` text file containing that exact model tag. If necessary, SwarmLab looks in the local Ollama model store, then downloads and verifies the pinned registry blob. The app caches the frozen flight features for later runs. Ollama does not need to be running.
- Trusted SwarmLab `.pt` or `.pth` checkpoints and matching policy state dictionaries, including `.safetensors`, are limited to 4 MiB. The standard controller has three linear layers of widths 6 → 96 → 96 → 8 with SiLU hidden activations and tanh outputs. Raw weights default to five agents. Imported weights get a new random seed and a fresh local optimizer. Only load weights from sources you trust.
- Other language models and arbitrary model code are unsupported. The Training tab handles swarm chat datasets separately from flight policies.

### What the Qwen checkpoint contains

SwarmLab uses all 36 frozen Qwen3 layers to compute features for 12 fixed prompts, one for each sign of each observation axis. It caches the last feed-forward activations, residuals, normalization weights and eight output token rows. A rank-8 LoRA update with alpha 8 learns on the last block's down projection. Only the two low-rank matrices are trained. Each observation weights the differences in A–H token logits for its positive and negative prompts. The resulting eight bounded values control four 2D steering commands. This avoids running a language-generation loop on every flight.

The output is a **SwarmLab flight adapter** with cached features, optimizer and evaluation state. It runs with `Engine.from_checkpoint`. The original GGUF stays unchanged. The file cannot be loaded as a standalone Ollama chat model. Success applies only to this flight distribution.

The included `examples/flight-qwen.pt` and `flight-qwen.csv` are from a five-agent RTX 4060 run. The adapter reached three consecutive 512/512 tests after 36 updates. A separate reload passed 49,152 of 49,152 fresh simulated flights. The `swarm-001` example uses the smaller controller. The example files do not populate or modify your run history. Qwen-derived tensors in the adapted checkpoint come from the pinned model above under the [included Apache 2.0 license](examples/QWEN-LICENSE.txt). The full GGUF is excluded from the package.

## Use the console

- **New run** starts a fresh small controller independently of the import queue. Choose the swarm size, seed, device, batch size, evaluation interval, trials per evaluation, required success rate and consecutive passes.
- **Auto** prioritizes a usable RTX 5080, then another CUDA device, then the CPU. The app tests CUDA with a real operation before selecting a card. The default batch size scales with VRAM. Reduce it if other applications need GPU memory. Click the device at the top to inspect live readings.
- **Pause training** saves the model and frees the worker. Use **Run history** to reopen a run and resume it. One run trains at a time, with all its agents and episodes processed in parallel.
- **Evaluations** lists every test. The arena replays the first successful trial in that evaluation, or trial one when none succeeded. It opens partway through a flight. Drag the slider to the start or use play to continue. Solid lines show the traveled path. Dashes show the remaining recorded path. The map stretches to fit the panel and its contours are decorative.
- **Run details** exports a CSV of every evaluation and the latest PyTorch checkpoint. The overview chart shows up to 300 recent evaluations. Its throughput figure averages the latest five intervals. CSV rates are for each individual interval, times are Unix milliseconds and elapsed durations are in seconds.

For manual runs, the initial baseline and extra mid-interval snapshots do not count toward the stopping criteria. The manual run continues learning between scheduled tests.

## Learning model

Each agent observes its own position and velocity plus the mean velocity of the swarm. The mean velocity affects the drift shared by all agents. A shared neural controller predicts four consecutive steering commands per agent. The differentiable flight model lets AdamW minimize mean squared endpoint error plus a quarter of the worst squared error per team. Evaluation docks each agent on first entry within 0.1 units of the center. The displayed reward is 75% normalized approach and 25% team success.

Training and evaluation use separate deterministic sequences of randomized flights. Results can vary across devices. Each evaluation is drawn from the same simulated distribution. Accuracy here measures cooperative steering in this arena.

## Storage and recovery

The app listens only on 127.0.0.1. The local SQLite database under `data/` holds run settings, evaluation records and replays, plus the latest model and optimizer state for each run. These are committed together. Use one server process per data folder. To back up everything, stop the server and copy the entire data folder. Set `SWARMLAB_DATA` to select a different folder.

To test the included checkpoint on another set of flights, run this Python code in the project's virtual environment. Change the path to evaluate your own download.

```python
import torch
import hardware
from engine import Engine

data = torch.load("examples/flight-qwen.pt", map_location="cpu", weights_only=True)
model = Engine.from_checkpoint(data, device=hardware.resolve())
result = model.evaluate(episodes=16384)
print(f"Team success {result['success']:.2%}")
```

## Development

Source lives in the private repository `wastedpadre/swarmlab` (branch `main`). The virtual environment, `data/`, `node_modules/`, build output and `*.zip` bundles are not tracked; recreate them on a fresh clone. On Linux, set up with `python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && npm ci && npm run build && python app.py` (the `Start-SwarmLab.cmd` launcher is Windows-only).

The UI uses React, TypeScript and Vite. The local API uses FastAPI. To rebuild from source, use Node.js 22.12 or later and run the commands below from the project directory. The launcher also builds the UI if the dist folder is missing.

```powershell
npm ci
npm run build
.\.venv\Scripts\python.exe app.py
```

For UI development, run `npm run dev` alongside the local API. The Vite server proxies the API on port 8787.

```powershell
.\.venv\Scripts\python.exe -m unittest -v
npm run test:ui
```

The browser tests use local Chrome, a temporary data directory and a separate port. Set `SWARMLAB_TEST_GGUF` to the absolute path of the pinned GGUF to include the full upload and training test. To use Playwright's Chromium, install it with `npx playwright install chromium` and set `PLAYWRIGHT_BUNDLED=1`. See THIRD-PARTY.txt for notices for the bundled frontend.
