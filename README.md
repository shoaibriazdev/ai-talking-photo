# Video Face Clone Studio — AI Talking Photo to Video (English / Urdu)

**[Live page](https://shoaibriazdev.github.io/video-face-clone-studio/)** · [Download v1.0](https://github.com/shoaibriazdev/video-face-clone-studio/releases/latest)

**Photo + voice → talking video.** Upload one face photo and an audio clip. The face speaks the audio with natural lip-sync, facial expressions and head movement. Videos can run 10+ minutes. Free and open source.

![Video Face Clone Studio UI](docs/img/ui-english.jpg)

**Keywords:** AI talking avatar, photo to video, lip sync AI, talking photo, audio driven video, AI video generator, face animation, digital human, open source HeyGen alternative, Urdu AI tool, LongCat-Video-Avatar web UI, Gradio

---

## How it works

1. **Upload a photo**: one clear face, looking at the camera.
2. **Add audio**: upload an mp3/wav or record with the mic.
3. **Pick a scene preset** or write your own prompt (shop, offer, review, teacher, news, vlog).
4. **Click Generate**: the AI animates the face in sync with the voice, about one 3.2-second clip at a time, and joins the clips into one video.

The AI engine is Meituan's open-source **[LongCat-Video-Avatar 1.6](https://github.com/meituan-longcat/LongCat-Video)** (MIT). It is **not bundled** in this repo. `setup_runpod.sh` downloads the official engine and weights for you.

## What this project adds

- **Web app** (`studio/app.py`): photo/audio upload, mic recording, English ⇄ Roman Urdu switch, scene presets, automatic clip count, live log, demo mode
- **One-click cloud setup** (`setup_runpod.sh`): installs everything, downloads only the weights you need (~90 GB), starts the app
- **Scene presets** (`presets/prompts.json`): ready prompts for small businesses

## Requirements

- **NVIDIA GPU**: 1× A100 80GB or H100 (best). A 48GB card (A6000, L40S) works with `--int8`.
- About 120 GB free disk, Linux with CUDA 12.x
- It **will not run** on a normal laptop or Intel graphics. There you can only test the UI with `--demo`.

Easiest option: rent a GPU on [RunPod](https://www.runpod.io) or [Vast.ai](https://vast.ai) (roughly $1.5–2.5 per hour) and stop the pod when you're done.

## Quick start (RunPod)

1. Create a pod: template **RunPod PyTorch 2.x**, GPU **A100 80GB**, disk **150 GB**, expose HTTP port **7860**.
2. In the pod's terminal:
   ```bash
   git clone https://github.com/shoaibriazdev/video-face-clone-studio.git
   cd video-face-clone-studio
   bash setup_runpod.sh            # on a 48GB GPU:  bash setup_runpod.sh --int8
   ```
3. When setup finishes, the app starts on its own. In RunPod open **Connect → HTTP 7860**.
4. Add a photo and audio, pick a preset, click **Generate video**. The result is saved to `jobs/<time>/talking_video.mp4`.

Start it again later:
```bash
python studio/app.py            # --share = public link, --gpus 2 = 2 GPUs, --lang ur = Urdu
```

## Try the UI without a GPU (Windows / Mac)

```bash
pip install -r requirements.txt
python studio/app.py --demo
```
Demo mode only makes a preview (a slow zoom on your photo with your audio). Real lip-sync needs the GPU.

![Urdu UI](docs/img/ui-urdu.jpg)

## Settings

| Option | What it does |
|---|---|
| Language | Switches the whole UI between English and Roman Urdu |
| Resolution | 480p is faster. 720p looks better but needs more VRAM and time |
| Max video length | Long audio is cut at this point to save compute |
| Mode → Stable | Fewer face/hand distortions |
| Low VRAM (INT8) | Fits on 24–48GB GPUs |

## Use it responsibly

Only use **your own** photo and voice, or ones you have **permission** to use. Impersonating someone or using a face without consent is wrong and illegal in many countries. Label AI-generated videos when you post them.

## Credits & License

- Studio app, setup script and presets: © 2026 Shoaib Riaz, [MIT](LICENSE)
- AI engine and model weights: [LongCat-Video / LongCat-Video-Avatar](https://github.com/meituan-longcat/LongCat-Video) © 2025 Meituan, MIT. Paper: [arXiv 2510.22200](https://arxiv.org/abs/2510.22200)
