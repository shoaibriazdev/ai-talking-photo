"""
Video Face Clone Studio
=======================
Photo + voice  ->  talking video.

A simple English / Roman-Urdu web UI that runs Meituan's open-source
LongCat-Video-Avatar 1.6 model (MIT license). The engine is not bundled:
setup_runpod.sh downloads the official LongCat-Video repo next to this one, and this
app drives it.

Usage (on a GPU machine):
    python studio/app.py                 # http://0.0.0.0:7860
    python studio/app.py --share         # public gradio link
    python studio/app.py --lang ur       # start in Roman Urdu
    python studio/app.py --demo          # test the UI without a GPU (fake preview video)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "jobs"
PRESETS_FILE = ROOT / "presets" / "prompts.json"
# The LongCat-Video engine is NOT bundled; setup_runpod.sh clones it here
# (override with the LONGCAT_DIR environment variable).
LONGCAT_DIR = Path(os.environ.get("LONGCAT_DIR", ROOT / "LongCat-Video"))
DEMO_SCRIPT = LONGCAT_DIR / "run_demo_avatar_single_audio_to_video.py"
DEFAULT_CKPT = ROOT / "weights" / "LongCat-Video-Avatar-1.6"

# LongCat-Video-Avatar 1.6 timing (see run_demo_avatar_single_audio_to_video.py):
# 25 fps, 93 frames in the first clip, every next clip adds 93 - 13 = 80 frames.
FPS = 25
FIRST_CLIP_SEC = 93 / FPS          # 3.72 s
NEXT_CLIP_SEC = (93 - 13) / FPS    # 3.20 s


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_presets() -> dict[str, str]:
    data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    return {p["label"]: p["prompt"] for p in data["presets"]}


def media_duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def segments_for(seconds: float) -> int:
    if seconds <= FIRST_CLIP_SEC:
        return 1
    return 1 + math.ceil((seconds - FIRST_CLIP_SEC) / NEXT_CLIP_SEC)


def video_length(segments: int) -> float:
    return FIRST_CLIP_SEC + (segments - 1) * NEXT_CLIP_SEC


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        return len([l for l in out.stdout.splitlines() if l.strip().startswith("GPU")])
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return 0


def newest_mp4(folder: Path) -> Path | None:
    vids = sorted(folder.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return vids[-1] if vids else None


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def build_command(job: Path, args_ns, *, gpus: int, segments: int,
                  resolution: str, low_vram: bool, quality: str) -> list[str]:
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nproc_per_node={gpus}",
        str(DEMO_SCRIPT),
        f"--context_parallel_size={gpus}",
        f"--checkpoint_dir={args_ns.checkpoint_dir}",
        "--stage_1=ai2v",
        f"--input_json={job / 'input.json'}",
        f"--output_dir={job / 'output'}",
        f"--resolution={resolution}",
        f"--num_segments={segments}",
        "--model_type=avatar-v1.6",
        "--use_distill",
        "--lora_path=loraB/lora.safetensors",
    ]
    if quality == "stable":
        # More DMD influence early on -> fewer face/hand distortions (README tip 1).
        cmd += ["--mix_steps=6", "--mix_alpha=1.0"]
    else:
        cmd += ["--mix_steps=4", "--mix_alpha=1.0"]
    if segments > 1:
        cmd += ["--ref_img_index=10", "--mask_frame_range=0"]
    if low_vram:
        cmd.append("--use_int8")
    return cmd


def fake_preview(image: str, audio: str, seconds: float, out: Path) -> None:
    """Demo mode: still photo with slow zoom + the real audio, so the UI can be tested without a GPU."""
    frames = max(1, int(seconds * FPS))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", image, "-i", audio,
         "-filter_complex",
         f"[0:v]scale=832:480:force_original_aspect_ratio=increase,crop=832:480,"
         f"zoompan=z='min(zoom+0.0008,1.15)':d={frames}:s=832x480:fps={FPS},format=yuv420p[v]",
         "-map", "[v]", "-map", "1:a", "-t", f"{seconds:.2f}",
         "-c:v", "libx264", "-c:a", "aac", "-shortest", str(out)],
        check=True,
    )



# --------------------------------------------------------------------------- #
# Languages  (en = English, ur = Roman Urdu)
# --------------------------------------------------------------------------- #
T = {
    "en": {
        "header": (
            "# Video Face Clone Studio\n"
            "**Photo + voice → talking video.** Give a clear face photo and an audio clip "
            "(voice note, recording or mp3). The model makes the face speak in sync with the audio.\n\n"
            "<sub>Powered by the open-source "
            "[LongCat-Video-Avatar 1.6](https://github.com/meituan-longcat/LongCat-Video) "
            "model by Meituan (MIT). Only use your own photo/voice or ones you have permission for.</sub>"
        ),
        "demo_banner": "> ⚠️ **Demo mode**: testing the UI without a GPU. The output is a preview, not real lip-sync.",
        "photo": "1. Photo (face clearly visible)",
        "audio": "2. Audio (upload or record)",
        "preset": "3. Scene preset",
        "prompt": "Prompt (English). You can edit it after picking a preset",
        "settings": "Settings",
        "resolution": "Resolution (720p = more VRAM and time)",
        "max_len": "Max video length (seconds)",
        "mode": "Mode",
        "fast": "Fast",
        "stable": "Stable (fewer distortions)",
        "low_vram": "Low VRAM (INT8), for 24–48GB GPUs",
        "go": "Generate video",
        "result": "Result",
        "log": "Log",
        "tips": ("**Tips:** a well-lit photo looking straight at the camera works best · "
                 "use clean speech without background music · longer, detailed prompts give better results."),
        "err_photo": "Please upload a photo.",
        "err_audio": "Please upload or record audio.",
        "err_prompt": "Write a prompt or pick a preset.",
        "err_gpu": "No NVIDIA GPU found. Run this on RunPod/Vast.ai, or start with --demo.",
        "err_weights": "Model weights not found: {p}. Run setup_runpod.sh first.",
        "err_engine": "LongCat-Video engine not found in {p}. Run setup_runpod.sh first.",
        "plan": "Audio: {d:.1f}s  ->  video: ~{v:.1f}s  ({n} clip(s))",
        "cut": "Note: audio is longer than the {m}s limit, so only the first ~{v:.1f}s will be used.",
        "demo_run": "DEMO MODE: making a preview without a GPU (no real lip-sync).",
        "start": "Starting generation on {g} GPU(s)... (first load of the model takes a few minutes)",
        "clip": "Clip {i}/{n}",
        "fail": "ERROR: process exited with code {c}. Check the log above.",
        "no_file": "No video file was produced. Check the log.",
        "done": "Done -> {p}",
    },
    "ur": {
        "header": (
            "# Video Face Clone Studio\n"
            "**Photo + awaaz → bolti hui video.** Ek saaf chehre wali photo aur audio "
            "(voice note, recording ya mp3) dein. Model chehre ko audio ke saath bulwa dega.\n\n"
            "<sub>Powered by the open-source "
            "[LongCat-Video-Avatar 1.6](https://github.com/meituan-longcat/LongCat-Video) "
            "model by Meituan (MIT). Sirf apni ya ijazat wali photo/awaaz use karein.</sub>"
        ),
        "demo_banner": "> ⚠️ **Demo mode**: GPU ke baghair sirf UI test ho raha hai. Output asli lip-sync nahi hoga.",
        "photo": "1. Photo (chehra saaf ho)",
        "audio": "2. Audio (upload ya record)",
        "preset": "3. Scene preset",
        "prompt": "Prompt (English). Preset chunne ke baad edit kar sakte hain",
        "settings": "Settings",
        "resolution": "Resolution (720p = zyada VRAM aur waqt)",
        "max_len": "Video ki max lambai (seconds)",
        "mode": "Mode",
        "fast": "Fast",
        "stable": "Stable (kam distortion)",
        "low_vram": "Low VRAM (INT8), 24–48GB GPU ke liye",
        "go": "Video banao",
        "result": "Natija",
        "log": "Log",
        "tips": ("**Tips:** seedhi camera ki taraf dekhti, roshni wali photo best hai · "
                 "background music ke baghair saaf awaaz dein · lamba, detailed prompt behtar natija deta hai."),
        "err_photo": "Photo upload karein.",
        "err_audio": "Audio upload ya record karein.",
        "err_prompt": "Prompt likhein ya koi preset chunein.",
        "err_gpu": "NVIDIA GPU nahi mila. RunPod/Vast.ai par chalayein ya --demo use karein.",
        "err_weights": "Model weights nahi milay: {p}. Pehle setup_runpod.sh chalayein.",
        "err_engine": "LongCat-Video engine {p} mein nahi mila. Pehle setup_runpod.sh chalayein.",
        "plan": "Audio: {d:.1f}s  ->  video: ~{v:.1f}s  ({n} clip)",
        "cut": "Note: audio {m}s ki limit se lambi hai, sirf pehle ~{v:.1f}s istemal honge.",
        "demo_run": "DEMO MODE: GPU ke baghair sirf preview ban raha hai (asli lip-sync nahi).",
        "start": "{g} GPU par generation shuru... (pehli dafa model load hone mein kuch minute lagte hain)",
        "clip": "Clip {i}/{n}",
        "fail": "ERROR: process exit code {c}. Upar log dekhein.",
        "no_file": "Video file nahi bani. Log check karein.",
        "done": "Done -> {p}",
    },
}
LANGS = [("English", "en"), ("Urdu (Roman)", "ur")]


def generate(image, audio, preset_label, prompt, resolution, max_seconds,
             quality, low_vram, lang, progress=gr.Progress()):
    t = T.get(lang, T["en"])
    args_ns = APP_ARGS
    log: list[str] = []

    def say(msg: str):
        log.append(msg)
        return "\n".join(log[-200:])

    if not image:
        raise gr.Error(t["err_photo"])
    if not audio:
        raise gr.Error(t["err_audio"])
    prompt = (prompt or "").strip() or PRESETS.get(preset_label, "")
    if not prompt:
        raise gr.Error(t["err_prompt"])

    dur = media_duration(audio)
    use_sec = min(dur, float(max_seconds))
    segments = segments_for(use_sec)

    job = JOBS_DIR / (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    (job / "output").mkdir(parents=True, exist_ok=True)
    img_path = job / ("face" + Path(image).suffix.lower())
    aud_path = job / ("voice" + Path(audio).suffix.lower())
    shutil.copy(image, img_path)
    shutil.copy(audio, aud_path)
    (job / "input.json").write_text(json.dumps({
        "prompt": prompt,
        "cond_image": str(img_path),
        "cond_audio": {"person1": str(aud_path)},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    yield say(t["plan"].format(d=dur, v=video_length(segments), n=segments)), None
    if dur > use_sec:
        yield say(t["cut"].format(m=int(max_seconds), v=video_length(segments))), None

    # ---- demo mode ------------------------------------------------------- #
    if args_ns.demo:
        yield say(t["demo_run"]), None
        out = job / "output" / "demo_preview.mp4"
        fake_preview(str(img_path), str(aud_path), video_length(segments), out)
        yield say(t["done"].format(p=out)), str(out)
        return

    # ---- real generation -------------------------------------------------- #
    gpus = args_ns.gpus or gpu_count()
    if gpus == 0:
        raise gr.Error(t["err_gpu"])
    if not DEMO_SCRIPT.exists():
        raise gr.Error(t["err_engine"].format(p=LONGCAT_DIR))
    if not Path(args_ns.checkpoint_dir).exists():
        raise gr.Error(t["err_weights"].format(p=args_ns.checkpoint_dir))

    cmd = build_command(job, args_ns, gpus=gpus, segments=segments,
                        resolution=resolution, low_vram=low_vram, quality=quality)
    yield say(t["start"].format(g=gpus)), None
    yield say("$ " + " ".join(cmd)), None

    env = dict(os.environ)
    if gpus > 2:
        env["LONGCAT_A2A_WORKSPACE"] = "1"
    proc = subprocess.Popen(cmd, cwd=LONGCAT_DIR, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    done_clips = 0
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        if "Generating segment" in line:
            done_clips += 1
            progress(done_clips / segments, desc=t["clip"].format(i=done_clips, n=segments))
        yield say(line), None
    proc.wait()
    if proc.returncode != 0:
        yield say(t["fail"].format(c=proc.returncode)), None
        return

    out = newest_mp4(job / "output")
    if not out:
        yield say(t["no_file"]), None
        return
    final = job / "talking_video.mp4"
    shutil.copy(out, final)
    yield say(t["done"].format(p=final)), str(final)


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui() -> gr.Blocks:
    labels = list(PRESETS.keys())
    first = labels[1] if len(labels) > 1 else labels[0]
    t = T[APP_ARGS.lang]
    with gr.Blocks(title="Video Face Clone Studio") as ui:
        lang = gr.Radio(LANGS, value=APP_ARGS.lang, label="Language / Zabaan", container=False)
        header = gr.Markdown(t["header"])
        demo_banner = gr.Markdown(t["demo_banner"], visible=APP_ARGS.demo)
        with gr.Row():
            with gr.Column():
                image = gr.Image(label=t["photo"], type="filepath")
                audio = gr.Audio(label=t["audio"], type="filepath", sources=["upload", "microphone"])
                preset = gr.Dropdown(labels, value=first, label=t["preset"])
                prompt = gr.Textbox(label=t["prompt"], lines=4, value=PRESETS.get(first, ""))
                with gr.Accordion(t["settings"], open=False) as settings:
                    resolution = gr.Radio(["480p", "720p"], value="480p", label=t["resolution"])
                    max_seconds = gr.Slider(4, 300, value=60, step=1, label=t["max_len"])
                    quality = gr.Radio([(t["fast"], "fast"), (t["stable"], "stable")],
                                       value="fast", label=t["mode"])
                    low_vram = gr.Checkbox(label=t["low_vram"], value=False)
                go = gr.Button(t["go"], variant="primary")
            with gr.Column():
                video = gr.Video(label=t["result"])
                logs = gr.Textbox(label=t["log"], lines=18, max_lines=18, autoscroll=True)
        tips = gr.Markdown(t["tips"])

        def switch(code):
            x = T[code]
            return (
                gr.update(value=x["header"]),
                gr.update(value=x["demo_banner"]),
                gr.update(label=x["photo"]),
                gr.update(label=x["audio"]),
                gr.update(label=x["preset"]),
                gr.update(label=x["prompt"]),
                gr.update(label=x["settings"]),
                gr.update(label=x["resolution"]),
                gr.update(label=x["max_len"]),
                gr.update(label=x["mode"], choices=[(x["fast"], "fast"), (x["stable"], "stable")]),
                gr.update(label=x["low_vram"]),
                gr.update(value=x["go"]),
                gr.update(label=x["result"]),
                gr.update(label=x["log"]),
                gr.update(value=x["tips"]),
            )

        lang.change(switch, lang, [header, demo_banner, image, audio, preset, prompt, settings,
                                   resolution, max_seconds, quality, low_vram, go, video, logs, tips])
        preset.change(lambda l: PRESETS.get(l, ""), preset, prompt)
        go.click(generate, [image, audio, preset, prompt, resolution, max_seconds, quality, low_vram, lang],
                 [logs, video])
    return ui


def parse_args():
    p = argparse.ArgumentParser(description="Video Face Clone Studio")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Public gradio.live link")
    p.add_argument("--demo", action="store_true", help="No GPU: fake preview to test the UI")
    p.add_argument("--lang", choices=["en", "ur"], default="en", help="Starting UI language")
    p.add_argument("--gpus", type=int, default=0, help="GPUs to use (0 = auto-detect)")
    p.add_argument("--checkpoint_dir", default=str(DEFAULT_CKPT))
    return p.parse_args()


APP_ARGS = parse_args() if __name__ == "__main__" else argparse.Namespace(
    host="0.0.0.0", port=7860, share=False, demo=True, lang="en", gpus=0,
    checkpoint_dir=str(DEFAULT_CKPT))
PRESETS = load_presets()

if __name__ == "__main__":
    JOBS_DIR.mkdir(exist_ok=True)
    build_ui().queue(max_size=8).launch(server_name=APP_ARGS.host, server_port=APP_ARGS.port,
                                         share=APP_ARGS.share)
