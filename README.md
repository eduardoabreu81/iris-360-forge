# 🌐 Iris 360 for Forge

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Gradio](https://img.shields.io/badge/Gradio-4.40-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/iris-360-forge)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Generate seamless 360° panoramas with **[Iris 360](https://huggingface.co/speridlabs/iris-360)** inside Forge Neo, using the checkpoint, settings and Generate button you already know. The model is built on FLUX.2 [klein] Base 9B.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - the WebUI itself keeps working as usual.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Not Supported](#-not-supported)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.1.0 - First Version

- **Text to panorama** - the Iris 360 **Fast** and **Dev** models in txt2img
- **Left and right edges that meet** - every panorama is closed before it is saved
- **360° viewer** - look around inside the panorama without leaving the WebUI
- **Iris 360 UI preset** - size, sampler, schedule, steps and CFG in one click

Full version history: [Changelog](https://github.com/eduardoabreu81/iris-360-forge/wiki/Changelog) on the wiki.

---

## 🎯 Features

### 🌐 Text to 360° Panorama

- Runs inside txt2img - no separate tab, no extra environment
- Describe the place in your own words: the extension adds the text the model expects around it
- Uses the same text encoder and VAE as FLUX.2 [klein] 9B - if you have Klein 9B, you already have them

### 🔗 Closed Seam

- The model paints a little past the right edge, and the extension blends that strip into the left one
- PNG files are marked as 360° photos, so viewers that read this information open them as a panorama

### 👀 360° Viewer

- Select a panorama in the gallery of **txt2img** or **Extras** and click **🌐** below it
- Drag to look around and scroll to zoom, or use the arrow keys, **+** and **-**. **F** is full screen, **Esc** closes
- The button shows up for any image exactly twice as wide as tall, from 1024 pixels wide

### 🎛️ Iris 360 Accordion

- **Allow people** - by default the prompt says that nobody is in the scene, as the model expects. This leaves that sentence out
- **Raw prompt** - sends your prompt exactly as you typed it

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Other models, plain FLUX.2 [klein] included, are not affected

---

## 📦 Installation

1. Open Forge Neo
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/iris-360-forge`
4. Click **Install** and restart the WebUI
5. Download the **[Iris-360-fast](https://huggingface.co/speridlabs/iris-360/tree/main/Iris-360-fast)** or **[Iris-360-dev](https://huggingface.co/speridlabs/iris-360/tree/main/Iris-360-dev)** folder (18.2 GB each) and turn it into one checkpoint with the script that comes with this extension. Run it from the Forge Neo folder:

```
python extensions/iris-360-forge/tools/convert_iris_360.py <the Iris-360-fast folder> models/Stable-diffusion/iris-360-fast_bf16.safetensors
```

6. Place the other files in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| Qwen3 8B text encoder | [`qwen_3_8b`](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/main/split_files/text_encoders) or the lighter `qwen_3_8b_fp8mixed` | `models/text_encoder` |
| FLUX.2 VAE | [`flux2-vae`](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B/tree/main/split_files/vae) | `models/VAE` |

7. Pick the **Iris 360** UI preset, the checkpoint, and the text encoder and VAE under **VAE / Text Encoder**

> [!Note]
> The original files do not load without this step. The script copies the weights without changing their values, and needs only Python and free disk space for the new file.
>
> Every step in detail, with the download command: **[Installation guide](https://github.com/eduardoabreu81/iris-360-forge/wiki/Installation)**.

---

## ⚙️ Recommended Settings

| Model | Sampler | Schedule type | Steps | CFG | Size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fast** | Euler | Iris 360 Fast | 8 | 1 | 3200x1600 |
| **Dev** | Euler | Iris 360 | 50 | 1 | 3200x1600 |

The UI preset starts with the **Fast** values. With **Schedule type** on **Automatic**, the extension picks the right one for the checkpoint.

---

## 💡 Tips

- Describe the place, not the format: words such as "360 panorama" are already added for you
- The model was made for **3200x1600**. Other sizes must be twice as wide as tall, with a width from 1024 to 8192 in steps of 32
- **Iris 360 Fast** works only with 8 steps. For another number of steps, use **Iris 360**
- To see the panorama as a place, click **🌐** below the gallery, or open the PNG in any 360° photo viewer
- In my tests with the graphics memory limited to 8 GB, the 3200x1600 panorama still came out, because Forge Neo keeps most of the model in system memory. That took more than 32 GB of RAM with the full `qwen_3_8b` text encoder
- Before uninstalling, switch the UI preset to another one

---

## 🚫 Not Supported

- **img2img, inpainting and reference images** - the panorama comes from the prompt alone
- **Hires. fix** - a second pass would break the seam. Upscale the finished panorama in **Extras**
- **Iris-360-dev-base** and the **int8** folders - use **Iris-360-fast** or **Iris-360-dev**

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[Iris 360](https://huggingface.co/speridlabs/iris-360)** by SperidLabs - the model
- **[FLUX.2](https://github.com/black-forest-labs/flux2)** by Black Forest Labs - the model Iris 360 is built on

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE). It covers this extension only. The Iris 360 weights, converted ones included, are under their own [noncommercial license](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE.md) and the [FLUX Non-Commercial License](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE-FLUX.md): read both before you use them.

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[📖 Wiki](https://github.com/eduardoabreu81/iris-360-forge/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/iris-360-forge/issues)** • **[Request Feature](https://github.com/eduardoabreu81/iris-360-forge/issues)** • **[Discussions](https://github.com/eduardoabreu81/iris-360-forge/discussions)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
