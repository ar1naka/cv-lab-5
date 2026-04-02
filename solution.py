from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/v0.31.0/"
    "examples/dreambooth/train_dreambooth_lora.py"
)


def load_cfg(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_hf_train_script(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(SCRIPT_URL, path)


def build_prompt_plan(cfg: dict) -> list[tuple[str, str]]:
    g, t = cfg["generation"], cfg["train"]
    tok, gen, suf = t["token"], t["gender"], g["quality_suffix"]
    plan: list[tuple[str, str]] = []
    for i, p in enumerate(g["portraits"]):
        plan.append((f"portrait_{i}", f"{p.format(token=tok, gender=gen)}, {suf}"))
    for i, p in enumerate(g["token_scenes"]):
        plan.append((f"token_{i}", f"{p.format(token=tok, gender=gen)}, {suf}"))
    for i, p in enumerate(g["gender_scenes"]):
        plan.append((f"gender_{i}", f"{p.format(token=tok, gender=gen)}, {suf}"))
    return plan


def run_train(config_path: str, resume: str | None) -> None:
    cfg = load_cfg(config_path)
    train, paths, model = cfg["train"], cfg["paths"], cfg["model"]
    script = Path("scripts/train_dreambooth_lora_hf.py").resolve()
    ensure_hf_train_script(script)
    out = Path(paths["lora_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    instance = Path(paths["train_images_dir"]).resolve()
    if not instance.is_dir():
        raise FileNotFoundError(instance)

    mixed = "fp16" if model.get("torch_dtype", "float16") in {"float16", "fp16"} else "no"
    cmd: list[str] = [
        sys.executable, "-m", "accelerate.commands.launch", str(script),
        "--pretrained_model_name_or_path", model["base_model"],
        "--instance_data_dir", str(instance),
        "--instance_prompt", str(train["instance_prompt"]),
        "--output_dir", str(out),
        "--resolution", str(train["image_size"]),
        "--train_batch_size", str(train["train_batch_size"]),
        "--gradient_accumulation_steps", str(train["gradient_accumulation_steps"]),
        "--learning_rate", str(train["learning_rate"]),
        "--lr_scheduler", str(train["lr_scheduler"]),
        "--lr_warmup_steps", str(train["lr_warmup_steps"]),
        "--max_train_steps", str(train["max_train_steps"]),
        "--checkpointing_steps", str(train["save_every_steps"]),
        "--seed", str(cfg["seed"]),
        "--rank", str(8),
        "--with_prior_preservation",
        "--class_data_dir", str(Path(paths["class_images_dir"]).resolve()),
        "--class_prompt", str(train["class_prompt"]),
        "--num_class_images", str(train["num_class_images"]),
        "--prior_loss_weight", str(train["prior_loss_weight"]),
        "--dataloader_num_workers", str(train.get("num_workers", 0)),
    ]
    if mixed != "no":
        cmd += ["--mixed_precision", mixed]
    if model.get("revision") not in (None, "", "null"):
        cmd += ["--revision", str(model["revision"])]

    r = resume if resume is not None else train.get("resume_from_checkpoint")
    if r and str(r).strip().lower() not in {"", "null", "none", "~"}:
        cmd += ["--resume_from_checkpoint", str(r).strip()]

    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def run_generate(config_path: str, use_base: bool, lora_dir: str | None) -> None:
    import torch
    from diffusers import StableDiffusionPipeline

    cfg = load_cfg(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = {"float16": torch.float16, "fp16": torch.float16, "float32": torch.float32, "fp32": torch.float32}
    dtype = ds.get(cfg["model"]["torch_dtype"], torch.float16)
    mc = cfg["model"]
    rev = mc.get("revision")
    if rev in (None, "", "null"):
        rev = None
    pipe = StableDiffusionPipeline.from_pretrained(
        mc["base_model"], revision=rev, torch_dtype=dtype, safety_checker=None
    ).to(device)

    if not use_base:
        lp = Path(lora_dir or cfg["paths"]["lora_dir"]).resolve()
        wn = cfg["paths"].get("lora_weight_name")
        pipe.load_lora_weights(str(lp), weight_name=wn) if wn else pipe.load_lora_weights(str(lp))

    gdir = cfg["paths"]["generated_dir"]
    out = Path(gdir) / ("base_model" if use_base else "personalized_model")
    out.mkdir(parents=True, exist_ok=True)
    gen = cfg["generation"]
    base_seed = int(gen.get("seed", cfg["seed"]))
    per_image = bool(gen.get("per_image_seed", True))
    steps, guidance, npp = int(gen["num_inference_steps"]), float(gen["guidance_scale"]), int(gen["num_images_per_prompt"])

    manifest, idx, shared = [], 0, None
    for tag, prompt in build_prompt_plan(cfg):
        for _ in range(npp):
            g = torch.Generator(device=device).manual_seed(base_seed + idx) if per_image else (
                shared or torch.Generator(device=device).manual_seed(base_seed))
            if not per_image:
                shared = g
            img = pipe(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance, generator=g).images[0]
            fn = f"{idx:02d}_{tag}.png"
            img.save(out / fn)
            manifest.append((fn, prompt))
            idx += 1

    lines = ["# portraits | token_scenes | gender_scenes\n"] + [f"{a}\t{b}\n" for a, b in manifest]
    (out / "prompts.txt").write_text("".join(lines), encoding="utf-8")


def run_eval(config_path: str, reference_dir: str | None) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from facenet_pytorch import InceptionResnetV1, MTCNN
    from transformers import CLIPModel, CLIPProcessor

    cfg = load_cfg(config_path)
    root = Path(cfg["paths"]["generated_dir"])
    ft_m, bs_m = root / "personalized_model/prompts.txt", root / "base_model/prompts.txt"

    def read_manifest(p: Path) -> list[tuple[Path, str]]:
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            a, b = line.split("\t", maxsplit=1)
            rows.append((p.parent / a, b))
        return rows

    def clip_mean(items: list[tuple[Path, str]], dev: torch.device) -> float:
        m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev)
        pr = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        m.eval()
        s = []
        for path, prompt in items:
            inp = pr(text=[prompt], images=Image.open(path).convert("RGB"), return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                o = m(**inp)
                ie, te = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True), o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
                s.append((ie * te).sum(dim=-1).item())
        return float(np.mean(s)) if s else 0.0

    def face_mean(items: list[tuple[Path, str]], ref: Path, dev: torch.device) -> float:
        mtcnn = MTCNN(image_size=160, margin=0, device=dev)
        net = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
        embs = []
        for path in sorted(ref.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            f = mtcnn(Image.open(path).convert("RGB"))
            if f is None:
                continue
            with torch.no_grad():
                e = net(f.unsqueeze(0).to(dev)).squeeze(0)
            embs.append(e / e.norm())
        if not embs:
            raise RuntimeError(f"Нет лиц в {ref}")
        ref_e = torch.stack(embs).mean(0)
        ref_e = ref_e / ref_e.norm()
        scores = []
        for path, _ in items:
            f = mtcnn(Image.open(path).convert("RGB"))
            if f is None:
                continue
            with torch.no_grad():
                e = net(f.unsqueeze(0).to(dev)).squeeze(0)
            scores.append(torch.dot(ref_e, e / e.norm()).item())
        return float(np.mean(scores)) if scores else 0.0

    def tenengrad(items: list[tuple[Path, str]]) -> float:
        v = []
        for path, _ in items:
            g = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
            gy, gx = np.gradient(g)
            v.append(float(np.mean(gx * gx + gy * gy)))
        return float(np.mean(v)) if v else 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ft, bs = read_manifest(ft_m), read_manifest(bs_m)
    ref = Path(reference_dir) if reference_dir else Path(cfg["paths"]["train_images_dir"])
    gender = cfg["train"]["gender"]
    gkeys = [f"{gender} in a forest", f"{gender} in a city", f"{gender} in a beach"]
    filt = lambda rows: [(p, pr) for p, pr in rows if any(k in pr for k in gkeys)]

    report = {
        "clip_personalized": clip_mean(ft, device),
        "identity_cosine": face_mean(ft, ref, device),
        "quality_metric": "tenengrad_higher_better",
        "quality_personalized": tenengrad(ft),
        "clip_gender_base": clip_mean(filt(bs), device),
        "clip_gender_personalized": clip_mean(filt(ft), device),
    }
    report["clip_gender_delta"] = report["clip_gender_personalized"] - report["clip_gender_base"]

    outp = Path(cfg["paths"]["outputs_dir"])
    outp.mkdir(parents=True, exist_ok=True)
    rp = outp / "metrics_report.yaml"
    rp.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for k, v in report.items():
        print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")


def main() -> None:
    run_train("config.yaml", None)

    run_generate("config.yaml", False, None)

    run_eval("config.yaml", None)


if __name__ == "__main__":
    main()
