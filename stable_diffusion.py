import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import keras_cv

OUTPUT_DIR = "stable_diffusion_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_HEIGHT = 256
IMG_WIDTH  = 256

print("Loading Stable Diffusion model ...")
model = keras_cv.models.StableDiffusion(
    img_height=IMG_HEIGHT,
    img_width=IMG_WIDTH,
    jit_compile=False,
)
print("Model ready.\n")

PROMPTS = [
    {
        "id": "01_watercolor_portrait",
        "prompt": (
            "A serene watercolor portrait of a young woman surrounded by "
            "blooming cherry blossoms, soft pastel tones, impressionist style, "
            "highly detailed"
        ),
    },
    {
        "id": "02_futuristic_city",
        "prompt": (
            "A breathtaking futuristic city at night, cyberpunk aesthetic, "
            "neon reflections on wet streets, flying cars, towering skyscrapers "
            "with holographic advertisements, cinematic lighting"
        ),
    },
    {
        "id": "03_aurora_landscape",
        "prompt": (
            "Majestic aurora borealis over a snowy Scandinavian fjord, "
            "crystal clear reflection on the icy water, full moon, "
            "dramatic purple and green sky, photorealistic"
        ),
    },
    {
        "id": "04_fantasy_dragon",
        "prompt": (
            "An ancient dragon perched on a medieval castle tower at sunset, "
            "scales glittering gold and crimson, epic fantasy art, "
            "digital painting, highly detailed"
        ),
    },
]

NUM_STEPS      = 15
GUIDANCE_SCALE = 7.5
SEED           = 42

results = []

for item in PROMPTS:
    print(f"Generating: {item['id']} ...")
    t0 = time.time()

    imgs = model.text_to_image(
        prompt=item["prompt"],
        num_steps=NUM_STEPS,
        unconditional_guidance_scale=GUIDANCE_SCALE,
        seed=SEED,
        batch_size=1,
    )

    elapsed = time.time() - t0
    img_array = imgs[0]

    path = os.path.join(OUTPUT_DIR, f"{item['id']}.png")
    plt.imsave(path, img_array)
    print(f"  Saved {path}  ({elapsed:.1f}s)")

    results.append({**item, "image": img_array, "time": elapsed})

n    = len(results)
cols = 2
rows = (n + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5.5))
fig.suptitle("Stable Diffusion — Custom Prompt Gallery", fontsize=14, y=1.01)

for ax, res in zip(axes.flat, results):
    ax.imshow(res["image"])
    short = res["prompt"][:80] + "..." if len(res["prompt"]) > 80 else res["prompt"]
    ax.set_title(f"{res['id']}\n{short}", fontsize=7, wrap=True)
    ax.axis("off")

for ax in axes.flat[n:]:
    ax.axis("off")

plt.tight_layout()
grid_path = os.path.join(OUTPUT_DIR, "prompt_gallery.png")
plt.savefig(grid_path, dpi=120, bbox_inches="tight")
plt.close()
print(f"\nGallery grid saved: {grid_path}")

ablation_prompt = (
    "A majestic lion portrait in golden hour light, photorealistic, "
    "wildlife photography, ultra detailed mane, cinematic"
)
scales = [2.0, 7.5, 15.0]

print("\nRunning guidance scale ablation ...")
ablation_imgs = []
for gs in scales:
    imgs = model.text_to_image(
        prompt=ablation_prompt,
        num_steps=NUM_STEPS,
        unconditional_guidance_scale=gs,
        seed=SEED,
        batch_size=1,
    )
    ablation_imgs.append(imgs[0])
    print(f"  guidance_scale={gs:.1f}  done")

fig, axes = plt.subplots(1, len(scales), figsize=(len(scales) * 4, 4.5))
fig.suptitle("Effect of Guidance Scale on Same Prompt", fontsize=13)
for ax, img, gs in zip(axes, ablation_imgs, scales):
    ax.imshow(img)
    ax.set_title(f"guidance={gs}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
ablation_path = os.path.join(OUTPUT_DIR, "guidance_scale_ablation.png")
plt.savefig(ablation_path, dpi=120)
plt.close()
print(f"Ablation chart saved: {ablation_path}")

print("\n" + "=" * 55)
print("  Stable Diffusion — Generation Summary")
print("=" * 55)
print(f"  Model      : keras_cv StableDiffusion")
print(f"  Resolution : {IMG_HEIGHT}x{IMG_WIDTH}")
print(f"  Num steps  : {NUM_STEPS}")
print(f"  Guidance   : {GUIDANCE_SCALE}")
for r in results:
    print(f"  {r['id']:35s}  {r['time']:.1f}s")
avg = np.mean([r["time"] for r in results])
print(f"\n  Avg generation time: {avg:.1f}s per image")
print(f"  Outputs in: ./{OUTPUT_DIR}/")
print("Done")
