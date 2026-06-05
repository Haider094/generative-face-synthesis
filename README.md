# Generative Models for Face Synthesis

End-to-end implementations of four generative deep learning architectures trained on the [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) dataset.

## Models

| Script | Architecture | Task |
|---|---|---|
| `cvae_celeba.py` | Convolutional VAE | Unsupervised face generation & latent interpolation |
| `gan_celeba.py` | DCGAN vs MLP-GAN | Architecture comparison — conv vs fully-connected generator/discriminator |
| `stable_diffusion.py` | Stable Diffusion (KerasCV) | Text-to-image generation with guidance scale ablation |
| `pix2pix.py` | U-Net + PatchGAN | Conditional image-to-image translation (edges → faces) |

## Results

### CVAE — Latent Space Interpolation
Smooth traversal between two random latent vectors demonstrates a well-structured latent space.

![Latent Interpolation](cvae_outputs/latent_interpolation.png)

### DCGAN vs MLP-GAN — Architecture Comparison
Side-by-side comparison of convolutional and fully-connected generator outputs after identical training.

![GAN Comparison](gan_outputs/comparison_final.png)

### Stable Diffusion — Prompt Gallery
Four diverse prompts generated at 256×256, with a guidance scale ablation study.

![Prompt Gallery](stable_diffusion_outputs/prompt_gallery.png)

### pix2pix — Edge-to-Face Translation
U-Net generator conditioned on Canny edge maps translates sketches to photorealistic faces.

![pix2pix Showcase](pix2pix_outputs/final_showcase.png)

## Setup

```bash
pip install tensorflow keras-cv opencv-python matplotlib numpy
```

Download CelebA and place images at:
```
celeba_data/img_align_celeba/img_align_celeba/*.jpg
```

## Usage

Each script is self-contained and writes outputs to its own directory:

```bash
python cvae_celeba.py          # -> cvae_outputs/
python gan_celeba.py           # -> gan_outputs/
python stable_diffusion.py     # -> stable_diffusion_outputs/
python pix2pix.py              # -> pix2pix_outputs/
```

## Tech Stack

- TensorFlow 2.x / Keras
- KerasCV (Stable Diffusion pipeline)
- OpenCV (Canny edge detection for pix2pix)
- CelebA (~200k aligned face images)
