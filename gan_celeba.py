import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

NOISE_DIM    = 100
BATCH_SIZE   = 128
IMAGE_SIZE   = 32
EPOCHS       = 5
MAX_IMAGES   = 20_000
NUM_EXAMPLES = 16

OUTPUT_DIR = "gan_outputs"
os.makedirs(os.path.join(OUTPUT_DIR, "dcgan"),  exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "mlpgan"), exist_ok=True)

CELEBA_DIR = os.path.join("celeba_data", "img_align_celeba", "img_align_celeba")


def load_and_preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
    img = (img - 127.5) / 127.5
    return img


print("Loading CelebA ...")
all_files = tf.data.Dataset.list_files(os.path.join(CELEBA_DIR, "*.jpg"), shuffle=True)
num_batches = MAX_IMAGES // BATCH_SIZE

train_dataset = (
    all_files
    .take(MAX_IMAGES)
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(2_000)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)
print(f"Dataset ready: {MAX_IMAGES} images, {num_batches} batches/epoch\n")

seed = tf.random.normal([NUM_EXAMPLES, NOISE_DIM], seed=42)


def make_dcgan_generator():
    return tf.keras.Sequential([
        tf.keras.layers.Dense(4 * 4 * 256, use_bias=False,
                              input_shape=(NOISE_DIM,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Reshape((4, 4, 256)),
        tf.keras.layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2DTranspose(3, 4, strides=2, padding="same",
                                        use_bias=False, activation="tanh"),
    ], name="dcgan_generator")


def make_dcgan_discriminator():
    return tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, 4, strides=2, padding="same",
                               input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(64, 4, strides=2, padding="same"),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv2D(128, 4, strides=2, padding="same"),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1),
    ], name="dcgan_discriminator")


def make_mlp_generator():
    flat_dim = IMAGE_SIZE * IMAGE_SIZE * 3
    return tf.keras.Sequential([
        tf.keras.layers.Dense(256, input_shape=(NOISE_DIM,), use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(512, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(1024, use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dense(flat_dim, activation="tanh"),
        tf.keras.layers.Reshape((IMAGE_SIZE, IMAGE_SIZE, 3)),
    ], name="mlp_generator")


def make_mlp_discriminator():
    return tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        tf.keras.layers.Dense(1024),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(512),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(256),
        tf.keras.layers.LeakyReLU(0.2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1),
    ], name="mlp_discriminator")


cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def discriminator_loss(real_output, fake_output):
    return (cross_entropy(tf.ones_like(real_output),  real_output) +
            cross_entropy(tf.zeros_like(fake_output), fake_output))


def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)


def train_step(images, generator, discriminator, gen_opt, disc_opt):
    noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated    = generator(noise, training=True)
        real_output  = discriminator(images,    training=True)
        fake_output  = discriminator(generated, training=True)
        gen_loss     = generator_loss(fake_output)
        disc_loss    = discriminator_loss(real_output, fake_output)

    gen_opt.apply_gradients(
        zip(gen_tape.gradient(gen_loss, generator.trainable_variables),
            generator.trainable_variables))
    disc_opt.apply_gradients(
        zip(disc_tape.gradient(disc_loss, discriminator.trainable_variables),
            discriminator.trainable_variables))
    return gen_loss, disc_loss


def denorm(x):
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


def save_images(generator, epoch, label, out_subdir):
    imgs = denorm(generator(seed, training=False).numpy())
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(f"{label} — Epoch {epoch:02d}", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i]); ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, out_subdir, f"epoch_{epoch:02d}.png")
    plt.savefig(path, dpi=100); plt.close()


def train_gan(generator, discriminator, label, out_subdir):
    gen_opt  = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    disc_opt = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
    hist = {"epoch": [], "gen": [], "disc": []}

    print(f"\n{'='*55}")
    print(f" Training {label}  ({EPOCHS} epochs x {num_batches} batches)")
    print(f"{'='*55}")
    generator.summary()
    discriminator.summary()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        eg = ed = 0.0
        n  = 0
        for i, batch in enumerate(train_dataset):
            g, d = train_step(batch, generator, discriminator, gen_opt, disc_opt)
            eg += float(g); ed += float(d); n += 1
            if (i + 1) % 50 == 0:
                print(f"  {label} epoch {epoch} batch {i+1}/{num_batches} "
                      f"-- G:{eg/n:.4f} D:{ed/n:.4f}")

        hist["epoch"].append(epoch)
        hist["gen"].append(eg / n)
        hist["disc"].append(ed / n)
        print(f"  Epoch {epoch:2d}/{EPOCHS} | G:{eg/n:.4f} | D:{ed/n:.4f} | {time.time()-t0:.1f}s")
        save_images(generator, epoch, label, out_subdir)

    return hist


dc_gen  = make_dcgan_generator()
dc_disc = make_dcgan_discriminator()
dc_hist = train_gan(dc_gen, dc_disc, "DCGAN", "dcgan")
dc_gen.save_weights(os.path.join(OUTPUT_DIR, "dcgan", "generator.weights.h5"))
print("DCGAN weights saved.")

mlp_gen  = make_mlp_generator()
mlp_disc = make_mlp_discriminator()
mlp_hist = train_gan(mlp_gen, mlp_disc, "MLP-GAN", "mlpgan")
mlp_gen.save_weights(os.path.join(OUTPUT_DIR, "mlpgan", "generator.weights.h5"))
print("MLP-GAN weights saved.")

dc_imgs  = denorm(dc_gen(seed,  training=False).numpy())
mlp_imgs = denorm(mlp_gen(seed, training=False).numpy())

fig, axes = plt.subplots(4, 8, figsize=(16, 8))
fig.suptitle("Final Generated Faces — DCGAN (left 4) vs MLP-GAN (right 4)", fontsize=14)
for i in range(NUM_EXAMPLES):
    row, col = divmod(i, 4)
    axes[row, col].imshow(dc_imgs[i]);       axes[row, col].axis("off")
    axes[row, col + 4].imshow(mlp_imgs[i]);  axes[row, col + 4].axis("off")
axes[0, 1].set_title("DCGAN",   fontsize=11)
axes[0, 5].set_title("MLP-GAN", fontsize=11)
plt.tight_layout()
path = os.path.join(OUTPUT_DIR, "comparison_final.png")
plt.savefig(path, dpi=120); plt.close()
print(f"\nComparison image saved: {path}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Training Loss — DCGAN vs MLP-GAN", fontsize=14)
for ax, key, title in zip(axes, ["gen", "disc"],
                          ["Generator Loss", "Discriminator Loss"]):
    ax.plot(dc_hist["epoch"],  dc_hist[key],  label="DCGAN",   color="steelblue")
    ax.plot(mlp_hist["epoch"], mlp_hist[key], label="MLP-GAN", color="darkorange",
            linestyle="--")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_comparison.png"), dpi=100)
plt.close()
print("Loss comparison chart saved.")

print(f"\nAll outputs in ./{OUTPUT_DIR}/")
print("Done")
