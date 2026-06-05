import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

LATENT_DIM    = 64
BATCH_SIZE    = 128
IMAGE_SIZE    = 32
EPOCHS        = 5
LEARNING_RATE = 1e-4
NUM_EXAMPLES  = 16
MAX_IMAGES    = 20_000

OUTPUT_DIR = "cvae_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CELEBA_DIR = os.path.join("celeba_data", "img_align_celeba", "img_align_celeba")


def load_and_preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE])
    img = (img - 127.5) / 127.5
    return img


print("Loading CelebA dataset ...")
all_files = tf.data.Dataset.list_files(os.path.join(CELEBA_DIR, "*.jpg"), shuffle=True)

train_dataset = (
    all_files
    .take(MAX_IMAGES)
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(2_000)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

num_batches = MAX_IMAGES // BATCH_SIZE
print(f"Using {MAX_IMAGES} images -> {num_batches} batches/epoch at batch size {BATCH_SIZE}")


class CVAE(tf.keras.Model):

    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = tf.keras.Sequential([
            tf.keras.layers.InputLayer(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
            tf.keras.layers.Conv2D(32, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Conv2D(64, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Conv2D(128, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.LeakyReLU(0.2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(latent_dim + latent_dim),
        ], name="encoder")

        self.decoder = tf.keras.Sequential([
            tf.keras.layers.InputLayer(shape=(latent_dim,)),
            tf.keras.layers.Dense(4 * 4 * 128),
            tf.keras.layers.Reshape((4, 4, 128)),
            tf.keras.layers.Conv2DTranspose(128, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2DTranspose(64, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2DTranspose(32, 4, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.Conv2DTranspose(3, 4, strides=1, padding="same",
                                            activation="tanh"),
        ], name="decoder")

    def reparameterise(self, mean, log_var):
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def encode(self, x):
        mean_logvar = self.encoder(x)
        return tf.split(mean_logvar, num_or_size_splits=2, axis=1)

    def decode(self, z, apply_sigmoid=False):
        out = self.decoder(z)
        return tf.sigmoid(out) if apply_sigmoid else out

    @tf.function
    def call(self, x):
        mean, log_var = self.encode(x)
        z = self.reparameterise(mean, log_var)
        return self.decode(z), mean, log_var

    def sample(self, n=NUM_EXAMPLES):
        z = tf.random.normal(shape=(n, self.latent_dim))
        return self.decode(z)


def compute_loss(model, x):
    mean, log_var = model.encode(x)
    z = model.reparameterise(mean, log_var)
    x_recon = model.decode(z)

    recon_loss = tf.reduce_mean(tf.reduce_sum(
        tf.square(x - x_recon), axis=[1, 2, 3]
    ))
    kl_loss = -0.5 * tf.reduce_mean(
        tf.reduce_sum(1.0 + log_var - tf.square(mean) - tf.exp(log_var), axis=1)
    )
    return recon_loss + kl_loss, recon_loss, kl_loss


optimizer = tf.keras.optimizers.Adam(LEARNING_RATE)
model = CVAE(LATENT_DIM)


@tf.function
def train_step(model, x, optimizer):
    with tf.GradientTape() as tape:
        total_loss, recon_loss, kl_loss = compute_loss(model, x)
    grads = tape.gradient(total_loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return total_loss, recon_loss, kl_loss


fixed_seed = tf.random.normal(shape=(NUM_EXAMPLES, LATENT_DIM), seed=42)


def denorm(t):
    return (t + 1.0) / 2.0


def save_generated_images(model, epoch, seed=fixed_seed):
    imgs = np.clip(denorm(model.decode(seed).numpy()), 0, 1)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    fig.suptitle(f"CVAE Generated Faces — Epoch {epoch:02d}", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i]); ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"generated_epoch_{epoch:02d}.png")
    plt.savefig(path, dpi=100); plt.close()
    return path


def save_reconstructions(model, batch, epoch):
    x_orig = batch[:8]
    x_recon, _, _ = model(x_orig)
    orig  = denorm(x_orig.numpy())
    recon = np.clip(denorm(x_recon.numpy()), 0, 1)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    fig.suptitle(f"Reconstructions — Epoch {epoch:02d}  (top=orig, bottom=recon)", fontsize=12)
    for i in range(8):
        axes[0, i].imshow(orig[i]);  axes[0, i].axis("off")
        axes[1, i].imshow(recon[i]); axes[1, i].axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"recon_epoch_{epoch:02d}.png")
    plt.savefig(path, dpi=100); plt.close()
    return path


print("\nModel summaries:")
model.encoder.summary()
model.decoder.summary()

for sample_batch in train_dataset.take(1):
    viz_batch = sample_batch

history = {"epoch": [], "total": [], "recon": [], "kl": []}

print(f"\nStarting training — {EPOCHS} epochs × {num_batches} batches\n")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    epoch_loss = epoch_recon = epoch_kl = 0.0
    n_batches = 0

    for i, batch in enumerate(train_dataset):
        total, recon, kl = train_step(model, batch, optimizer)
        epoch_loss  += float(total)
        epoch_recon += float(recon)
        epoch_kl    += float(kl)
        n_batches   += 1
        if (i + 1) % 50 == 0:
            print(f"  Epoch {epoch} batch {i+1}/{num_batches} — "
                  f"loss {epoch_loss/n_batches:.2f}")

    epoch_loss  /= n_batches
    epoch_recon /= n_batches
    epoch_kl    /= n_batches
    elapsed = time.time() - t0

    history["epoch"].append(epoch)
    history["total"].append(epoch_loss)
    history["recon"].append(epoch_recon)
    history["kl"].append(epoch_kl)

    print(f"Epoch {epoch:2d}/{EPOCHS} | Loss {epoch_loss:8.2f} | "
          f"Recon {epoch_recon:8.2f} | KL {epoch_kl:7.2f} | {elapsed:.1f}s")

    gen_path   = save_generated_images(model, epoch)
    recon_path = save_reconstructions(model, viz_batch, epoch)
    print(f"  -> Saved {gen_path} | {recon_path}")


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("CVAE Training Loss — CelebA", fontsize=14)
for ax, key, colour in zip(axes, ["total", "recon", "kl"],
                            ["steelblue", "darkorange", "green"]):
    ax.plot(history["epoch"], history[key], color=colour, marker="o")
    ax.set_title(key.capitalize() + " Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=100)
plt.close()
print("\nLoss curve saved.")

z1 = tf.random.normal([1, LATENT_DIM], seed=10)
z2 = tf.random.normal([1, LATENT_DIM], seed=99)
alphas = np.linspace(0, 1, 10)
z_interp = tf.concat([z1 * (1 - a) + z2 * a for a in alphas], axis=0)
interp_imgs = np.clip(denorm(model.decode(z_interp).numpy()), 0, 1)

fig, axes = plt.subplots(1, 10, figsize=(20, 2))
fig.suptitle("Latent Space Interpolation (z1 -> z2)", fontsize=12)
for i, ax in enumerate(axes):
    ax.imshow(interp_imgs[i]); ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "latent_interpolation.png"), dpi=100)
plt.close()
print("Latent interpolation saved.")

model.save_weights(os.path.join(OUTPUT_DIR, "cvae_celeba_weights.weights.h5"))
print(f"\nAll outputs in ./{OUTPUT_DIR}/")
print("Done")
