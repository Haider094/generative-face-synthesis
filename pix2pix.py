import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
import cv2

IMAGE_SIZE  = 128
BATCH_SIZE  = 32
EPOCHS      = 5
LAMBDA      = 100
MAX_IMAGES  = 20_000
OUTPUT_DIR  = "pix2pix_outputs"

os.makedirs(os.path.join(OUTPUT_DIR, "progress"), exist_ok=True)

CELEBA_DIR = os.path.join("celeba_data", "img_align_celeba", "img_align_celeba")


def make_edge_map(img_np):
    gray  = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edges = 255 - edges
    return np.stack([edges, edges, edges], axis=-1)


def load_and_preprocess(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMAGE_SIZE, IMAGE_SIZE],
                          method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    img = tf.cast(img, tf.uint8)

    def canny_fn(t):
        arr = t.numpy().astype(np.uint8)
        return make_edge_map(arr).astype(np.float32)

    edges = tf.py_function(canny_fn, [img], tf.float32)
    edges.set_shape([IMAGE_SIZE, IMAGE_SIZE, 3])

    real  = (tf.cast(img, tf.float32) - 127.5) / 127.5
    edges = (edges - 127.5) / 127.5

    stacked = tf.concat([edges, real], axis=-1)
    stacked = tf.image.resize(stacked, [143, 143])
    stacked = tf.image.random_crop(stacked, [IMAGE_SIZE, IMAGE_SIZE, 6])
    stacked = tf.image.random_flip_left_right(stacked)

    return stacked[:, :, :3], stacked[:, :, 3:]


print("Loading CelebA for pix2pix ...")
all_files = tf.data.Dataset.list_files(os.path.join(CELEBA_DIR, "*.jpg"), shuffle=True)

train_files = all_files.take(MAX_IMAGES)
val_files   = all_files.skip(MAX_IMAGES).take(MAX_IMAGES // 10)

train_dataset = (
    train_files
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(2_000)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)
val_dataset = (
    val_files
    .map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE, drop_remainder=True)
    .prefetch(tf.data.AUTOTUNE)
)

num_batches = MAX_IMAGES // BATCH_SIZE
print(f"Dataset ready: {MAX_IMAGES} train images, {num_batches} batches/epoch\n")


def downsample(filters, size, apply_batchnorm=True):
    block = tf.keras.Sequential()
    block.add(tf.keras.layers.Conv2D(
        filters, size, strides=2, padding="same",
        kernel_initializer=tf.initializers.RandomNormal(0., 0.02),
        use_bias=not apply_batchnorm))
    if apply_batchnorm:
        block.add(tf.keras.layers.BatchNormalization())
    block.add(tf.keras.layers.LeakyReLU())
    return block


def upsample(filters, size, apply_dropout=False):
    block = tf.keras.Sequential()
    block.add(tf.keras.layers.Conv2DTranspose(
        filters, size, strides=2, padding="same",
        kernel_initializer=tf.initializers.RandomNormal(0., 0.02),
        use_bias=False))
    block.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        block.add(tf.keras.layers.Dropout(0.5))
    block.add(tf.keras.layers.ReLU())
    return block


def make_generator():
    inputs = tf.keras.layers.Input(shape=[IMAGE_SIZE, IMAGE_SIZE, 3])

    down_stack = [
        downsample(64,  4, apply_batchnorm=False),
        downsample(128, 4),
        downsample(256, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
        downsample(512, 4),
    ]

    up_stack = [
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(512, 4, apply_dropout=True),
        upsample(256, 4),
        upsample(128, 4),
        upsample(64,  4),
    ]

    last = tf.keras.layers.Conv2DTranspose(
        3, 4, strides=2, padding="same",
        kernel_initializer=tf.initializers.RandomNormal(0., 0.02),
        activation="tanh")

    x = inputs
    skips = []
    for d in down_stack:
        x = d(x)
        skips.append(x)

    skips = list(reversed(skips[:-1]))
    for u, skip in zip(up_stack, skips):
        x = u(x)
        x = tf.keras.layers.Concatenate()([x, skip])

    x = last(x)
    return tf.keras.Model(inputs=inputs, outputs=x, name="unet_generator")


def make_discriminator():
    inp    = tf.keras.layers.Input(shape=[IMAGE_SIZE, IMAGE_SIZE, 3], name="input_image")
    target = tf.keras.layers.Input(shape=[IMAGE_SIZE, IMAGE_SIZE, 3], name="target_image")
    init   = tf.initializers.RandomNormal(0., 0.02)

    x = tf.keras.layers.Concatenate()([inp, target])

    x = tf.keras.layers.Conv2D(64,  4, strides=2, padding="same",
                                kernel_initializer=init)(x)
    x = tf.keras.layers.LeakyReLU()(x)

    x = tf.keras.layers.Conv2D(128, 4, strides=2, padding="same",
                                kernel_initializer=init, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    x = tf.keras.layers.Conv2D(256, 4, strides=2, padding="same",
                                kernel_initializer=init, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(512, 4, strides=1,
                                kernel_initializer=init, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(1, 4, strides=1, kernel_initializer=init)(x)

    return tf.keras.Model(inputs=[inp, target], outputs=x, name="patchgan")


loss_obj = tf.keras.losses.BinaryCrossentropy(from_logits=True)


def generator_loss(disc_gen_out, gen_output, target):
    gan_loss   = loss_obj(tf.ones_like(disc_gen_out), disc_gen_out)
    l1_loss    = tf.reduce_mean(tf.abs(target - gen_output))
    total_loss = gan_loss + LAMBDA * l1_loss
    return total_loss, gan_loss, l1_loss


def discriminator_loss(disc_real, disc_fake):
    return (loss_obj(tf.ones_like(disc_real),  disc_real) +
            loss_obj(tf.zeros_like(disc_fake), disc_fake))


generator     = make_generator()
discriminator = make_discriminator()
gen_optimizer  = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)
disc_optimizer = tf.keras.optimizers.Adam(2e-4, beta_1=0.5)

print("Generator summary:")
generator.summary()
print("\nDiscriminator summary:")
discriminator.summary()


@tf.function
def train_step(input_image, target_image):
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        gen_output = generator(input_image, training=True)
        disc_real  = discriminator([input_image, target_image], training=True)
        disc_fake  = discriminator([input_image, gen_output],   training=True)
        gen_total, gen_gan, gen_l1 = generator_loss(disc_fake, gen_output, target_image)
        disc_loss  = discriminator_loss(disc_real, disc_fake)

    gen_optimizer.apply_gradients(
        zip(gen_tape.gradient(gen_total, generator.trainable_variables),
            generator.trainable_variables))
    disc_optimizer.apply_gradients(
        zip(disc_tape.gradient(disc_loss, discriminator.trainable_variables),
            discriminator.trainable_variables))
    return gen_total, gen_gan, gen_l1, disc_loss


def denorm(x):
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


def save_progress(epoch, test_input, test_target):
    prediction = generator(test_input, training=False)
    n = min(4, test_input.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(9, n * 3))
    fig.suptitle(f"pix2pix Progress — Epoch {epoch:02d}", fontsize=13)
    for i in range(n):
        row_imgs = [denorm(test_input[i].numpy()),
                    denorm(prediction[i].numpy()),
                    denorm(test_target[i].numpy())]
        titles = ["Edge Map", "Generated", "Real Face"]
        for j, (ax, img, title) in enumerate(zip(axes[i], row_imgs, titles)):
            ax.imshow(img); ax.axis("off")
            if i == 0: ax.set_title(title, fontsize=10)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "progress", f"epoch_{epoch:02d}.png")
    plt.savefig(path, dpi=100); plt.close()


for val_inp, val_tar in val_dataset.take(1):
    fixed_val_input  = val_inp[:4]
    fixed_val_target = val_tar[:4]

history = {"epoch": [], "gen_total": [], "gen_gan": [], "gen_l1": [], "disc": []}

print(f"\nStarting pix2pix training — {EPOCHS} epochs x {num_batches} batches\n")
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    ep_gt = ep_gg = ep_gl = ep_d = 0.0
    n = 0

    for i, (inp, tar) in enumerate(train_dataset):
        gt, gg, gl, d = train_step(inp, tar)
        ep_gt += float(gt); ep_gg += float(gg)
        ep_gl += float(gl); ep_d  += float(d)
        n += 1
        if (i + 1) % 50 == 0:
            print(f"  Epoch {epoch} batch {i+1}/{num_batches} -- "
                  f"G:{ep_gt/n:.3f} D:{ep_d/n:.3f}")

    ep_gt /= n; ep_gg /= n; ep_gl /= n; ep_d /= n
    elapsed = time.time() - t0

    history["epoch"].append(epoch)
    history["gen_total"].append(ep_gt)
    history["gen_gan"].append(ep_gg)
    history["gen_l1"].append(ep_gl)
    history["disc"].append(ep_d)

    print(f"Epoch {epoch:2d}/{EPOCHS} | G_total {ep_gt:.3f} | G_GAN {ep_gg:.3f} | "
          f"G_L1 {ep_gl:.4f} | D {ep_d:.3f} | {elapsed:.1f}s")
    save_progress(epoch, fixed_val_input, fixed_val_target)


for val_inp, val_tar in val_dataset.take(1):
    showcase_input  = val_inp[:8]
    showcase_target = val_tar[:8]

showcase_gen = generator(showcase_input, training=False)
fig, axes = plt.subplots(8, 3, figsize=(9, 24))
fig.suptitle("pix2pix Final Results — Edges to Faces (CelebA)", fontsize=14)
for i in range(8):
    for j, (img, title) in enumerate([
        (denorm(showcase_input[i].numpy()),  "Edge Map"),
        (denorm(showcase_gen[i].numpy()),    "Generated"),
        (denorm(showcase_target[i].numpy()), "Real Face"),
    ]):
        axes[i, j].imshow(img); axes[i, j].axis("off")
        if i == 0: axes[i, j].set_title(title, fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "final_showcase.png"), dpi=120)
plt.close()
print("Final showcase saved.")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("pix2pix Training Loss — CelebA Edges to Faces", fontsize=13)
for ax, (key, title, color) in zip(axes, [
    ("gen_total", "Generator Total Loss", "steelblue"),
    ("gen_l1",    "L1 Loss (x lambda=100)", "green"),
    ("disc",      "Discriminator Loss",    "darkorange"),
]):
    ax.plot(history["epoch"], history[key], color=color, marker="o")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curves.png"), dpi=100)
plt.close()
print("Loss curves saved.")

generator.save_weights(os.path.join(OUTPUT_DIR, "pix2pix_generator.weights.h5"))
print(f"\nAll outputs in ./{OUTPUT_DIR}/\nDone")
