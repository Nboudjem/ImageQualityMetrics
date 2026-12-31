"""
Image Denoising and Comparison of Filtering Methods

This program investigates image denoising techniques by applying different
types of noise, including Gaussian, Laplace, and Poisson noise, to a grayscale
image. It implements and compares three denoising approaches: an iterative
local linear filter, Gaussian filtering, and total variation (TV) denoising.
The performance of each method is evaluated using the Peak Signal-to-Noise
Ratio (PSNR). The program also examines how filtering parameters affect
denoising quality and determines the optimal parameter values for different
levels of Gaussian noise. Finally, the results are visualized to compare the
effectiveness of the methods and identify the most suitable filtering
parameters.
"""
import numpy as np
import matplotlib.pyplot as plt
from skimage import data, filters, restoration
from skimage.util import random_noise
from skimage.metrics import peak_signal_noise_ratio
from skimage import io, transform, img_as_float32

# ============================================================
# 1. LOAD ORIGINAL IMAGE
# ============================================================

np.random.seed(42)

image = data.coins().astype(np.float64) / 255.0

plt.figure(figsize=(5, 5))
plt.imshow(image, cmap='gray', vmin=0, vmax=1)
plt.title("Original coins image")
plt.axis("off")
plt.show()


# ============================================================
# 2. ADD DIFFERENT TYPES OF NOISE
# ============================================================

sigma = 0.1

# Gaussian noise
noisy_gaussian = random_noise(
    image, mode='gaussian', var=sigma**2
)

# Laplace noise
noisy_laplace = image + np.random.laplace(
    0, sigma / np.sqrt(2), image.shape
)
noisy_laplace = np.clip(noisy_laplace, 0, 1)

# Poisson noise (data-dependent)
noisy_poisson = random_noise(
    image, mode='poisson'
)

# Compare noise types
fig, ax = plt.subplots(1, 4, figsize=(15, 4))

images = [
    image,
    noisy_gaussian,
    noisy_laplace,
    noisy_poisson
]

titles = [
    "Original",
    "Gaussian noise",
    "Laplace noise",
    "Poisson noise"
]

for a, img, title in zip(ax, images, titles):
    a.imshow(img, cmap='gray', vmin=0, vmax=1)
    a.set_title(title)
    a.axis("off")

plt.tight_layout()
plt.show()


# ============================================================
# 3. ITERATIVE LOCAL LINEAR FILTER
# ============================================================

def local_linear_filter(img, alpha=0.1, iterations=10):

    u = img.copy()

    for _ in range(iterations):

        laplacian = (
            np.roll(u, 1, axis=0) +
            np.roll(u, -1, axis=0) +
            np.roll(u, 1, axis=1) +
            np.roll(u, -1, axis=1) -
            4 * u
        )

        u = u + alpha * laplacian

    return u


# Apply different numbers of iterations
iteration_values = [1, 5, 20, 50]

fig, ax = plt.subplots(1, 5, figsize=(16, 4))

ax[0].imshow(noisy_gaussian, cmap='gray', vmin=0, vmax=1)
ax[0].set_title("Noisy image")
ax[0].axis("off")

for i, n in enumerate(iteration_values):

    result = local_linear_filter(
        noisy_gaussian,
        alpha=0.1,
        iterations=n
    )

    ax[i+1].imshow(result, cmap='gray', vmin=0, vmax=1)
    ax[i+1].set_title(f"{n} iterations")
    ax[i+1].axis("off")

plt.suptitle("Iterative local linear filtering")
plt.tight_layout()
plt.show()


# ============================================================
# 4. GAUSSIAN FILTERING
# ============================================================

gaussian_sigmas = np.linspace(0.1, 4, 30)

gaussian_psnr = []
gaussian_results = []

for s in gaussian_sigmas:

    result = filters.gaussian(
        noisy_gaussian,
        sigma=s,
        preserve_range=True
    )

    gaussian_results.append(result)

    score = peak_signal_noise_ratio(
        image, result, data_range=1
    )

    gaussian_psnr.append(score)


# Find optimal Gaussian parameter
best_gaussian_index = np.argmax(gaussian_psnr)

best_gaussian_sigma = gaussian_sigmas[best_gaussian_index]
best_gaussian_result = gaussian_results[best_gaussian_index]

print("\nGAUSSIAN FILTER")
print("Best sigma:", best_gaussian_sigma)
print("Best PSNR:", gaussian_psnr[best_gaussian_index], "dB")


# Plot Gaussian filtering results
fig, ax = plt.subplots(1, 6, figsize=(17, 4))

ax[0].imshow(noisy_gaussian, cmap='gray')
ax[0].set_title("Noisy")
ax[0].axis("off")

selected_sigmas = [0.5, 1, 2, 3, 4]

for i, s in enumerate(selected_sigmas):

    result = filters.gaussian(
        noisy_gaussian,
        sigma=s,
        preserve_range=True
    )

    ax[i+1].imshow(result, cmap='gray')
    ax[i+1].set_title(f"sigma={s}")
    ax[i+1].axis("off")

plt.suptitle("Gaussian filtering")
plt.tight_layout()
plt.show()


# Plot Gaussian PSNR curve
plt.figure(figsize=(7, 4))

plt.plot(gaussian_sigmas, gaussian_psnr, 'o-')
plt.axvline(
    best_gaussian_sigma,
    color='red',
    linestyle='--',
    label=f"Best sigma={best_gaussian_sigma:.2f}"
)

plt.xlabel("Gaussian sigma")
plt.ylabel("PSNR (dB)")
plt.title("Gaussian filtering: PSNR vs sigma")
plt.legend()
plt.grid()
plt.show()


# ============================================================
# 5. TOTAL VARIATION (TV) DENOISING
# ============================================================

tv_weights = np.linspace(0.01, 0.5, 30)

tv_psnr = []
tv_results = []

for w in tv_weights:

    result = restoration.denoise_tv_chambolle(
        noisy_gaussian,
        weight=w
    )

    tv_results.append(result)

    score = peak_signal_noise_ratio(
        image, result, data_range=1
    )

    tv_psnr.append(score)


# Find optimal TV parameter
best_tv_index = np.argmax(tv_psnr)

best_tv_weight = tv_weights[best_tv_index]
best_tv_result = tv_results[best_tv_index]

print("\nTOTAL VARIATION FILTER")
print("Best TV weight:", best_tv_weight)
print("Best PSNR:", tv_psnr[best_tv_index], "dB")


# Plot TV filtering results
selected_weights = [0.02, 0.05, 0.1, 0.2, 0.4]

fig, ax = plt.subplots(1, 6, figsize=(17, 4))

ax[0].imshow(noisy_gaussian, cmap='gray')
ax[0].set_title("Noisy")
ax[0].axis("off")

for i, w in enumerate(selected_weights):

    result = restoration.denoise_tv_chambolle(
        noisy_gaussian,
        weight=w
    )

    ax[i+1].imshow(result, cmap='gray')
    ax[i+1].set_title(f"weight={w}")
    ax[i+1].axis("off")

plt.suptitle("Total Variation denoising")
plt.tight_layout()
plt.show()


# Plot TV PSNR curve
plt.figure(figsize=(7, 4))

plt.plot(tv_weights, tv_psnr, 'o-')
plt.axvline(
    best_tv_weight,
    color='red',
    linestyle='--',
    label=f"Best weight={best_tv_weight:.3f}"
)

plt.xlabel("TV regularization weight")
plt.ylabel("PSNR (dB)")
plt.title("TV denoising: PSNR vs weight")
plt.legend()
plt.grid()
plt.show()


# ============================================================
# 6. COMPARE ALL DENOISING METHODS
# ============================================================

linear_result = local_linear_filter(
    noisy_gaussian,
    alpha=0.1,
    iterations=20
)

comparison_images = [
    image,
    noisy_gaussian,
    linear_result,
    best_gaussian_result,
    best_tv_result
]

comparison_titles = [
    "Original",
    "Noisy",
    "Local linear",
    "Gaussian",
    "TV denoising"
]

fig, ax = plt.subplots(1, 5, figsize=(17, 4))

for a, img, title in zip(
    ax, comparison_images, comparison_titles
):

    a.imshow(img, cmap='gray', vmin=0, vmax=1)
    a.set_title(title)
    a.axis("off")

plt.suptitle("Comparison of denoising methods")
plt.tight_layout()
plt.show()


# ============================================================
# 7. COMPARE PSNR VALUES
# ============================================================

linear_psnr = peak_signal_noise_ratio(
    image, linear_result, data_range=1
)

noisy_psnr = peak_signal_noise_ratio(
    image, noisy_gaussian, data_range=1
)

results_psnr = {
    "Noisy image": noisy_psnr,
    "Local linear": linear_psnr,
    "Gaussian": gaussian_psnr[best_gaussian_index],
    "TV denoising": tv_psnr[best_tv_index]
}

print("\nFINAL PSNR COMPARISON")

for method, score in results_psnr.items():
    print(f"{method:20s}: {score:.3f} dB")


plt.figure(figsize=(8, 4))

plt.bar(
    list(results_psnr.keys()),
    list(results_psnr.values())
)

plt.ylabel("PSNR (dB)")
plt.title("Comparison of denoising methods")
plt.xticks(rotation=20)
plt.grid(axis='y')
plt.tight_layout()
plt.show()


# ============================================================
# 8. STUDY THE RELATIONSHIP BETWEEN NOISE AND FILTER STRENGTH
# ============================================================

noise_levels = [0.03, 0.05, 0.1, 0.15, 0.2]

optimal_sigmas = []
optimal_tv_weights = []

for noise in noise_levels:

    # Generate new Gaussian noisy image
    noisy = random_noise(
        image,
        mode='gaussian',
        var=noise**2
    )

    # Find best Gaussian sigma
    scores_gaussian = []

    for s in gaussian_sigmas:

        filtered = filters.gaussian(
            noisy, sigma=s, preserve_range=True
        )

        scores_gaussian.append(
            peak_signal_noise_ratio(
                image, filtered, data_range=1
            )
        )

    optimal_sigmas.append(
        gaussian_sigmas[np.argmax(scores_gaussian)]
    )

    # Find best TV weight
    scores_tv = []

    for w in tv_weights:

        filtered = restoration.denoise_tv_chambolle(
            noisy, weight=w
        )

        scores_tv.append(
            peak_signal_noise_ratio(
                image, filtered, data_range=1
            )
        )

    optimal_tv_weights.append(
        tv_weights[np.argmax(scores_tv)]
    )


# Plot relationship
fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].plot(
    noise_levels, optimal_sigmas, 'o-'
)
ax[0].set_xlabel("Noise standard deviation")
ax[0].set_ylabel("Optimal Gaussian sigma")
ax[0].set_title("Noise vs Gaussian filter strength")
ax[0].grid()

ax[1].plot(
    noise_levels, optimal_tv_weights, 'o-'
)
ax[1].set_xlabel("Noise standard deviation")
ax[1].set_ylabel("Optimal TV weight")
ax[1].set_title("Noise vs TV regularization")
ax[1].grid()

plt.tight_layout()
plt.show()


print("\nEXPERIMENT COMPLETED")

# ============================================================
# 9. EDGE-BASED MTF CURVES FOR ALL METHODS
# ============================================================

import cv2
from scipy.fft import rfft, rfftfreq


def compute_mtf(img, roi, axis=0, zero_pad_factor=4):
    """
    Calculate an edge-based MTF curve from an image already in memory.

    Parameters
    ----------
    img : 2D numpy array
        Grayscale image with values normally in [0, 1].
    roi : tuple
        Region of interest as (y1, y2, x1, x2). The ROI must contain
        a clear edge.
    axis : int
        0: average columns and form an ESF along image rows.
        1: average rows and form an ESF along image columns.
    zero_pad_factor : int
        Zero-padding factor used to sample the Fourier curve more finely.

    Returns
    -------
    frequencies : numpy array
        Spatial frequency in cycles/pixel.
    mtf : numpy array
        Normalized MTF magnitude.
    """

    # Keep the image in floating point and constrain its display range.
    img = np.asarray(img, dtype=np.float64)
    img = np.clip(img, 0, 1)

    y1, y2, x1, x2 = roi

    if not (0 <= y1 < y2 <= img.shape[0] and
            0 <= x1 < x2 <= img.shape[1]):
        raise ValueError(
            f"ROI {roi} is outside image dimensions {img.shape}."
        )

    region = img[y1:y2, x1:x2]

    if axis == 0:
        # ESF varies vertically; average across columns.
        esf = np.mean(region, axis=1)
    elif axis == 1:
        # ESF varies horizontally; average across rows.
        esf = np.mean(region, axis=0)
    else:
        raise ValueError("axis must be 0 or 1.")

    if esf.size < 8:
        raise ValueError("ROI is too small. Select a larger edge region.")

    # The ESF should show a clear intensity transition.
    if np.ptp(esf) < 1e-6:
        raise ValueError(
            "The selected ROI has almost no intensity transition. "
            "Choose an ROI that crosses a clear edge."
        )

    # Line Spread Function (LSF): derivative of the ESF.
    lsf = np.diff(esf)

    # Remove any small DC offset.
    lsf = lsf - np.mean(lsf)

    # Apply a Hann window to reduce spectral leakage.
    lsf = lsf * np.hanning(len(lsf))

    # Fourier transform of the LSF.
    n_fft = max(len(lsf), zero_pad_factor * len(lsf))
    mtf = np.abs(rfft(lsf, n=n_fft))

    # Normalize the MTF to its zero-frequency value.
    if mtf[0] <= 1e-12:
        raise ValueError(
            "MTF normalization failed. Try a different ROI containing "
            "a stronger edge."
        )

    mtf = mtf / mtf[0]

    # Frequency in cycles/pixel; Nyquist frequency is 0.5 cycles/pixel.
    frequencies = rfftfreq(n_fft, d=1.0)

    return frequencies, mtf


# ------------------------------------------------------------
# SELECT ONE COMMON EDGE ROI
# ------------------------------------------------------------
# These are example coordinates only. Inspect the original image
# and change them so the ROI crosses a clear, approximately straight
# edge. Use exactly the same ROI for every method.
#
# Format: (y_start, y_end, x_start, x_end)
#
# For axis=0, the edge transition should run vertically through
# the ROI, and columns are averaged to obtain the ESF.
# For axis=1, the edge transition should run horizontally, and
# rows are averaged to obtain the ESF.

mtf_roi = (50, 150, 100, 200)
mtf_axis = 0


# Display the selected ROI on the original image to help verify it.
y1, y2, x1, x2 = mtf_roi

plt.figure(figsize=(7, 5))
plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.gca().add_patch(
    plt.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        fill=False,
        edgecolor="red",
        linewidth=2
    )
)
plt.title("Selected MTF edge region (adjust mtf_roi if needed)")
plt.axis("off")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# COMPUTE AND PLOT ALL MTF CURVES IN ONE GRAPH
# ------------------------------------------------------------

mtf_images = {
    "Original": image,
    "Noisy Gaussian": noisy_gaussian,
    "Local Linear": linear_result,
    "Gaussian Filter": best_gaussian_result,
    "TV Denoising": best_tv_result
}

mtf_results = {}

plt.figure(figsize=(10, 6))

for method_name, img in mtf_images.items():

    frequencies, mtf = compute_mtf(
        img,
        roi=mtf_roi,
        axis=mtf_axis
    )

    mtf_results[method_name] = {
        "frequencies": frequencies,
        "mtf": mtf
    }

    plt.plot(
        frequencies,
        mtf,
        linewidth=2,
        label=method_name
    )

plt.xlabel("Spatial Frequency (cycles/pixel)")
plt.ylabel("Normalized MTF")
plt.title("Edge-Based MTF Comparison of Denoising Methods")
plt.xlim(0, 0.5)
plt.ylim(bottom=0)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 10. END OF MTF ANALYSIS
# ============================================================

print("\nMTF curve comparison completed.")
print("All curves were calculated using the same selected ROI.")
print(
    "Reminder: verify that mtf_roi contains a clear, approximately "
    "straight edge before interpreting the curves."
)
