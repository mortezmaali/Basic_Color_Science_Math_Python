import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from scipy.interpolate import interp1d

# === Load Excel files ===
light_source_df = pd.read_excel("LightSource.xlsx", skiprows=2)
macbeth_df = pd.read_excel("MacbethColorChecker.xlsx", skiprows=5)
cmf_df = pd.read_excel("StdObsFuncs.xlsx", header=4).iloc[:, :4]

# === Select wavelength range 400–700 nm at 10 nm intervals ===
wl = light_source_df.iloc[:, 0].values
d65 = light_source_df.iloc[:, 1].values
mask = (wl >= 400) & (wl <= 700) & (wl % 10 == 0)
wl_range = wl[mask]
d65 = d65[mask]

cmf_mask = (cmf_df.iloc[:, 0] >= 400) & (cmf_df.iloc[:, 0] <= 700) & (cmf_df.iloc[:, 0] % 10 == 0)
xbar = cmf_df.iloc[cmf_mask.values, 1].values
ybar = cmf_df.iloc[cmf_mask.values, 2].values
zbar = cmf_df.iloc[cmf_mask.values, 3].values

# === Interpolate Macbeth reflectances ===
macbeth_wl = macbeth_df.iloc[:, 0].values
macbeth_refl = macbeth_df.iloc[:, 1:25].values
macbeth_interp = np.zeros((24, len(wl_range)))
for i in range(24):
    f = interp1d(macbeth_wl, macbeth_refl[:, i], kind='linear', fill_value="extrapolate")
    macbeth_interp[i, :] = f(wl_range)

# === Color science functions ===
def compute_xyz(reflectances, illuminant, xbar, ybar, zbar):
    k = 100 / np.sum(illuminant * ybar)
    xyz = []
    for refl in reflectances:
        X = k * np.sum(refl * illuminant * xbar)
        Y = k * np.sum(refl * illuminant * ybar)
        Z = k * np.sum(refl * illuminant * zbar)
        xyz.append([X, Y, Z])
    return np.array(xyz)

def xyz_to_srgb(xyz):
    M = np.array([[ 3.2406, -1.5372, -0.4986],
                  [-0.9689,  1.8758,  0.0415],
                  [ 0.0557, -0.2040,  1.0570]])
    rgb = xyz @ M.T
    return np.clip(rgb / 100, 0, 1)

def apply_gamma(rgb_linear):
    return np.where(rgb_linear <= 0.0031308,
                    12.92 * rgb_linear,
                    1.055 * (rgb_linear ** (1 / 2.4)) - 0.055)

def xyz_to_lab(xyz, white):
    xyz_scaled = xyz / white
    def f(t): return np.where(t > 0.008856, t**(1/3), (903.3 * t + 16) / 116)
    fx, fy, fz = f(xyz_scaled[:,0]), f(xyz_scaled[:,1]), f(xyz_scaled[:,2])
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return np.stack([L, a, b], axis=1)

def delta_e_76(lab1, lab2):
    return np.linalg.norm(lab1 - lab2, axis=1)

def add_noise(img, stddev=0.03):
    noise = np.random.normal(0, stddev, img.shape)
    return np.clip(img + noise, 0, 1)

# === Main conversions ===
xyz = compute_xyz(macbeth_interp, d65, xbar, ybar, zbar)
srgb_lin = xyz_to_srgb(xyz)
srgb_gamma = apply_gamma(srgb_lin)
srgb = srgb_gamma.reshape(4, 6, 3)

# === Convert to CIELAB ===
lab = xyz_to_lab(xyz, np.array([95.047, 100.0, 108.883]))

# === Add noise and compute ΔE ===
srgb_noisy = add_noise(srgb).reshape(-1, 3)
M_inv = np.linalg.inv(np.array([[ 3.2406, -1.5372, -0.4986],
                                [-0.9689,  1.8758,  0.0415],
                                [ 0.0557, -0.2040,  1.0570]]))
xyz_noisy = srgb_noisy @ M_inv.T * 100
lab_noisy = xyz_to_lab(xyz_noisy, np.array([95.047, 100.0, 108.883]))
delta_e = delta_e_76(lab, lab_noisy).reshape(4, 6)

# === HSV saturation boost ===
srgb_uint8 = (srgb * 255).astype(np.uint8)
srgb_bgr = cv2.cvtColor(srgb_uint8, cv2.COLOR_RGB2BGR)
hsv = cv2.cvtColor(srgb_bgr, cv2.COLOR_BGR2HSV)

# Store HSV before boost for visualization
hsv_vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

hsv[..., 1] = np.clip(hsv[..., 1] * 1.5, 0, 255)  # boost saturation
saturated_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
saturated_rgb = cv2.cvtColor(saturated_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

# === XYZ image for visualization ===
xyz_image = xyz.reshape(4, 6, 3)
xyz_vis = xyz_image / np.max(xyz_image)

# === Noisy sRGB image reshaped ===
srgb_noisy_img = srgb_noisy.reshape(4, 6, 3)

# === Visualizations ===
plt.figure()
plt.imshow(srgb)
plt.title("Original sRGB Macbeth Chart")
plt.axis("off")

plt.figure()
plt.imshow(saturated_rgb)
plt.title("HSV-Saturated Macbeth Chart")
plt.axis("off")

plt.figure()
plt.imshow(hsv_vis)
plt.title("HSV Image (Before Saturation Boost)")
plt.axis("off")

plt.figure()
plt.imshow(srgb_noisy_img)
plt.title("Noisy sRGB Macbeth Chart")
plt.axis("off")

plt.figure()
plt.imshow(xyz_vis)
plt.title("XYZ Macbeth Chart (Normalized for Viewing)")
plt.axis("off")

plt.figure()
plt.imshow(delta_e, cmap='viridis')
plt.colorbar(label='ΔE76')
plt.title("ΔE76: Perceptual Color Difference (w/ Noise)")
plt.axis("off")

plt.show()

# === Output ΔE Table ===
print("\nΔE*76 Table (Rounded to 2 decimals):\n")
delta_df = pd.DataFrame(delta_e, columns=[f'Col{i+1}' for i in range(6)])
print(delta_df.round(2))
