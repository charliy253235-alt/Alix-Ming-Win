import os
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from tqdm import tqdm


# -----------------------------------------
# 1. PROJECT AND IMAGE SETTINGS
# -----------------------------------------

MAX_SIZE = 300   # images are shrunk to this size so the median filter stays quick

IMAGE_NAMES = [
    "CA1_321.png",
    "CA!_321.webp"
]

THRESHOLD_MODES = [
    "Keep Intensity Range",     # keep pixels inside Lower-Upper, others become black
    "Remove Intensity Range",   # remove pixels inside Lower-Upper
    "Binary Mask"               # white = inside Lower-Upper, black = outside
]

FILTER_NAMES = ["Mean", "Gaussian", "Median"]
ALL_CONTROLS = FILTER_NAMES + ["Canny"]

# (kernel, lower, upper) used at start and by "Reset all controls"
DEFAULTS = {
    "Mean": (3, 0, 255),
    "Gaussian": (3, 0, 255),
    "Median": (3, 0, 255),
    "Canny": (5, 20, 60),       # Gaussian blur size, low threshold, high threshold
}


def find_image_folder():
    project_folder = os.path.dirname(os.path.abspath(__file__))

    possible_folders = [
        os.path.join(project_folder, "Image_folder"),
        os.path.join(project_folder, ".venv", "Image_folder")
    ]

    for folder in possible_folders:
        if all(os.path.exists(os.path.join(folder, name))
               for name in IMAGE_NAMES):
            return folder

    raise FileNotFoundError("Cannot find both images in Image_folder.")


# -----------------------------------------
# 2. IMAGE PROCESSING FUNCTIONS
# -----------------------------------------

def load_image(path):
    image = Image.open(path).convert("RGB")
    image.thumbnail((MAX_SIZE, MAX_SIZE))
    return np.array(image, dtype=np.uint8)


def smooth_channel(channel, kernel_size, filter_name):
    """Apply Mean, Gaussian or Median filtering to one 2D channel."""
    padding = kernel_size // 2
    padded = np.pad(channel.astype(np.float32), padding, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))

    if filter_name == "Mean":
        kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
        kernel /= kernel.sum()
        return np.einsum("ijkl,kl->ij", windows, kernel)

    if filter_name == "Median":
        return np.median(windows, axis=(-2, -1))

    if filter_name == "Gaussian":
        coordinates = np.arange(kernel_size, dtype=np.float32) - padding
        x, y = np.meshgrid(coordinates, coordinates)
        sigma = max(kernel_size / 6, 0.5)
        kernel = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()
        return np.einsum("ijkl,kl->ij", windows, kernel)

    raise ValueError(f"Unknown filter: {filter_name}")


def filter_rgb(rgb, kernel_size, filter_name):
    """Filter the R, G and B channels separately and return a uint8 image."""
    channels = [
        smooth_channel(rgb[..., c], kernel_size, filter_name)
        for c in tqdm(range(3),
                      desc=f"{filter_name} {kernel_size}x{kernel_size}",
                      leave=False)
    ]
    result = np.stack(channels, axis=-1)
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def apply_threshold(filtered, lower, upper, mode):
    """Return (output image, mask of pixels that count in the histogram)."""
    intensity = filtered.mean(axis=2)
    inside = (intensity >= lower) & (intensity <= upper)

    if mode == "Keep Intensity Range":
        keep = inside
        output = filtered * keep[..., None]
    elif mode == "Remove Intensity Range":
        keep = ~inside
        output = filtered * keep[..., None]
    else:  # Binary Mask
        keep = np.ones_like(inside)
        output = np.repeat((inside * 255).astype(np.uint8)[..., None], 3, axis=2)

    return output.astype(np.uint8), keep


def rgb_histogram(image, keep):
    return [
        np.bincount(image[..., c][keep].ravel(), minlength=256)
        for c in range(3)
    ]


# -----------------------------------------
# 2b. CANNY EDGE DETECTION (written step by step with numpy only)
# -----------------------------------------

def sobel_gradients(gray):
    """Step 2: horizontal and vertical gradients with the Sobel kernels."""
    padded = np.pad(gray, 1, mode="reflect")
    windows = sliding_window_view(padded, (3, 3))

    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float32)
    sobel_y = sobel_x.T

    gx = np.einsum("ijkl,kl->ij", windows, sobel_x)
    gy = np.einsum("ijkl,kl->ij", windows, sobel_y)
    return gx, gy


def non_max_suppression(magnitude, gx, gy):
    """Step 3: thin the edges - keep a pixel only if it is the local maximum
    along the gradient direction (compared with its two neighbours)."""
    height, width = magnitude.shape
    angle = np.rad2deg(np.arctan2(gy, gx)) % 180
    direction = (np.round(angle / 45).astype(int)) % 4   # 0, 45, 90, 135 degrees

    padded = np.pad(magnitude, 1)

    def shifted(dy, dx):
        return padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]

    # neighbour offsets (dy, dx) along the gradient for each direction
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]

    neighbour_a = np.zeros_like(magnitude)
    neighbour_b = np.zeros_like(magnitude)
    for index, (dy, dx) in enumerate(offsets):
        selected = direction == index
        neighbour_a[selected] = shifted(dy, dx)[selected]
        neighbour_b[selected] = shifted(-dy, -dx)[selected]

    is_maximum = (magnitude >= neighbour_a) & (magnitude >= neighbour_b)
    return np.where(is_maximum, magnitude, 0).astype(np.float32)


def canny_prepare(rgb, kernel_size):
    """Steps 1-3 (do not depend on the thresholds, so they are cached):
    grayscale -> Gaussian blur -> Sobel gradient -> non-maximum suppression."""
    with tqdm(total=4, desc=f"Canny blur {kernel_size}x{kernel_size}", leave=False) as bar:
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1]
                + 0.114 * rgb[..., 2]).astype(np.float32)
        bar.update(1)

        blurred = smooth_channel(gray, kernel_size, "Gaussian")
        bar.update(1)

        gx, gy = sobel_gradients(blurred)
        magnitude = np.hypot(gx, gy)
        if magnitude.max() > 0:
            magnitude = magnitude / magnitude.max() * 255   # scale to 0-255
        bar.update(1)

        thin = non_max_suppression(magnitude, gx, gy)
        bar.update(1)

    return thin


def hysteresis_threshold(thin, low, high):
    """Step 4-5: double threshold, then keep weak edges only when they are
    connected to a strong edge (8-neighbour connectivity)."""
    strong = thin >= high
    candidate = thin >= low
    edges = strong.copy()
    height, width = edges.shape

    for _ in range(2000):
        padded = np.pad(edges, 1)
        has_edge_neighbour = np.zeros_like(edges)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    has_edge_neighbour |= padded[1 + dy:1 + dy + height,
                                                 1 + dx:1 + dx + width]
        grown = candidate & has_edge_neighbour & ~edges
        if not grown.any():
            break
        edges |= grown

    return edges


# -----------------------------------------
# 3. MAIN PROGRAM
# -----------------------------------------

def build_dashboard():
    image_folder = find_image_folder()

    images = [
        load_image(os.path.join(image_folder, name))
        for name in tqdm(IMAGE_NAMES, desc="Loading images")
    ]

    filter_cache = {}   # (image index, filter name, kernel) -> filtered image
    canny_cache = {}    # (image index, kernel) -> thinned gradient image

    def get_filtered(index, filter_name, kernel_size):
        key = (index, filter_name, kernel_size)
        if key not in filter_cache:
            filter_cache[key] = filter_rgb(images[index], kernel_size, filter_name)
        return filter_cache[key]

    def get_canny_base(index, kernel_size):
        key = (index, kernel_size)
        if key not in canny_cache:
            canny_cache[key] = canny_prepare(images[index], kernel_size)
        return canny_cache[key]

    # -----------------------------------------
    # 4. ONE WINDOW: plots on the left, controls on the right
    # -----------------------------------------

    root = tk.Tk()
    root.title("Image Filtering and Thresholding")
    width = min(1800, root.winfo_screenwidth() - 40)
    height = min(840, root.winfo_screenheight() - 80)
    root.geometry(f"{width}x{height}+10+10")

    fig = Figure(figsize=(14, 8.5))
    title = fig.suptitle("", fontsize=15, fontweight="bold")

    grid = fig.add_gridspec(
        2, 5,
        left=0.04, right=0.985,
        bottom=0.09, top=0.82,
        wspace=0.30, hspace=0.30,
        height_ratios=[1.5, 1]
    )

    image_axes = [fig.add_subplot(grid[0, col]) for col in range(5)]
    hist_axes = [fig.add_subplot(grid[1, col]) for col in range(5)]

    # controls live in a frame INSIDE the same window, to the right of the plots
    body = ttk.Frame(root, padding=10)
    body.pack(side="right", fill="y")

    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

    # -----------------------------------------
    # 5. LIVE FILTER CONTROLS
    # -----------------------------------------

    tk.Label(body, text="Live Filter Controls",
             font=("Arial", 14, "bold")).pack(anchor="w")

    image_var = tk.StringVar(value=IMAGE_NAMES[0])
    mode_var = tk.StringVar(value=THRESHOLD_MODES[0])

    ttk.Label(body, text="Image").pack(anchor="w", pady=(6, 0))
    image_box = ttk.Combobox(body, textvariable=image_var,
                             values=IMAGE_NAMES, state="readonly")
    image_box.pack(fill="x")

    ttk.Label(body, text="Threshold mode").pack(anchor="w", pady=(6, 0))
    mode_box = ttk.Combobox(body, textvariable=mode_var,
                            values=THRESHOLD_MODES, state="readonly")
    mode_box.pack(fill="x")

    variables = {}   # (control name, "kernel"/"lower"/"upper") -> tk.IntVar
    pending = {"job": None}

    def schedule_refresh(_event=None):
        if pending["job"] is not None:
            root.after_cancel(pending["job"])
        pending["job"] = root.after(60, refresh)

    def keep_range_valid(control_name, moved):
        lower = variables[(control_name, "lower")]
        upper = variables[(control_name, "upper")]
        if lower.get() > upper.get():
            if moved == "lower":
                upper.set(lower.get())
            else:
                lower.set(upper.get())

    def add_slider(parent, control_name, label, key, low, high, step, start):
        variable = tk.IntVar(value=start)
        variables[(control_name, key)] = variable

        row = ttk.Frame(parent)
        row.pack(fill="x", pady=0)

        ttk.Label(row, text=label, width=7).pack(side="left")

        if key == "kernel":
            # kernel changes recompute the filter, so update when the mouse is released
            scale = tk.Scale(row, from_=low, to=high, resolution=step,
                             orient="horizontal", showvalue=False,
                             variable=variable, length=170)
            scale.bind("<ButtonRelease-1>", schedule_refresh)
            scale.bind("<KeyRelease>", schedule_refresh)
        else:
            def on_move(_value, name=control_name, moved=key):
                keep_range_valid(name, moved)
                schedule_refresh()

            scale = tk.Scale(row, from_=low, to=high, resolution=step,
                             orient="horizontal", showvalue=False,
                             variable=variable, length=170, command=on_move)

        scale.pack(side="left", padx=4)
        ttk.Label(row, textvariable=variable, width=4).pack(side="left")

    for control_name in ALL_CONTROLS:
        kernel_default, lower_default, upper_default = DEFAULTS[control_name]

        group = ttk.Frame(body)
        group.pack(fill="x", pady=(8, 0))

        if control_name == "Canny":
            ttk.Label(group, text="Canny Edge Detection",
                      font=("Arial", 10, "bold")).pack(anchor="w")
            names = ("Blur", "Low", "High")
        else:
            ttk.Label(group, text=f"{control_name} Filter",
                      font=("Arial", 10, "bold")).pack(anchor="w")
            names = ("Kernel", "Lower", "Upper")

        add_slider(group, control_name, names[0], "kernel", 3, 15, 2, kernel_default)
        add_slider(group, control_name, names[1], "lower", 0, 255, 1, lower_default)
        add_slider(group, control_name, names[2], "upper", 0, 255, 1, upper_default)

    status_var = tk.StringVar(value="Live results updated. Save to keep these settings.")

    def reset_controls():
        mode_var.set(THRESHOLD_MODES[0])
        for (control_name, key), variable in variables.items():
            kernel_default, lower_default, upper_default = DEFAULTS[control_name]
            variable.set({"kernel": kernel_default,
                          "lower": lower_default,
                          "upper": upper_default}[key])
        refresh()

    def save_results():
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Saved_results")
        os.makedirs(folder, exist_ok=True)
        stem = os.path.splitext(image_var.get())[0].replace("!", "1")
        path = os.path.join(folder, f"results_{stem}_{time.strftime('%Y%m%d_%H%M%S')}.png")
        fig.savefig(path, dpi=150)
        status_var.set(f"Saved to Saved_results/{os.path.basename(path)}")

    ttk.Button(body, text="Reset all controls",
               command=reset_controls).pack(fill="x", pady=(12, 3))
    ttk.Button(body, text="Save current results",
               command=save_results).pack(fill="x", pady=3)

    ttk.Label(body, textvariable=status_var, wraplength=290,
              justify="left").pack(anchor="w", pady=(8, 0))

    image_box.bind("<<ComboboxSelected>>", schedule_refresh)
    mode_box.bind("<<ComboboxSelected>>", schedule_refresh)

    # -----------------------------------------
    # 6. UPDATE THE RESULT AREA
    # -----------------------------------------

    def refresh():
        pending["job"] = None
        index = IMAGE_NAMES.index(image_var.get())
        original = images[index]
        mode = mode_var.get()

        title.set_text(f"Live Filter and RGB Histogram Comparison\n{mode}")

        # panel 0 = untouched input image
        panels = [("Input Image", original, np.ones(original.shape[:2], dtype=bool))]

        for filter_name in FILTER_NAMES:
            kernel = int(variables[(filter_name, "kernel")].get())
            lower = int(variables[(filter_name, "lower")].get())
            upper = int(variables[(filter_name, "upper")].get())

            filtered = get_filtered(index, filter_name, kernel)
            output, keep = apply_threshold(filtered, lower, upper, mode)

            panels.append((
                f"{filter_name} Filter\nK={kernel}, T={lower}-{upper}",
                output,
                keep
            ))

        for ax_img, ax_hist, (panel_title, output, keep) in zip(
                image_axes, hist_axes, panels):

            ax_img.clear()
            ax_img.imshow(output, interpolation="nearest")
            ax_img.set_title(panel_title, fontsize=10, fontweight="bold")
            ax_img.axis("off")

            counts = rgb_histogram(output, keep)

            ax_hist.clear()
            for data, color, label in zip(
                    counts,
                    ["tab:red", "tab:green", "tab:blue"],
                    ["RED", "GREEN", "BLUE"]):
                ax_hist.plot(np.arange(256), data, color=color,
                             linewidth=1.5, label=label)

            ax_hist.set_xlim(0, 255)
            ax_hist.set_xticks([0, 64, 128, 192, 255])
            ax_hist.set_title("RGB Histogram", fontsize=10, fontweight="bold")
            ax_hist.set_xlabel("Intensity", fontsize=9)
            ax_hist.tick_params(labelsize=8)
            ax_hist.grid(alpha=0.3)
            ax_hist.legend(fontsize=7, loc="upper right")

        # ---- Canny edge detection panel (last column) ----
        blur = int(variables[("Canny", "kernel")].get())
        low = int(variables[("Canny", "lower")].get())
        high = int(variables[("Canny", "upper")].get())

        thin = get_canny_base(index, blur)
        edges = hysteresis_threshold(thin, low, high)
        edge_image = np.repeat((edges * 255).astype(np.uint8)[..., None], 3, axis=2)

        ax_img = image_axes[4]
        ax_img.clear()
        ax_img.imshow(edge_image, interpolation="nearest")
        ax_img.set_title(f"Canny Edge Detection\nBlur={blur}, T={low}-{high}",
                         fontsize=10, fontweight="bold")
        ax_img.axis("off")

        strengths = np.clip(thin[thin > 0].astype(int), 0, 255)
        ax_hist = hist_axes[4]
        ax_hist.clear()
        ax_hist.plot(np.arange(256), np.bincount(strengths, minlength=256),
                     color="tab:purple", linewidth=1.5)
        ax_hist.axvline(low, color="tab:orange", linestyle="--",
                        linewidth=1.2, label=f"Low {low}")
        ax_hist.axvline(high, color="tab:red", linestyle=":",
                        linewidth=1.5, label=f"High {high}")
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xticks([0, 64, 128, 192, 255])
        ax_hist.set_yscale("log")   # weak noise would otherwise hide the real edges
        ax_hist.set_title("Edge Strength Histogram (log)", fontsize=10, fontweight="bold")
        ax_hist.set_xlabel("Gradient strength", fontsize=9)
        ax_hist.tick_params(labelsize=8)
        ax_hist.grid(alpha=0.3)
        ax_hist.legend(fontsize=7, loc="upper right")

        status_var.set("Live results updated. Save to keep these settings.")
        canvas.draw_idle()

    refresh()
    return root, {"variables": variables, "image_var": image_var,
                  "mode_var": mode_var, "refresh": refresh,
                  "reset": reset_controls, "save": save_results,
                  "canvas": canvas, "fig": fig}


def main():
    root, _ = build_dashboard()
    root.mainloop()


if __name__ == "__main__":
    main()
