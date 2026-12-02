import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.ndimage import binary_closing, binary_opening, binary_fill_holes, label
from skimage.morphology import disk


# Classes, de la plus sombre à la plus claire sur un CT (unités Hounsfield, HU)
CLASS_NAMES = ["air", "peau", "crâne", "métal"]
INIT_HU = np.array([-1000.0, 40.0, 1000.0, 3000.0])   # valeurs typiques : air, tissus mous, os, métal
METAL_MIN_HU = 2000                                   # en dessous, le cluster le plus clair est de l'os dense


def load_nifti(path):
    """Load a .nii or .nii.gz file and return the volume, read as volume[i, j, k]."""
    image = nib.load(path)
    return image.get_fdata(dtype=np.float32)   # float32 uses half the memory of float64


def KMeans(X, K, init="random", seed=None, max_iter=300):
    """
    K-Means clustering.
    INPUT :
        - X        : data, array of shape (N, d), one row per point
        - K        : number of clusters
        - init     : "random" (K points drawn at random) or an array of shape (K, d)
                     with the initial centroids
        - seed     : random seed (only used with init="random")
        - max_iter : safety limit on the number of iterations
    OUTPUT :
        - labels    : array of shape (N,), cluster index of each point
        - centroids : array of shape (K, d)
    """
    if isinstance(init, np.ndarray):
        centroids = init.reshape(K, -1).astype(float).copy()
    elif init == "random":
        rng = np.random.default_rng(seed)
        centroids = X[rng.choice(len(X), size=K, replace=False)].astype(float)
    else:
        raise ValueError(f"Unknown init: {init}")

    labels = None
    for _ in range(max_iter):
        distance = np.sum((X[:, None] - centroids[None, :]) ** 2, axis=2)   # (N, K)
        new_labels = distance.argmin(axis=1)
        if labels is not None and np.array_equal(labels, new_labels):
            break                                   # the clusters no longer change
        labels = new_labels
        for i in range(K):
            if np.any(labels == i):                 # an empty cluster keeps its centroid
                centroids[i] = X[labels == i].mean(axis=0)

    return labels, centroids


def segment_plane(plane, init=INIT_HU, seed=0):
    """
    Split one CT plane into air / peau / crâne / métal with K-Means on the intensity.

    Returns
    -------
    classes   : (H, W) array, 0 = air, 1 = peau, 2 = crâne, 3 = métal
    centroids : (4,) array, mean HU of each class (NaN for an empty class)
    masks     : dict of binary masks (H, W), one per class, plus "peau seule"
    """
    X = plane.reshape(-1, 1)                                   # (N, 1) : une intensité par pixel
    if isinstance(init, np.ndarray):
        init = init.reshape(-1, 1)
    labels, centroids = KMeans(X, len(CLASS_NAMES), init=init, seed=seed)

    # Name the clusters by sorting them from darkest to brightest
    order = np.argsort(centroids[:, 0])
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(len(order))
    classes = rank[labels].reshape(plane.shape)

    # No metal on this plane: the brightest cluster is only dense bone
    if centroids[order[-1], 0] < METAL_MIN_HU:
        classes[classes == 3] = 2

    masks = {name: classes == i for i, name in enumerate(CLASS_NAMES)}

    mean_hu = np.array([plane[classes == i].mean() if np.any(classes == i) else np.nan
                        for i in range(len(CLASS_NAMES))])
    return classes, mean_hu, masks


def extract_brain(masks, skull_radius=3, open_radius=2, include_metal=True):
    """
    Brain mask (H, W) from the K-Means classes.

    Brain and skin have the same HU, so the brain is the soft tissue INSIDE the skull:
      1. close the skull so that small gaps don't let the fill leak, then fill it
      2. keep the soft tissue inside it
      3. opening: cut the thin bridges with the skin that pass through skull gaps
      4. keep the largest connected component
      5. fill the holes left by the electrodes (include_metal=True)
    """
    skull = binary_closing(masks["crâne"] | masks["métal"], structure=disk(skull_radius))
    inside_skull = binary_fill_holes(skull)

    brain = masks["peau"] & inside_skull & ~skull
    brain = binary_opening(brain, structure=disk(open_radius))

    components, n = label(brain)
    if n == 0:
        return brain                                            # no brain on this plane
    sizes = np.bincount(components.ravel())[1:]                 # size of each component (0 = background)
    brain = components == (np.argmax(sizes) + 1)

    if include_metal:
        brain = binary_fill_holes(brain)                        # electrodes inside the brain are kept
    return brain


def planar_images(volume, brain):
    """
    Browse all the Z planes with a slider (or the arrow keys):
    left = CT, right = CT with the brain contour.

    volume : (H, W, Z) CT volume
    brain  : (H, W, Z) boolean brain mask, same shape as volume
    """
    z_plane = volume.shape[2]
    print(f"Image have {z_plane} z planes")
    start = z_plane // 2                                        # open on the middle plane

    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    plt.subplots_adjust(bottom=0.15)                            # leave room for the slider

    img_ct = ax[0].imshow(volume[:, :, start], cmap="gray", origin="lower")
    img_overlay = ax[1].imshow(volume[:, :, start], cmap="gray", origin="lower")
    for a in ax:
        a.axis("off")

    # Same contrast on every plane, so planes can be compared
    vmin, vmax = np.percentile(volume, [1, 99])
    img_ct.set_clim(vmin, vmax)
    img_overlay.set_clim(vmin, vmax)

    state = {"contour": None}

    def draw(z):
        img_ct.set_data(volume[:, :, z])
        img_overlay.set_data(volume[:, :, z])

        if state["contour"] is not None:                        # a contour can't be updated, only replaced
            state["contour"].remove()
            state["contour"] = None
        if brain[:, :, z].any():
            state["contour"] = ax[1].contour(brain[:, :, z], levels=[0.5],
                                             colors="yellow", linewidths=1.5)

        ax[0].set_title(f"CT, z = {z}")
        ax[1].set_title(f"Contour du cerveau ({int(brain[:, :, z].sum())} pixels)")
        fig.canvas.draw_idle()

    # Slider axis: [left, bottom, width, height] as fractions of the figure
    ax_slider = fig.add_axes([0.2, 0.05, 0.6, 0.03])
    z_slider = Slider(ax=ax_slider, label="Z", valmin=0, valmax=z_plane - 1,
                      valinit=start, valstep=1)
    z_slider.on_changed(lambda val: draw(int(val)))

    # Keyboard arrows: left/right = 1 plane, up/down = 10 planes
    def on_key(event):
        steps = {"left": -1, "right": 1, "down": -10, "up": 10}
        if event.key in steps:
            z_slider.set_val(int(np.clip(z_slider.val + steps[event.key], 0, z_plane - 1)))

    fig.canvas.mpl_connect("key_press_event", on_key)

    draw(start)
    plt.show()
    return z_slider                                             # keep a reference so the slider keeps working


if __name__ == "__main__":
    ### Parameters
    sub = "sub-01"
    ct_path = f"data/{sub}_CT.nii.gz"

    ### Calculations
    volume = load_nifti(ct_path)
    print("volume shape:", volume.shape)

    brain = np.zeros(volume.shape, dtype=bool)
    for z in range(volume.shape[2]):
        classes, mean_hu, masks = segment_plane(volume[:, :, z])
        brain[:, :, z] = extract_brain(masks)
        print(f"\rplane {z + 1}/{volume.shape[2]}", end="")
    print(f"\ncerveau : {int(brain.sum())} voxels")

    ### Display
    slider = planar_images(volume, brain)