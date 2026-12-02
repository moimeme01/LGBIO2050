import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.widgets import Slider
import nibabel as nib




def load_nifti(path):
    """
    Load a .nii or .nii.gz file. Returns the volume, read as volume[i, j, k],
    and the size of a voxel along i, j and k, in mm.

    Parameters
    ----------
    path : str

    Returns
    -------
    volume : numpy array
    """
    image = nib.load(path)
    # float32 uses half the memory of float64
    volume = image.get_fdata(dtype=np.float32)

    return volume


def KMeans(X, K, init="random", seed=None):
    """
    K-Means clustering (Algorithm 1).
    INPUT :
        - X    : data, array of shape (N, d), one row per point
        - K    : number of clusters
        - init : "random" (K points drawn at random) or "kmeans++" (Exercise 3)
        - seed : random seed, to obtain the same result at each run (None = different at each run)
    OUTPUT :
        - labels    : array of shape (N,), cluster index of each point
        - centroids : array of shape (K, d)
    """
    centroids = []

    # Choosing the type of centroids initial creation method
    if init == "random":
        random = np.random.default_rng(seed=seed)
        indices = random.choice(len(X), size=K, replace=False)
        centroids = X[indices].copy()

    new_labels = np.ones(len(X))

    while True: #While the clusters don't change anymore (always True since the distance wil always be smaller)
        distance = np.sum((X[:,None] - centroids[None,:])**2, axis=2)
        labels = distance.argmin(1)
        for i in range(0, K):
            if (len(X[labels == i])):
                centroids[i] = X[labels == i].mean(axis=0)
            else: 
                centroids[i] = X[distance.min(axis=1).argmax()]
        if np.array_equal(labels, new_labels):
            break

        new_labels = labels

    order = np.argsort(centroids[:, 0])
    remap = np.empty(K, dtype=int)
    remap[order] = np.arange(K)
    return remap[labels], centroids[order]





def cluster_volume(image, K=4, seed=1):
    """Run KMeans on every z plane. Returns the label volume (-1 = skipped plane) and centroids (Z, K)."""
    H, W, Z = image.shape
    label_volume = np.full((H, W, Z), -1, dtype=np.int16)
    centroids = np.full((Z, K), np.nan)

    for z in range(Z):
        print(f"\rClustering plane {z + 1}/{Z}", end="")
        X = image[:, :, z].reshape(-1, 1).astype(float)
        if np.unique(X).size < K:
            continue
        labels, c = KMeans(X, K, init="random", seed=seed)
        label_volume[:, :, z] = labels.reshape(H, W)
        centroids[z] = c[:, 0]
    print()
    return label_volume, centroids


def planar_clusters(image, label_volume, centroids, cmap="gray", alpha=0.5, bins=100):
    """
    Browse the clustering plane by plane:
      left   : original slice
      middle : clusters overlaid on the slice, one fixed colour per cluster
      right  : intensity histogram coloured by cluster, centroids as vertical lines
    """
    Z = image.shape[2]
    K = centroids.shape[1]
    start = Z // 2
    vmin, vmax = float(image.min()), float(image.max())

    colors = plt.cm.tab10(np.arange(K) % 10)            # cluster k -> colors[k], same on every plane
    cluster_cmap = ListedColormap(colors)

    fig, (ax_img, ax_lab, ax_hist) = plt.subplots(1, 3, figsize=(18, 5))
    plt.subplots_adjust(bottom=0.18, wspace=0.25)

    def labels_at(z):
        return np.ma.masked_less(label_volume[:, :, z], 0)   # hide skipped planes

    # left: original
    im = ax_img.imshow(image[:, :, start], cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ax_img.axis("off")

    # middle: slice + cluster overlay
    bg = ax_lab.imshow(image[:, :, start], cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ov = ax_lab.imshow(labels_at(start), cmap=cluster_cmap, vmin=-0.5, vmax=K - 0.5,
                       alpha=alpha, origin="lower", interpolation="nearest")
    ax_lab.axis("off")

    # right: histogram per cluster + centroid lines
    def draw_hist(z):
        ax_hist.clear()
        data = image[:, :, z].ravel()
        lab = label_volume[:, :, z].ravel()

        if lab[0] < 0:                                        # skipped plane
            ax_hist.hist(data, bins=bins, range=(vmin, vmax), color="lightgray", log=True)
        else:
            for k in range(K):
                ax_hist.hist(data[lab == k], bins=bins, range=(vmin, vmax),
                             color=colors[k], alpha=0.6, log=True)
                ax_hist.axvline(centroids[z, k], color=colors[k], lw=2, ls="--",
                                label=f"Cluster {k}: {centroids[z, k]:.1f}")
            ax_hist.legend(loc="upper right", fontsize=9)

        ax_hist.set_xlim(vmin, vmax)
        ax_hist.set_xlabel("Intensity")
        ax_hist.set_ylabel("Pixels (log)")
        ax_hist.set_title(f"Histogram & centroids | Z {z}")

    def set_titles(z):
        ax_img.set_title(f"Original | Z {z}")
        ax_lab.set_title(f"Clusters | Z {z}")

    draw_hist(start)
    set_titles(start)

    ax_slider = fig.add_axes([0.2, 0.05, 0.6, 0.03])
    z_slider = Slider(ax=ax_slider, label="Z", valmin=0, valmax=Z - 1,
                      valinit=start, valstep=1)

    def update(val):
        z = int(z_slider.val)
        im.set_data(image[:, :, z])
        bg.set_data(image[:, :, z])
        ov.set_data(labels_at(z))
        draw_hist(z)
        set_titles(z)
        fig.canvas.draw_idle()

    z_slider.on_changed(update)
    plt.show()
    return z_slider


sub = "sub-01"
ct_path = f"data/{sub}_CT.nii.gz"

ct = load_nifti(ct_path)
print("CT shape:", ct.shape)



label_volume, centroids = cluster_volume(ct, K=4, seed=1)
s = planar_clusters(ct, label_volume, centroids)   # keep `s`, or the slider stops working