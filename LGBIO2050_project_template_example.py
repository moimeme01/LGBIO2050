"""
[LGBIO2050] - Medical Imaging
Project: Localizing iEEG contacts in a CT scan - code template

Professors: Prof. G. Kerckhofs, Prof. J. Lee, Prof. B. Macq, Prof. G. Duchêne
Teaching assistants:
    Pauline Hermans (pauline.hermans@uclouvain.be)
    Nicolas Delinte (nicolas.delinte@uclouvain.be)
    Simon Francois (simon.b.francois@uclouvain.be)
2026-2027

Run this script from its own folder. It writes placeholder outputs until you
replace the TODOs.
"""

import os
import numpy as np
import nibabel as nib
import pyvista as pv
import matplotlib

matplotlib.use('MacOSX', force=True)
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter, center_of_mass, binary_opening, label, binary_dilation, binary_erosion, \
    binary_closing, maximum_filter, binary_fill_holes, generate_binary_structure
from skimage.morphology import ball, disk

#  Important values in HU. Source of the values (https://www.ncbi.nlm.nih.gov/books/NBK547721/)

SOFT_TISSUES_THRESHOLD = -250
BONES_THRESHOLD = 300
METAL_THRESHOLD = 3000

SMOOTHING_SIGMA = 1.5  # in voxels, about the radius of one contact
PEAK_RADIUS = 3  # in voxels, smaller than the spacing between two contacts

colormap = ListedColormap(["black", "red", "white", "grey"])
SOFT_TISSUES_CMAP = ListedColormap(["#D8C5C5", "#E5989B"])
LABEL_CMAP = ListedColormap(["black"] + [plt.get_cmap("tab20")(i) for i in range(20)])
BAR_COLOR = "tab:blue"  # bars of the size plot
BAR_HIGHLIGHT = "tab:red"  # bar of the z slice shown by the slider


# Tools and functions (feel free to add your own)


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


def save_nifti(volume, output_path, ct_path, dtype=np.uint8):
    """
    Save a volume as a NIfTI file.

    The affine information is retrieved from ct_path so that the segmentation
    correctly overlays the CT.

    The default dtype suits masks and segmentations. Use dtype=np.float32
    for other volumes.

    Parameters
    ----------
    volume : numpy array
    output_path : str
    ct_path : str
    dtype : TYPE, optional
        The default is np.uint8.

    Returns
    -------
    None
    """
    affine = nib.load(ct_path).affine
    nii_img = nib.Nifti1Image(np.asarray(volume).astype(dtype), affine)
    nib.save(nii_img, output_path)


def interactive_plot(CT_filepath, segmentation_filepath=None, shown_masks=None,
                     points_filepath=None):
    """
    Open an interactive 3D view of a CT volume, with optional surfaces from
    a segmentation file (NIfTI) and optional contact points (.npy).

    Parameters
    ----------
    CT_filepath : str
        Path to the CT NIfTI file.
    segmentation_filepath : str, optional
        Path to a segmentation NIfTI file on the same grid as the CT.
        One smoothed surface is drawn per non-zero masks (0 = background).
        If None, no surfaces are drawn.
    shown_masks : int or list of int, optional
        Mask(s) of the segmentation file to draw. If None, all non-zero
        masks are drawn. Masks absent from the file are ignored.
        Unused without a segmentation file.
    points_filepath : str, optional
        Path to a .npy file of contact coordinates in voxel space.
        Shape (n, 3): x, y, z -> all points in red.
        Shape (n, 4): x, y, z, label -> one color per electrode label.
    """
    CT = nib.load(CT_filepath).get_fdata(dtype=np.float32)
    grid = pv.ImageData(dimensions=np.array(CT.shape) + 1)
    grid.cell_data['CT'] = CT.ravel(order='F')
    del CT

    plotter = pv.Plotter()
    plotter.add_volume(grid, scalars='CT', cmap='gray', opacity=[0.0, 0.04],
                       show_scalar_bar=False)
    legend = False

    # One smoothed surface per segment of the segmentation mask
    if segmentation_filepath is not None:
        seg = nib.load(segmentation_filepath).get_fdata().astype(int)
        grid.cell_data['segmentation'] = seg.ravel(order='F')

        chosen = np.unique(seg[seg != 0])
        if shown_masks is not None:
            chosen = np.intersect1d(np.atleast_1d(shown_masks), chosen)

        colors = plt.get_cmap('Paired', max(len(chosen) + 1, 1))
        for i, s in enumerate(chosen):
            surface = grid.threshold(
                [s, s], scalars='segmentation').extract_surface(
                algorithm='dataset_surface')
            plotter.add_mesh(surface.smooth_taubin(n_iter=12),
                             color=colors(i)[:3], label=f'Mask {s}')
            legend = True

    # Contact points, one color per electrode label if a 4th column is given
    if points_filepath is not None:
        points = np.load(points_filepath)
        point_labels = points[:, 3] if points.shape[1] == 4 else np.zeros(
            len(points))
        unique_labels = np.unique(point_labels)
        colors = plt.get_cmap('gist_rainbow', len(unique_labels))

        for i, lab in enumerate(unique_labels):
            color = 'red' if points.shape[1] == 3 else colors(i)[:3]
            name = 'Contacts' if points.shape[1] == 3 else f'Electrode {lab:g}'
            plotter.add_mesh(pv.PolyData(points[point_labels == lab, :3].astype(float)),
                             color=color, label=name, point_size=10,
                             render_points_as_spheres=True)
            legend = True

    if legend:
        plotter.add_legend()

    plotter.show()
    return


def _remove_contour(cs):
    """
    AI-generated.

    Remove a contour set (works on old and new matplotlib versions).
    """
    if cs is None:
        return
    try:
        cs.remove()  # matplotlib >= 3.8
    except AttributeError:
        for coll in cs.collections:  # older versions
            coll.remove()


def _draw_contour(ax, mask_slice, color):
    """
    AI-generated.

    Draw contours of a binary mask slice, or nothing if the slice is empty/full.
    """
    if mask_slice.min() == mask_slice.max():  # no edge to draw -> avoid matplotlib warning
        return None
    return ax.contour(mask_slice.astype(float), levels=[0.5],
                      colors=color, linewidths=2)


def _label_slice(label_slice):
    """
    AI-generated.

    Map label values onto LABEL_CMAP indices: 0 stays background (black),
    labels 1, 2, 3... get colours 1, 2, 3... and cycle after the last colour.
    """
    n_colors = LABEL_CMAP.N - 1  # colours available for labels
    label_slice = np.asarray(label_slice).astype(int)
    return np.where(label_slice > 0, (label_slice - 1) % n_colors + 1, 0)


def planar_images(images, titles, masks=None, cmap="gray", mask_color="yellow", label_images=None,
                  bar_values=None, bar_ylabel="value"):
    """
    AI-generated.

    Browse several 3D volumes (H, W, Z) side by side with one shared Z slider.

    images       : list of 3D arrays
    titles       : list of titles, one per image
    masks        : optional list, one per image: a 3D binary mask (H, W, Z) or None
    cmap         : colormap for the intensity images
    mask_color   : contour colour (a single colour, or a list with one per image)
    label_images : optional list of booleans, one per image. True -> the image
                   is a label volume and each label is drawn in its own colour
                   (LABEL_CMAP). If None, integer and boolean volumes (masks,
                   segmentations, outputs of label()) are treated as label
                   volumes, and float volumes (the CT) are shown in `cmap`.
    bar_values   : optional 1D array, one value per z slice (bar_values[z]).
                   If given, a bar plot is drawn under the images and the bar
                   of the current z slice is highlighted.
    bar_ylabel   : y-axis label of the bar plot.
    """
    n = len(images)
    if masks is None:
        masks = [None] * n
    colors = mask_color if isinstance(mask_color, (list, tuple)) else [mask_color] * n
    if label_images is None:
        label_images = [np.issubdtype(np.asarray(img).dtype, np.integer)
                        or np.asarray(img).dtype == bool for img in images]

    z_slice = min(img.shape[2] for img in images)
    if len({img.shape[2] for img in images}) > 1:
        print(f"Images have different depths, slider limited to {z_slice} slices")

    start = z_slice // 2

    def slice_to_show(image, is_label, slice):
        """Slice to display: label indices for label volumes, raw values otherwise."""
        return _label_slice(image[:, :, slice]) if is_label else image[:, :, slice]

    def make_title(title, image, is_label, slice):
        """Title with the slice number, plus the number of labels for label volumes."""
        if is_label:
            n_labels = np.count_nonzero(np.unique(image[:, :, slice]))
            return f"{title} | Z {slice} | {n_labels} label(s)"
        return f"{title} | Z {slice}"

    bars, z_line = None, None
    if bar_values is None:
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        axes = np.atleast_1d(axes)
        plt.subplots_adjust(bottom=0.15)
        slider_rect = [0.2, 0.05, 0.6, 0.03]
    else:
        # images on the top row, bar plot on the whole bottom row
        fig = plt.figure(figsize=(6 * n, 9))
        gs = fig.add_gridspec(2, n, height_ratios=[3, 2], hspace=0.25,
                              top=0.95, bottom=0.12)
        axes = np.array([fig.add_subplot(gs[0, i]) for i in range(n)])
        ax_bar = fig.add_subplot(gs[1, :])
        bar_values = np.asarray(bar_values)
        bars = ax_bar.bar(np.arange(len(bar_values)), bar_values, width=1.0,
                          color=BAR_COLOR)
        if start < len(bars):
            bars[start].set_color(BAR_HIGHLIGHT)
        # vertical line: keeps the current slice visible even when its bar is 0
        z_line = ax_bar.axvline(start, color=BAR_HIGHLIGHT, linestyle="--",
                                linewidth=1, alpha=0.6)
        ax_bar.set_xlim(-0.5, len(bar_values) - 0.5)
        ax_bar.set_xlabel("z slice")
        ax_bar.set_ylabel(bar_ylabel)
        slider_rect = [0.2, 0.03, 0.6, 0.025]
    highlighted = [start]  # index of the currently highlighted bar

    shown, contours = [], []
    for ax, image, title, mask, color, is_label in zip(axes, images, titles, masks,
                                                       colors, label_images):
        if is_label:
            # fixed range 0..N-1 so that each label keeps the same colour on every slice
            im = ax.imshow(slice_to_show(image, True, start), cmap=LABEL_CMAP,
                           origin="lower", vmin=0, vmax=LABEL_CMAP.N - 1,
                           interpolation="nearest")
        else:
            # fix the contrast on the whole volume, otherwise it stays locked to the first slice
            im = ax.imshow(image[:, :, start], cmap=cmap, origin="lower",
                           vmin=image.min(), vmax=image.max())
        shown.append(im)
        contours.append(_draw_contour(ax, mask[:, :, start], color) if mask is not None else None)
        ax.set_title(make_title(title, image, is_label, start))
        ax.axis("off")

    ax_slider = fig.add_axes(slider_rect)
    z_slider = Slider(ax=ax_slider, label="Z", valmin=0, valmax=z_slice - 1,
                      valinit=start, valstep=1)

    def update(val):
        slice = int(z_slider.val)
        for i, (ax, image, title, mask, is_label) in enumerate(
                zip(axes, images, titles, masks, label_images)):
            shown[i].set_data(slice_to_show(image, is_label, slice))
            if mask is not None:
                _remove_contour(contours[i])
                contours[i] = _draw_contour(ax, mask[:, :, slice], colors[i])
            ax.set_title(make_title(title, image, is_label, slice))
        if bars is not None:
            old = highlighted[0]
            if old < len(bars):
                bars[old].set_color(BAR_COLOR)
            if slice < len(bars):
                bars[slice].set_color(BAR_HIGHLIGHT)
            z_line.set_xdata([slice, slice])
            highlighted[0] = slice
        fig.canvas.draw_idle()

    z_slider.on_changed(update)
    plt.show()
    return z_slider


def make_segmentation(image):
    """
    Find the different elements of the image, based on values found on internet (https://www.ncbi.nlm.nih.gov/books/NBK547721/)

    Inputs:
    -------
        image: A numpy array of dimensions (H, W, z) coming from a CT scan of the head

    Returns:
    --------
        results: A numpy array of shape (H, W, z) with:
            -> zeros for the air and the background
            -> ones: for soft tissues (like skin and brain)
            -> twos: for bones
            -> threes: for metal
    """
    result = np.zeros(image.shape, dtype=np.uint8)  # Initialized as only air
    result[(image >= SOFT_TISSUES_THRESHOLD) & (image < BONES_THRESHOLD)] = 1  # HU for soft tissues
    result[(image >= BONES_THRESHOLD) & (image < METAL_THRESHOLD)] = 2  # HU for bones
    result[image >= METAL_THRESHOLD] = 3  #  HU for metal
    return result


def find_brain(slice, previous_slice, in_brain, lobes):
    """
    Finding the brain for each slice. Basically the brain is the label that have the biggest overlap <=> that is continuous to the previous slice.

    Inputs:
    -------
        -> slice: the current z slice to analyse
        -> previous slice: the previous slice (to compute the overlap)
        -> in_brain: If we are no longer in the brain we return 0:
    Outputs:
    --------
        -> result_slice: the current slice, a numpy matrix of shape (H, W), with ones where the brain is located.
        -> size: an integer, the number of pixels in the brain, on this slice.
    """

    result_slice = np.zeros(slice.shape, dtype=np.uint8)
    slice = binary_opening(slice, disk(2))

    binary_classify = slice > 0.5  # Where slice is True
    labels, n = label(binary_classify)
    sizes = np.bincount(labels.ravel())[1:]  # 1: to skip the background

    if n <= 1 or not in_brain:  # We have only one or less soft-tissue component or, we are no longer in the brain (air, cables, neck, ...)
        return result_slice, 0

    common_labels = labels[previous_slice.astype(bool)]
    overlaps = np.bincount(common_labels, minlength=n + 1)[1:]
    if lobes:
        # We will take the 2 or 3 bigger overlapping parts
        result_slice[(labels > 0) & previous_slice.astype(bool)] = 1
        return result_slice, np.count_nonzero(result_slice)

    brain_label = np.argmax(overlaps) + 1
    result_slice[labels == brain_label] = 1

    #  Check if size is increasing too much: 100% of increasing means that there is more than only the brain. Threshold choosen empirically
    if sizes[brain_label - 1] / np.count_nonzero(previous_slice) > 2:
        return np.zeros(slice.shape, dtype=np.uint8), 0

    return result_slice, sizes[brain_label - 1]


def process_slice(segmentation, z, return_volume, size_matrixes, soft_tissue_volume, prev_slice, in_brain):
    """
    This function computes the brain slice. Need to run all the script as segmentation is considered a global variable (not input in this funcction)
    """
    expanded_skull = binary_dilation(segmentation[:, :, z] == 2, disk(2))
    soft = (segmentation[:, :, z] == 1) & ~(expanded_skull)
    soft_erode = binary_erosion(soft, disk(5))  # So that the gap between zones will become more visible
    soft_closed = binary_closing(soft_erode, disk(5))  # To close the gaps
    soft_tissue_volume[:, :, z] = soft_closed
    return_volume[:, :, z], size = find_brain(slice=soft_closed, previous_slice=prev_slice, in_brain=in_brain,
                                              lobes=z < 85)
    size_matrixes[z] = size
    prev_slice = return_volume[:, :, z]
    if np.count_nonzero(return_volume[:, :, z].ravel()) == 0:  # we have an empty slice => end of brain
        in_brain = False
    return return_volume, soft_tissue_volume, size_matrixes, prev_slice, in_brain


def make_brain_mask(image, segmentation):
    """
    finding the brain into the image. We use the segmentation calculated on the step 1 to consider only the soft tissues.
    To start, I put a slice of ones as previous slice, because at half the image, the brain is the largest label of the slice, then we go up or down taking the largest
    label that overlap the previous one

    Input:
    ------
        image: A numpy array of dimensions (H, W, z) coming from a CT scan of the head

    Outputs:
    --------
        brain: A numpy array of dimensions (H, W, z) containing ones only where the brain is located.
    """

    H, W, z_slice = image.shape
    print(f"Image has {z_slice} z slices")

    ### Variable initializations
    brain_volume = np.zeros((H, W, z_slice), dtype=np.uint8)
    soft_tissues_volume = np.zeros((H, W, z_slice), dtype=np.uint8)
    all_sizes = np.zeros(z_slice)
    prev_slice = np.ones((H, W), dtype=np.uint8)
    in_brain = True

    ### Calculating the upper brain part
    for z_up in range(z_slice // 2, z_slice, 1):  # We take the upper part of the brain
        print(f"\rCalculating upper part: {z_up}/{z_slice // 2}.", end="")
        brain_volume, soft_tissues_volume, all_sizes, prev_slice, in_brain = process_slice(segmentation, z_up,
                                                                                           brain_volume, all_sizes,
                                                                                           soft_tissues_volume,
                                                                                           prev_slice, in_brain)

    ### Resetting ending variables
    in_brain = True
    prev_slice = brain_volume[:, :, z_slice // 2 + 1]

    ### Calculating bottom brain part
    for z_down in range(z_slice // 2, -1, -1):
        print(f"\rCalculating lower part: {z_slice // 2 - z_down}/{z_slice // 2}.", end="")
        brain_volume, soft_tissues_volume, all_sizes, prev_slice, in_brain = process_slice(segmentation, z_down,
                                                                                           brain_volume, all_sizes,
                                                                                           soft_tissues_volume,
                                                                                           prev_slice, in_brain)

    print("\n Dilating to fill the holes")
    brain_volume = binary_dilation(brain_volume, ball(12))
    print("Filling the holes")
    brain_volume = binary_fill_holes(brain_volume, ball(6))
    print("Eroding to resize slightly the brain")
    brain_volume = binary_erosion(brain_volume, ball(9))

    ### Displaying brain per slice, AI Generated, for debugging only
    planar_images([soft_tissues_volume, image, brain_volume],
                  ["soft tissues image", "original image", "brain mask (returned)"],
                  masks=[soft_tissues_volume, None, None], cmap="gray", bar_values=all_sizes,
                  bar_ylabel="brain sizes in pixel")

    return brain_volume

#CLAUDE
def label_electrodes(coords, tol=4, min_contacts=3, min_pair=10):
    pts = np.asarray(coords, dtype=float)
    labels = -np.ones(len(pts), dtype=int)
    remaining = np.arange(len(pts))
    n_el = 0
    while len(remaining) >= min_contacts:
        P = pts[remaining]
        best = np.zeros(len(P), dtype=bool)
        for a in range(len(P)):
            D = P - P[a]
            dist = np.linalg.norm(D, axis=1)
            U = D / np.maximum(dist, 1e-9)[:, None]
            inl = (dist ** 2)[:, None] - (D @ U.T) ** 2 < tol ** 2
            counts = inl.sum(axis=0)
            counts[dist < min_pair] = 0
            m = counts.argmax()
            if counts[m] > best.sum():
                best = inl[:, m]
        if best.sum() < min_contacts:
            break
        labels[remaining[best]] = n_el
        n_el += 1
        remaining = remaining[~best]
    return labels
def electrode_mask(segmentation, image, brain_vol):
    # electrodes = binary_opening(electrodes, structure=ball(3)) # Thanks to this we have all the heads of the electrodes.
    # electrodes = binary_closing(electrodes, structure=ball(2))
    # positions = np.transpose(electrodes.nonzero())
    # print(positions)
    print(f"the brain has {np.count_nonzero(brain_vol)} non_zero points")
    metal = segmentation == 3
    in_brain_electrodes = metal & (brain_vol == 1)

    in_brain_intensities = np.where(in_brain_electrodes, image, 0)
    smoothed = gaussian_filter(in_brain_intensities, sigma=SMOOTHING_SIGMA)

    filtered_intensities = maximum_filter(smoothed, footprint=ball(PEAK_RADIUS))
    peaks = (smoothed == filtered_intensities) & in_brain_electrodes

    labels, n_contacts = label(peaks, structure=generate_binary_structure(3, 3))
    centres = center_of_mass(peaks, labels, range(1, n_contacts + 1))
    coordinates = np.rint(np.array(centres)).astype(int).reshape(-1, 3)
    print(f"{len(coordinates)} peaks found")

    #BONUS
    #electrode = binary_dilation(peaks, ball(4, strict_radius=False))
    #electrode_labels, n_electrodes = label(electrode,structure=generate_binary_structure(3, 3))
    #print(f"{n_electrodes} electrodes found")

    #coordinates_with_labels = []
    #for coordinate in coordinates:
        #i,j,k = coordinate[0],coordinate[1],coordinate[2]
        #electrode_label = electrode_labels[i,j,k]
        #coordinates_with_labels.append([i,j,k,electrode_label])

    #coordinates = np.array(coordinates_with_labels)

    #CLAUDE
    electrode_labels = label_electrodes(coordinates)
    coordinates = np.column_stack([coordinates, electrode_labels])

    return coordinates


if __name__ == '__main__':
    # %% Set paths and load CT

    sub = "sub-01"
    ct_path = f"data/{sub}_CT.nii.gz"

    os.makedirs("output", exist_ok=True)

    ct = load_nifti(ct_path)
    print("CT shape:", ct.shape)

    # %% Task A: preliminary segmentation

    segmentation = make_segmentation(ct)

    task1_path = f"output/{sub}_task-1_segmentation.nii.gz"
    save_nifti(segmentation, task1_path, ct_path)

    # %% Task B: brain mask

    brain_mask = load_nifti(f"output/{sub}_task-2_brain-mask.nii.gz") #make_brain_mask(ct, segmentation)
    task2_path = f"output/{sub}_task-2_brain-mask.nii.gz"
    save_nifti(brain_mask, task2_path, ct_path)

    # %% Task C: coordinates of the electrode contacts

    # TODO coordinates (task C)
    electrode_positions = electrode_mask(segmentation=segmentation, image=ct, brain_vol=brain_mask)

    task3_path = f"output/{sub}_task-3_coordinates.npy"
    np.save(task3_path, electrode_positions)

    # %% Visualization function

    # The 3 first plots will only show the CT as the segmantion files are
    # currently all zeros. Complete the TODOs to see them on the plot.
    # The plots are not interactive in Jupyter Notebook.
    # Adjust the function arguments to control what is displayed.

    # Show soft-tissue mask
    # interactive_plot( ct_path, segmentation_filepath=task1_path, shown_masks=[1])

    # Show bone and metal mask
    # interactive_plot(ct_path, segmentation_filepath=task1_path, shown_masks=[2])

    # Show brain mask
    # interactive_plot(ct_path, segmentation_filepath=task2_path)

    # Show contacts points
    interactive_plot(ct_path, points_filepath=task3_path)



    
