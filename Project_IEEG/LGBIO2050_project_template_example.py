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
import threading
import time
import itertools
import numpy as np
import nibabel as nib
import pyvista as pv
import matplotlib.pyplot as plt
from contextlib import contextmanager
from datetime import datetime as dt
from matplotlib.widgets import Slider
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter, center_of_mass, binary_opening, label, binary_dilation, binary_erosion, binary_closing, maximum_filter, binary_fill_holes, generate_binary_structure
from scipy.spatial.distance import cdist
from skimage.morphology import ball, disk

#%%########################
### Parameter defintion ###
###########################

# Important values in HU. Source of the values (https://www.ncbi.nlm.nih.gov/books/NBK547721/)

SOFT_TISSUES_THRESHOLD = -250 
BONES_THRESHOLD = 300
METAL_THRESHOLD = 3000

SMOOTHING_SIGMA = 1.5   # in voxels, about the radius of one contact
PEAK_RADIUS = 3         # in voxels, smaller than the spacing between two contacts

MAX_ANGLE = 20
MAX_COS = np.cos(np.radians(MAX_ANGLE))
MAX_DISTANCE = 15
LINE_TOLLERANCE = 2
MERGE_GAP = 25.0 


colormap = ListedColormap(["black", "red", "white", "grey"])
SOFT_TISSUES_CMAP = ListedColormap(["#D8C5C5", "#E5989B"])
LABEL_CMAP = ListedColormap(["black"] + [plt.get_cmap("tab20")(i) for i in range(20)])
BAR_COLOR = "tab:blue"        # bars of the size plot
LINE_COLORS = ["tab:orange", "tab:green", "tab:purple"]   # extra series of the bar plot
BAR_HIGHLIGHT = "tab:red"     # bar of the z slice shown by the slider

#%%#########################################
### File handle functions (load or save) ###
############################################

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

#%%#########################################################
### Visual functions (interractive plots, 2D plots, ...) ###
############################################################

@contextmanager
def working(message):
    """
    AI generated

    Show an animated message ("message .", "message ..", "message ...") while
    the code inside the `with` block runs, then print the time it took.
    """
    stop = threading.Event()

    def animate():
        for dots in itertools.cycle([".  ", ".. ", "..."]):
            if stop.is_set():
                break
            print(f"\r{message} {dots}", end="", flush=True)
            time.sleep(0.4)

    thread = threading.Thread(target=animate, daemon=True)
    start = time.time()
    thread.start()
    try:
        yield                                  # the code inside the `with` block runs here
    finally:
        stop.set()
        thread.join()
        print(f"\r{message}: done ({time.time() - start:.1f} s)")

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

        colors = plt.get_cmap('Paired', max(len(chosen)+1, 1))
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
        cs.remove()                      # matplotlib >= 3.8
    except AttributeError:
        for coll in cs.collections:      # older versions
            coll.remove()


def _draw_contour(ax, mask_slice, color):
    """
    AI-generated.
    
    Draw contours of a binary mask slice, or nothing if the slice is empty/full.
    """
    if mask_slice.min() == mask_slice.max():   # no edge to draw -> avoid matplotlib warning
        return None
    return ax.contour(mask_slice.astype(float), levels=[0.5],
                      colors=color, linewidths=2)

def _label_slice(label_slice):
    """
    AI-generated.

    Map label values onto LABEL_CMAP indices: 0 stays background (black),
    labels 1, 2, 3... get colours 1, 2, 3... and cycle after the last colour.
    """
    n_colors = LABEL_CMAP.N - 1                      # colours available for labels
    label_slice = np.asarray(label_slice).astype(int)
    return np.where(label_slice > 0, (label_slice - 1) % n_colors + 1, 0)

def planar_images(images, titles, masks=None, cmap="gray", mask_color="yellow", label_images=None,
                  bar_values=None, bar_ylabel="value", bar_labels=None, bar_title=None):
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
    bar_values   : optional 1D array, one value per z slice (bar_values[z]),
                   or a list of such arrays to compare several series.
                   If given, a plot is drawn under the images: the first series
                   as bars (the bar of the current z slice is highlighted), the
                   other series as lines on the same axes.
    bar_ylabel   : y-axis label of the bar plot.
    bar_labels   : optional list of names, one per series, shown in the legend
                   and in the title next to the values of the current slice.
    bar_title    : optional title of the bar plot.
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
            return f"{title} \n | Z {slice} | {n_labels} label(s)"
        return f"{title}\n | Z {slice}"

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
        # one series (1D array) or several (list of 1D arrays)
        if np.ndim(bar_values) == 1:
            series = [np.asarray(bar_values)]
        else:
            series = [np.asarray(values) for values in bar_values]
        names = bar_labels if bar_labels is not None else [None] * len(series)
        x = np.arange(len(series[0]))

        # first series: bars, the bar of the current slice is highlighted
        bars = ax_bar.bar(x, series[0], width=1.0, color=BAR_COLOR, label=names[0])
        if start < len(bars):
            bars[start].set_color(BAR_HIGHLIGHT)
        # other series: lines on the same axes, so the values can be compared directly
        for values, name, color in zip(series[1:], names[1:], LINE_COLORS):
            ax_bar.step(np.arange(len(values)), values, where="mid", color=color,
                        linewidth=1.5, label=name)
        # vertical line: keeps the current slice visible even when its bar is 0
        z_line = ax_bar.axvline(start, color=BAR_HIGHLIGHT, linestyle="--",
                                linewidth=1, alpha=0.6)
        ax_bar.set_xlim(-0.5, len(series[0]) - 0.5)
        ax_bar.set_xlabel("z slice")
        ax_bar.set_ylabel(bar_ylabel)
        if bar_labels is not None:
            ax_bar.legend(loc="upper right")

        def bar_plot_title(slice):
            """Title of the bar plot, with the value of each series at the current slice."""
            values = ", ".join(f"{name if name is not None else 'value'}: {v[slice]:g}"
                               for name, v in zip(names, series) if slice < len(v))
            prefix = f"{bar_title} | " if bar_title else ""
            return f"{prefix}Z {slice} | {values}"

        ax_bar.set_title(bar_plot_title(start))
        slider_rect = [0.2, 0.03, 0.6, 0.025]
    highlighted = [start]   # index of the currently highlighted bar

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
            ax_bar.set_title(bar_plot_title(slice))
            highlighted[0] = slice
        fig.canvas.draw_idle()

    z_slider.on_changed(update)
    plt.show()
    return z_slider


def interactive_plot_electrodes(CT_filepath, points_filepath):
    """
    AI generated 

    Open an interactive 3D view of the CT with the electrode contacts, and one
    checkbox per electrode to show or hide it. An extra "All" checkbox shows or
    hides every electrode at once.

    Parameters
    ----------
    CT_filepath : str
        Path to the CT NIfTI file.
    points_filepath : str
        Path to a .npy file of shape (n, 4): i, j, k, electrode label.
    """
    # CT volume, drawn almost transparent as in interactive_plot
    CT = nib.load(CT_filepath).get_fdata(dtype=np.float32)
    grid = pv.ImageData(dimensions=np.array(CT.shape) + 1)
    grid.cell_data['CT'] = CT.ravel(order='F')
    del CT

    plotter = pv.Plotter(window_size=(1200, 900))
    plotter.add_volume(grid, scalars='CT', cmap='gray', opacity=[0.0, 0.04],
                       show_scalar_bar=False)

    points = np.load(points_filepath)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected an array of shape (n, 4), got {points.shape}")

    labels = np.unique(points[:, 3])
    colors = plt.get_cmap('gist_rainbow', len(labels))

    # Layout of the checkboxes, in pixels from the bottom-left corner
    box_size, spacing, margin = 25, 32, 10
    top = 900 - 60

    actors, checkboxes = [], []
    for row, lab in enumerate(labels):
        color = colors(row)[:3]
        electrode = points[points[:, 3] == lab, :3].astype(float)

        actor = plotter.add_mesh(pv.PolyData(electrode), color=color,
                                 point_size=12, render_points_as_spheres=True)
        actors.append(actor)

        # One checkbox per electrode, in the colour of the electrode.
        # `a=actor` freezes the current actor in the callback (otherwise every
        # checkbox would control the last electrode).
        y = top - (row + 1) * spacing
        checkbox = plotter.add_checkbox_button_widget(
            lambda state, a=actor: a.SetVisibility(state),
            value=True, position=(margin, y), size=box_size,
            color_on=color, color_off='grey', background_color='white')
        checkboxes.append(checkbox)
        plotter.add_text(f"Electrode {lab:g} ({len(electrode)} contacts)",
                         position=(margin + box_size + 10, y + 3), font_size=10)

    def show_all(state):
        """Show or hide every electrode, and tick or untick their checkboxes."""
        for actor, checkbox in zip(actors, checkboxes):
            actor.SetVisibility(state)
            checkbox.GetRepresentation().SetState(int(state))

    plotter.add_checkbox_button_widget(show_all, value=True,
                                       position=(margin, top), size=box_size,
                                       color_on='white', color_off='grey',
                                       background_color='white')
    plotter.add_text("All", position=(margin + box_size + 10, top + 3),
                     font_size=10)

    plotter.show()

#%%###################
### Main functions ###
######################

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
    print("Segmenting the image...")
    result = np.zeros(image.shape, dtype=np.uint8) # Initialized as only air
    result[(image >= SOFT_TISSUES_THRESHOLD) & (image < BONES_THRESHOLD)] = 1 # HU for soft tissues
    result[(image >= BONES_THRESHOLD) & (image < METAL_THRESHOLD)] = 2 # HU for bones 
    result[image >= METAL_THRESHOLD] = 3 # HU for metal
    print("Image segmented successfully. ")
    print("The Ct scan have the following composition: ")
    print(f"     -> {np.count_nonzero(result == 1)} soft tissues voxels")
    print(f"     -> {np.count_nonzero(result == 2)} bone voxels")
    print(f"     -> {np.count_nonzero(result == 3)} metal voxels")
    return result



def find_brain(slice, previous_slice, in_brain, lobes):
    """
    Finding the brain for each slice. Basically the brain is the label that have the biggest overlap <=> that is continuous to the previous slice. 
    If there are lobes, we take all the pixels that overlaps the previous slice. Not only the biggest component.
    Inputs:
    -------
        -> slice: the current z slice to analyse
        -> previous slice: the previous slice (to compute the overlap)
        -> in_brain: If we are no longer in the brain we return 0:
        -> lobes: a boolean value based on where we locate in the brain. Under a certain value, there are the frontal and both temporal lobes that needs to be taken into account.
    Outputs:
    --------
        -> result_slice: the current slice, a numpy matrix of shape (H, W), with ones where the brain is located.
        -> size: an integer, the number of pixels in the brain, on this slice. 
    """

    result_slice = np.zeros(slice.shape, dtype=np.uint8)
    slice = binary_opening(slice, disk(2))

    binary_classify = slice > 0.5 # Where slice is True
    labels, n = label(binary_classify)
    sizes = np.bincount(labels.ravel())[1:] # 1: to skip the background

    if n <= 1 or not in_brain:  # We have only one or less soft-tissue component or, we are no longer in the brain (air, cables, neck, ...)
        return result_slice, 0
    
    common_labels = labels[previous_slice.astype(bool)]
    overlaps = np.bincount(common_labels, minlength=n+1)[1:]
    if lobes: 
        # We select all the overlapping parts.
        result_slice[(labels > 0) & previous_slice.astype(bool)] = 1
        return result_slice, np.count_nonzero(result_slice)
        
    brain_label = np.argmax(overlaps) + 1
    result_slice[labels == brain_label] = 1
    
    # Check if size is increasing too much: 100% of increasing means that there is more than only the brain. Threshold choosen empirically
    if sizes[brain_label - 1]/np.count_nonzero(previous_slice) > 2:
        return  np.zeros(slice.shape, dtype=np.uint8), 0
    
    
    
    return result_slice, sizes[brain_label - 1]

def process_slice(segmentation, z, return_volume, size_matrixes, soft_tissue_volume, prev_slice, in_brain):
    """
    This function computes the brain slice. Need to run all the script as segmentation is considered a global variable (not input in this function)
    TODO check the results if 2D or 3D lines 505 -> 509 (the process of the soft tissues)
    Inputs:
    -------
        -> segmentation: A numpy array of shape (H, W, z) with the segmentation results from step 1
        -> z: the z index of the current slice
        -> return volume: the resulting (H, W, z) array that contains all the brain voxels
        -> size_matrixes: An array of length z with all the sizes of the brain slices. 
        -> soft_tissue_volume: the resulting soft tissues of the segmentation
        -> prev_slice: The previous z slice of the brain 
        -> in_brain: A boolean telling if we are in the brain or not, if not => put directly to 0 all the values in this slice.

    Outputs:
    --------
        -> return_volume: the resulting (H, W, z) array that contains all the brain voxels, updated with current z slice
        -> soft_tissue_volume: the resulting soft tissues of the segmentation, updated with current z slice
        -> size_matrixes: An array of length z with all the sizes of the brain slices, updated with current z slice
        -> prev_slice: the previous slice become the actual slice (ready for the next iteration.)
        -> in_brain: A boolean telling if we are in the brain or not, updated with current z slice
    """
    expanded_skull = binary_dilation(segmentation[:, :, z]==2, disk(2))
    soft = (segmentation[:, :, z] == 1) & ~(expanded_skull)
    soft_erode = binary_erosion(soft, disk(5))    # So that the gap between zones will become more visible
    soft_closed = binary_closing(soft_erode, disk(5)) # To close the gaps
    soft_tissue_volume[:, :, z] = soft_closed
    return_volume[:, :, z], size = find_brain(slice=soft_closed, previous_slice=prev_slice, in_brain=in_brain, lobes=z<85)
    size_matrixes[z] = size
    prev_slice = return_volume[:, :, z]
    if np.count_nonzero(return_volume[:, :, z].ravel()) == 0: # we have an empty slice => end of brain
        in_brain = False
    return return_volume, soft_tissue_volume, size_matrixes, prev_slice, in_brain


def make_brain_mask(image, segmentation):
    """
    Finding the brain into the image. We use the segmentation calculated on the step 1 to consider only the soft tissues.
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

    print("Finding the brain...")

    ### Variable initializations 
    brain_volume = np.zeros((H, W, z_slice), dtype=np.uint8)
    result = np.zeros((H, W, z_slice), dtype=np.uint8)
    soft_tissues_volume = np.zeros((H, W, z_slice), dtype=np.uint8)
    all_sizes = np.zeros(z_slice)
    prev_slice = np.ones((H, W), dtype=np.uint8)
    in_brain = True
    
    ### Calculating the upper brain part
    for z_up in range(z_slice//2, z_slice, 1): # We take the upper part of the brain
        print(f"\rCalculating upper part: slice {z_up}/{z_slice-1}.", end="")
        brain_volume, soft_tissues_volume, all_sizes, prev_slice, in_brain = process_slice(segmentation, z_up, brain_volume, all_sizes, soft_tissues_volume, prev_slice, in_brain)
    
    print("\nUpper part: done")

    ### Resetting ending variables
    in_brain = True
    prev_slice = brain_volume[:, :, z_slice//2+1]

    ### Calculating bottom brain part
    for z_down in range(z_slice//2, -1, -1):
        print(f"\rCalculating lower part: slice {z_down}/{z_slice-1}.  ", end="")
        brain_volume, soft_tissues_volume, all_sizes, prev_slice, in_brain = process_slice(segmentation, z_down, brain_volume, all_sizes, soft_tissues_volume, prev_slice, in_brain)
    print("\nLower part: done")

    # The 3 next values (12, 6 and 9) have been foound empirically
    with working("Dilating to fill the holes") :
        result = binary_dilation(brain_volume, ball(12))
    with working("Filling the holes"):
        result = binary_fill_holes(result, ball(6))
    with working("Eroding to resize slightly the brain"):
        result = binary_erosion(result, ball(9))

    all_sizes_after = [np.count_nonzero(result[:,:,k]) for k in range(0, z_slice)]
    
    ### Displaying brain per slice, AI Generated, for debugging only
    print("You have to close the plots to continue.")
    planar_images(images=[segmentation==1, soft_tissues_volume, brain_volume, result], 
                  titles=["Image segmentation \n(soft tissues)", "Soft tissues after \nthe pre-processing", "Brain mask \n(before post-processing)", "Brain mask \n(after post-processing)"], 
                  masks=[None, soft_tissues_volume, None, None], 
                  bar_values=[all_sizes, all_sizes_after], 
                  bar_labels=["before post-processing", "after post-processing"],
                  bar_title="brain sizes per slice", 
                  bar_ylabel="# voxels")
    print(f"Brain found successfully with a total of {np.count_nonzero(brain_volume)} voxels")
    return brain_volume


def electrode_mask(segmentation, image,  brain_vol): 
    """
    Takes all the metal voxels that are into the brain, then return 1 voxel per contact points. 
    To do this, we take into accont the intensities of the voxels in the original image. the contacts are where there are peaks of intensity 
    of the electrodes inside the brain. 
    
    Inputs:
    -------
        -> segmentation: A numpy array of dimensions (H, W, z) with the results of step 1
        -> image: A numpy array of dimensions (H, W, z) coming from a CT scan of the head
        -> brain_vol: A numpy array of dimensions (H, W, z) with ones only when we are in the brain (result of step 2).

    Outputs:
    --------
        -> coordinates: a numpy array of shape (n, 3) with the contact points of each electrodes.
    """
    print("Finding the electrode contact points inside the brain...")
    metal = segmentation == 3
    in_brain_electrodes = metal & (brain_vol == 1)

    in_brain_intensities = np.where(in_brain_electrodes, image, 0)
    smoothed = gaussian_filter(in_brain_intensities, sigma=SMOOTHING_SIGMA)

    filtered_intensities = maximum_filter(smoothed, footprint=ball(PEAK_RADIUS))
    peaks = (smoothed == filtered_intensities) & in_brain_electrodes
    
    labels, n_contacts = label(peaks, structure=generate_binary_structure(3, 3))
    centres = center_of_mass(peaks, labels, range(1, n_contacts+1))
    coordinates = np.rint(np.array(centres)).astype(int).reshape(-1, 3)

    print(f"{len(coordinates)} contact points found")

    return coordinates


def bend_the_electrode(neighbours, points, a, b):
    """
    Helper function to define if a point bend the electrode more than 30 degrees or not

    Inputs:
        -> neighours: The neighbours of point a
        -> points: all the contacts coordinates
        -> a: actual point
        -> b: next point to study
    
    Outputs:
    --------
        -> Bool: True if it bend the electrodes, False if the electrode remains straight

    """

    if not neighbours[a]:   # a have no neighbours => so the begin of an electrode
        return False

    prev_vector = points[a] - points[neighbours[a][0]]
    next_vector = points[b] - points[a]
    cosine = prev_vector @ next_vector / (np.linalg.norm(prev_vector) * np.linalg.norm(next_vector)) # from cos theta = a * b / (||a|| * ||b||)
    if cosine < MAX_COS: 
        return True
    return False

def best_fit_line(points):
    """
    Least-squares 3D line through a set of points. difference with LSD (Least Square Distance) is that svd compute the perpendicular distance instead of y-distance.
    We then take the line that make the smallest distance between the points.
    
    Inputs:
    -------
        -> points: an 2D array with points coordinates 
    Outputs:
    --------
        -> centre: the mean of the points
        -> direction: A unit vector telling the direction of the line
    """
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[0]

def distance_to_line(points, centre, direction):
    """
    Distance of each point to the line (centre, direction).
    
    Inputs:
    -------
        -> points: A (n, 3) array with the points coordinates. 
        -> centre: The coordinate of the centre of the electrode
        -> direction: A vector, with the direction of the line that fits the best the points.
    Outputs:
    --------
        -> The distance between the points and the lines. 
    """
    v = points - centre
    return np.linalg.norm(v - np.outer(v @ direction, direction), axis=1)

def is_collinear(points, tolerance):
    """
    Check if all points are aligned within a certain tollerance, if true, we can later merge these points into one electrode.

    Inputs:
    -------
        -> points: the point of two different labelled elcetrodes that could be one
        -> tolerance: a float number telling how much we allow a point to be far from the line (in voxels)
    Outputs:
    --------
        -> boolean: True if the points are within a certain tollerance of the line. 
    """
    if len(points) < 3: # Two points are always aligned
        return True
    # Else, calculate the best fit line then the distance between this line and the electrode line.

    centre, direction = best_fit_line(points)
    return distance_to_line(points, centre, direction).max() <= tolerance


def identify_electrodes(contacts):
    """
    Label the different electrodes with one integer value. 
    
    Inputs:
    -------
        -> electrodes: An array of shape (n, 3), with all the contacts found in electrode_mask
    Outputs:
    --------
        -> labelled electrodes: An array of shape (n, 4) with all the electrodes coordinates from contacts, with one additionnal 
                                column that tell the label of the electrode
    """
    print("Trying to label the electrodes...")
    distances = cdist(contacts, contacts)   # Get a matrix of dim n x n with all distances between all points

    n, coord = contacts.shape
    result = [[] for _ in range(n)]
    chain = np.arange(n)

    close = np.zeros_like(distances, dtype=bool)    #Array of closed contacts => they will belong to the same electrode

    for i in range(0, n): 
        for j in range(i+1, n):
            close[i, j] = distances[i][j] <= MAX_DISTANCE

    x, y = np.nonzero(close)
    sorted_distances = np.argsort(distances[x, y])
    sorted_x, sorted_y = x[sorted_distances], y[sorted_distances]
    for a, b in zip(sorted_x, sorted_y):
        if len(result[a]) == 2 or len(result[b]) == 2:         # a or b have already 2 neighbours
            continue
        if chain[a] == chain[b]:        # they are already connected
            continue
        if bend_the_electrode(neighbours=result, points=contacts, a=a, b=b) or bend_the_electrode(neighbours=result, points=contacts, a=b, b=a):
            # Do they bend the electrode? If yes, go to the next one
            continue

        result[a].append(b)
        result[b].append(a)
        chain[chain == chain[b]] = chain[a]

    # Up to here, we have chains only made of close enougth contacts (+- 20 chains). But other parameters needs to be taken into accounts: 
    #   -> are two or more chains on the same line? if yes they are likely the same electrode
    #   -> are two or more chains at a reasonable distance? if yes they are probably the same electrode but with a contact a little bit more spaced.
    while True:
        ids = np.unique(chain)
        best = None
        # comparing electrode A (indices are x) and electrode B (indices are y)
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                x_idx = chain == ids[x]     # positions of electrode A
                y_idx = chain == ids[y]     # positions of electrode B
                gap = distances[np.ix_(x_idx, y_idx)].min()         # Select the smallest distance from all the contacts that are in A or B
                if gap > MERGE_GAP:
                    continue
                if is_collinear(contacts[x_idx | y_idx], LINE_TOLLERANCE):
                    best = (gap, ids[x], ids[y])
        if best is None:
            break
        chain[chain == best[2]] = best[1]
    
    result = np.column_stack((contacts, chain))
    result[:, 3] = np.unique(result[:, 3], return_inverse=True)[1]
    print(f"{len(np.unique(chain))} electrodes labelled.")
    return result


if __name__ == '__main__':

    # %% Set paths and load CT

    sub = "sub-03"
    ct_path = f"data/{sub}_CT.nii.gz"

    os.makedirs("output", exist_ok=True)

    ct = load_nifti(ct_path)
    start_time = dt.now()
    print(f"You just launched the image processing of subject: {sub[-2:]}.")
    print("The estimated time is: a few minutes. You can go drink a coffee ;)")

    print("CT shape:", ct.shape)

    # %% Task A: preliminary segmentation
    print("")
    segmentation = make_segmentation(ct)

    task1_path = f"output/{sub}_task-1_segmentation.nii.gz"
    save_nifti(segmentation, task1_path, ct_path)
    
    # %% Task B: brain mask
    # To go faster, load the points from a previous working run with the following line:
    #  load_nifti(f"output/{sub}_task-2_brain-mask.nii.gz")

    print("")
    brain_mask = make_brain_mask(ct, segmentation)

    task2_path = f"output/{sub}_task-2_brain-mask.nii.gz"
    save_nifti(brain_mask, task2_path, ct_path)

    # %% Task C: coordinates of the electrode contacts
    print("")
    # TODO coordinates (task C)
    electrode_positions = electrode_mask(segmentation=segmentation, image=ct, brain_vol=brain_mask)
    print("")
    electrodes_with_labels = identify_electrodes(electrode_positions)
    task3_path = f"output/{sub}_task-3_coordinates.npy"
    np.save(task3_path, electrodes_with_labels)
    total_duration = dt.now() - start_time
    print("")
    print("All the process is done.")
    print(f"Total time: {str(total_duration).split('.')[0]} (including the time you observed the planar brain graph)")
    print("You will now see the interractive plots of all the different steps.")
    
    # %% Visualization function

    # The 3 first plots will only show the CT as the segmantion files are
    # currently all zeros. Complete the TODOs to see them on the plot.
    # The plots are not interactive in Jupyter Notebook.
    # Adjust the function arguments to control what is displayed.

    # Show soft-tissue mask
    interactive_plot( ct_path, segmentation_filepath=task1_path, shown_masks=[1])

    # Show bone and metal mask
    interactive_plot(ct_path, segmentation_filepath=task1_path, shown_masks=[2])

    # Show brain mask
    interactive_plot(ct_path, segmentation_filepath=task2_path)

    # Show contacts points
    interactive_plot_electrodes(ct_path, points_filepath=task3_path)

    
