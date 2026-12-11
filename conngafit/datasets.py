import glob
import logging
import os
import re

import h5py
import numpy as np
import torch
from torchvision.transforms import Compose, Normalize, ToTensor

logger = logging.getLogger(__name__)

#### Finding VOF images ####
# Standard file naming used by VOF when writing each datacube (with its annotations)
#   <output>/i<inclination>/<galaxy>_i<inclination>_pa<position angle>_<snapshot>_image<outputSuffix>_fullSpectra.hdf5
VOF_IMAGE_NAME = "*_image{suffix}_fullSpectra.hdf5"
# The viewing angles and snapshot in a VOF filename, just before "_image"
VOF_VIEW = re.compile(r"_i(?P<inclination>[^_]+)_pa(?P<position_angle>[^_]+)_(?P<snapshot>\d+)_image")


def snapshot_range(snapshots, where):
    """(minSnap, maxSnap) from an integer snapshot number or an inclusive [minSnap, maxSnap] pair."""
    if isinstance(snapshots, int):
        return snapshots, snapshots
    if isinstance(snapshots, (list, tuple)) and len(snapshots) == 2 and all(isinstance(v, int) for v in snapshots):
        return snapshots[0], snapshots[1]
    raise ValueError(f"{where}: snapshots = {snapshots!r} should be a snapshot or [minSnap, maxSnap]")


def inclination_folders(inclinations, where):
    """The i<inclination>/ folders to search: all of them for "all" (or None), otherwise those listed (in degrees)."""
    if inclinations is None or inclinations == "all":
        return ["i*"]
    if (
        isinstance(inclinations, (list, tuple))
        and inclinations
        and all(isinstance(v, (int, float)) for v in inclinations)
    ):
        return [f"i{inclination:g}" for inclination in inclinations]  # :g writes 45 and 45.0 as "45"
    raise ValueError(f'{where}: inclinations = {inclinations!r} should be "all" or a list such as [30, 45]')


def find_vof_images(sources, inclinations="all", suffix=""):
    """Return the paths of every VOF datacube in each source directory's snapshot range, in source order.

    sources are the directory and snapshot ranges from the datasets file.
    inclinations = 'all' or a list of degrees. suffix adds a suffix to the image filename.
    """
    folders = inclination_folders(inclinations, "find_vof_images")
    filename = VOF_IMAGE_NAME.format(suffix=glob.escape(suffix))
    paths = []
    for data_dir, snapshots in sources.items():
        min_snap, max_snap = snapshot_range(snapshots, data_dir)
        if not os.path.isdir(data_dir):
            raise FileNotFoundError(f"No directory {data_dir}")
        found = []
        for folder in folders:
            # escape() so characters like [ ] in the directory name aren't read as wildcards
            for path in glob.glob(os.path.join(glob.escape(data_dir), folder, filename)):
                view = VOF_VIEW.search(os.path.basename(path))
                if view and min_snap <= int(view["snapshot"]) <= max_snap:
                    found.append(path)
        if not found:
            looked_for = os.path.join("{" + ",".join(folders) + "}", filename)
            raise FileNotFoundError(
                f"No VOF images for snapshots {min_snap}-{max_snap} in {data_dir} matching {looked_for}"
            )
        paths += sorted(found)
    return paths


def face_on_path(path):
    """Return the path of the face-on (inclination 0) VOF image for the same galaxy, snapshot, and suffix as path.

    Uses the same position angle if that file exists; otherwise any face-on position angle (okay for radial curves)
    """
    name = os.path.basename(path)
    view = VOF_VIEW.search(name)
    galaxy, rest = name[: view.start()], name[view.end() :]  # rest: VOF's outputSuffix and "_fullSpectra.hdf5"
    face_on_dir = os.path.join(os.path.dirname(os.path.dirname(path)), "i0")
    same_pa = os.path.join(face_on_dir, f"{galaxy}_i0_pa{view['position_angle']}_{view['snapshot']}_image{rest}")
    if os.path.isfile(same_pa):
        return same_pa
    any_pa = f"{glob.escape(galaxy)}_i0_pa*_{view['snapshot']}_image{glob.escape(rest)}"
    others = sorted(glob.glob(os.path.join(glob.escape(face_on_dir), any_pa)))
    if not others:
        raise FileNotFoundError(
            f"No face-on (i0) image for {name}; run VOF with inclination 0, or use radial_projection='sky'"
        )
    return others[0]


#### Labels ####
# Training targets, and the VOF annotation maps each is made from (multiplied together)
TARGETS = {
    "mass": ["mass_annotation"],
    "radial_velocity": ["radial_velocity_annotation"],
    "cylindrical_radial_velocity": ["cylindrical_radial_velocity_annotation"],
    "rotational_velocity": ["rotational_velocity_annotation"],
    "radial_momentum": ["mass_annotation", "radial_velocity_annotation"],
    "cylindrical_radial_momentum": ["mass_annotation", "cylindrical_radial_velocity_annotation"],
    "rotational_momentum": ["mass_annotation", "rotational_velocity_annotation"],
}
# target -> (plot label, plot units, how pixels are combined when binning plots)
TARGET_SETTINGS = {
    "mass": ("Mass", r"[M$_{\odot}$]", "sum"),
    "radial_velocity": ("Rad. Vel.", r"[km s$^{-1}$]", "mean"),
    "cylindrical_radial_velocity": ("Cyl. Rad. Vel.", r"[km s$^{-1}$]", "mean"),
    "rotational_velocity": ("Rot. Vel.", r"[km s$^{-1}$]", "mean"),
    "radial_momentum": ("Radial Momentum", r"[M$_{\odot}$ km s$^{-1}$]", "sum"),
    "cylindrical_radial_momentum": ("Cyl. Radial Momentum", r"[M$_{\odot}$ km s$^{-1}$]", "sum"),
    "rotational_momentum": ("Rot. Momentum", r"[M$_{\odot}$ km s$^{-1}$]", "sum"),
}
# Momentum targets, mass * velocity [Msun km/s]: summed in radial curves, not mass-weighted like velocities
MOMENTUM_TARGETS = {"radial_momentum", "cylindrical_radial_momentum", "rotational_momentum"}


def label_map(hf, target):
    """target's map from an open VOF file: Msun (mass), km/s (velocities), or Msun km/s (momenta) per pixel."""
    target_maps = TARGETS[target]
    if len(target_maps) > 1:
        # Multiply Mass and Velocities for Momenta
        label = np.multiply(hf[target_maps[0]][...], hf[target_maps[1]][...])
    else:
        label = hf[target_maps[0]][...]
    return label


def radial_profile(hf, target, n_bins, values=None):
    """Reduce an open VOF file's annotation maps to a radial curve of target, in n_bins equal-width rings.
    Velocities are the mass-weighted mean [km/s], zero in rings with no mass.

    values: a map of target to bin in place of the file's own annotation (e.g. a network's prediction),
    weighted by the file's mass.
    """
    mass = hf["mass_annotation"][()]
    ring = ring_index(mass.shape, hf.attrs["fov_kpc"], n_bins)
    inside = ring < n_bins  # pixels in the corners, beyond the image edge, are left out

    def ring_sum(values):
        return np.bincount(ring[inside], weights=values[inside], minlength=n_bins)

    ring_mass = ring_sum(mass)
    if target == "mass":
        return ring_mass if values is None else ring_sum(values)
    if target in MOMENTUM_TARGETS:
        momentum_map = mass * hf[TARGETS[target][-1]][()] if values is None else values
        return ring_sum(momentum_map)  # Msun km/s
    velocity_map = hf[TARGETS[target][-1]][()] if values is None else values
    momentum = ring_sum(mass * velocity_map)
    return np.divide(momentum, ring_mass, out=np.zeros(n_bins), where=ring_mass > 0)


def ring_index(shape, fov_kpc, n_bins):
    """Each pixel's ring in an image of shape (nY, nX) and fov_kpc across, split into n_bins equal-width rings by
    radius from the image center out to the image edge; pixels in the corners, beyond the edge, are n_bins or more."""
    y, x = np.indices(shape)
    radius = np.hypot(y - (shape[0] - 1) / 2, x - (shape[1] - 1) / 2) * fov_kpc / shape[1]
    edges = np.linspace(0, fov_kpc / 2, n_bins + 1)
    return np.digitize(radius, edges) - 1


def ring_radii(fov_kpc, n_bins):
    """Centers (kpc) of radial_profile's n_bins rings, for an image fov_kpc across."""
    edges = np.linspace(0, fov_kpc / 2, n_bins + 1)
    return (edges[:-1] + edges[1:]) / 2


# Augmentations, as (number of 90-degree rotations, left-right flip). VOF puts the galaxy's major
# axis along x; "major_axis" keeps it there, while "all" (every rotation/flip of a square image)
# also includes 90/270-degree rotations that put it along y.
AUGMENTATIONS = {
    None: [(0, False)],
    "major_axis": [(0, False), (2, False), (0, True), (2, True)],
    "all": [(k, flip) for k in range(4) for flip in (False, True)],
}


def augment_array(a, rotations, flip):
    """Rotate a's first two (y, x) axes by rotations*90 degrees, then optionally flip left-right."""
    a = np.rot90(a, rotations, axes=(0, 1))
    if flip:
        a = np.flip(a, axis=1)
    return np.ascontiguousarray(a)  # torch can't wrap the negative strides rot90/flip leave


def augmentation_suffix(rotations, flip):
    """Name suffix for an augmentation, e.g. "_r180_lr" (empty for the original)."""
    return (f"_r{90 * rotations}" if rotations else "") + ("_lr" if flip else "")


#### Image transform ####
INPUT_SCALINGS = ("linear", "asinh")  # The hyperparameters' input_scaling


class AsinhCompress:
    """x -> asinh(x / scale): linear for |x| << scale and logarithmic above it, so a datacube's brightest voxels (often
    hundreds of times the training set's standard deviation) don't dominate the network's input. Takes a tensor or an
    array."""

    def __init__(self, scale):
        self.scale = float(scale)

    def __call__(self, x):
        return torch.asinh(x / self.scale) if torch.is_tensor(x) else np.arcsinh(x / self.scale)


def image_transform(mean, stdv, asinh_scale=None):
    """The transform from a datacube as read to the network's input: to a tensor, then asinh(x / asinh_scale) if
    asinh_scale is given (input_scaling = "asinh"), then (x - mean) / stdv. mean and stdv are of the training cubes
    after the asinh."""
    compress = [] if asinh_scale is None else [AsinhCompress(asinh_scale)]
    return Compose([ToTensor(), *compress, Normalize(mean, stdv)])


#### Label scaling ####
LABEL_SCALINGS = ("none", "symmetric", "one-sided", "asinh")  # The hyperparameters' label_scaling


class LabelScaling:
    """Converts each target's labels between physical units and the scaled units the network trains on and predicts:
    scaled = (f(label) - offset) / scale, where f(label) = asinh(label / asinh_scale) with label_scaling = "asinh"
    and f(label) = label otherwise. offset, scale and asinh_scale (None without asinh) broadcast over a target's map
    or curve: (n_maps, 1, 1) for maps, (n_maps, 1) for radial curves."""

    def __init__(self, offset, scale, asinh_scale=None):
        self.offset, self.scale, self.asinh_scale = offset, scale, asinh_scale

    def to_scaled(self, label):
        """Physical labels -> scaled labels."""
        if self.asinh_scale is not None:
            label = np.arcsinh(label / self.asinh_scale)
        return (label - self.offset) / self.scale

    def to_physical(self, scaled):
        """Scaled labels (or predictions, or posterior samples) -> physical units."""
        label = scaled * self.scale + self.offset
        return label if self.asinh_scale is None else self.asinh_scale * np.sinh(label)

    def sigma_to_physical(self, scaled, sigma):
        """A 1-sigma in physical units, from a scaled prediction and its scaled 1-sigma: half the width of the interval
        [scaled - sigma, scaled + sigma] in physical units, so the interval keeps its coverage. That is sigma * scale
        for a linear scaling; with asinh the physical interval is asymmetric, wider on the side away from 0."""
        return (self.to_physical(scaled + sigma) - self.to_physical(scaled - sigma)) / 2


class CoNNGaFitImageDataset:
    """PyTorch-style dataset of training samples from VeryObservableFIRE's optically thin projection. Each sample is
    (datacube, label, weights, index): the weights are mass ** mass_weight_power per pixel (or ring), or all
    ones, and the index identifies the sample (e.g. its name in names) after the DataLoader shuffles the samples.

    sources: which VOF outputs to include, mapping each VOF output directory to its snapshots, e.g.
        {"/scratch/m12i/vof_outputs": (580, 600), "/scratch/m12f/vof_outputs": 600}
    targets: which annotations to learn, a list of TARGETS keys (e.g. ["mass", "rotational_momentum"]).
        Labels are returned as an (n_targets, nY, nX) array, one map per target in this order (or
        (n_targets, radial_bins), one radial curve per target)
    transform / target_transform: callables applied to the loaded image / label respectively
        (e.g. torchvision ToTensor/Normalize for the image, label scaling for the label).
    augment: None (default), "major_axis", or "all" (see AUGMENTATIONS):
        "major_axis" adds 3 (180-degree rotation, left-right flips);
        "all" adds 7 (90-degree rotations, left-right flips).
    radial_bins: if given, each target's label is a radial curve with this many rings (see radial_profile)
    radial_projection: where radial curves are measured. "face_on" (default) uses the same galaxy and
        snapshot's face-on (inclination 0) VOF image; "sky" uses
        each image's own annotations.
    inclinations: which inclinations to include, "all" (default) or a list in degrees such as
        [30, 45], for every source.
    suffix: VOF's outputSuffix in the filenames to load (default "": files without one), for every source.
    mass_weight_power: each sample's weights are its mass ** mass_weight_power (see mass_weights); 0 (the
        default) gives all ones. Weights are used for loss calculations.

    The names attribute holds a short name for each sample (its filename without extension, plus
    an augmentation suffix such as "_r180_lr"), in dataset order.
    """

    def __init__(
        self,
        sources,
        targets,
        transform=None,
        target_transform=None,
        augment=None,
        radial_bins=None,
        radial_projection="face_on",
        inclinations="all",
        suffix="",
        mass_weight_power=0,
    ):
        if not targets:
            raise ValueError("targets is empty; name at least one annotation")
        for target in targets:
            if target not in TARGETS:
                raise ValueError(f"Unknown target {target!r}; choose from {sorted(TARGETS)}")
        if augment not in AUGMENTATIONS:
            raise ValueError(f"Unknown augment {augment!r}; choose from {list(AUGMENTATIONS)}")
        if radial_projection not in ("face_on", "sky"):
            raise ValueError(f"radial_projection must be 'face_on' or 'sky', not {radial_projection!r}")
        self.targets = list(targets)
        self.transform = transform
        self.target_transform = target_transform
        self.radial_bins = radial_bins
        self.mass_weight_power = mass_weight_power

        self.img_paths = find_vof_images(sources, inclinations, suffix)
        # Each file gives one sample per augmentation, numbered file by file in the order of self.names. With n
        # augmentations, sample idx is file idx // n, rotated/flipped by augmentation idx % n, which divmod(idx, n) gives together
        self.augmentations = AUGMENTATIONS[augment]
        self.names = []
        for path in self.img_paths:
            filename = os.path.splitext(os.path.basename(path))[0]
            for rotations, flip in self.augmentations:
                self.names.append(filename + augmentation_suffix(rotations, flip))
        logger.info(
            "Found %d images in %d folders, %d samples with augmentation %s",
            len(self.img_paths),
            len(sources),
            len(self.names),
            augment,
        )

        # Ring masses per file, for mass_weights with radial curves.
        self.ring_masses = {}

        if radial_bins is not None:
            # Where each image's radial curve comes from; check every face-on file exists up front
            if radial_projection == "face_on":
                self.curve_paths = [face_on_path(path) for path in self.img_paths]
            else:
                self.curve_paths = self.img_paths
            self.curves = {}  # curve per file, computed on first use (rotations/flips don't change it)

    def __len__(self):
        return len(self.names)

    def _label(self, hf, file_idx):
        """file_idx's label before augmentation: each target's 2-d map read from the open file hf, or its radial
        curve, stacked along the first axis."""
        if self.radial_bins is None:
            return np.stack([label_map(hf, target) for target in self.targets])
        if file_idx not in self.curves:
            with h5py.File(self.curve_paths[file_idx], "r") as hf_curve:
                # Calculate Radial Curves if not already done
                curves = [radial_profile(hf_curve, target, self.radial_bins) for target in self.targets]
                self.curves[file_idx] = np.stack(curves)
        return self.curves[file_idx]

    def image(self, file_idx):
        """The datacube of image file_idx before augmentation and transform (e.g. to compute image normalization)."""
        with h5py.File(self.img_paths[file_idx], "r") as hf:
            return np.array(hf["spectra"]).astype("float")

    def label(self, file_idx):
        """The (n_targets, nY, nX) or (n_targets, radial_bins) label of image file_idx before augmentation and
        target_transform (e.g. to compute label scaling)."""
        with h5py.File(self.img_paths[file_idx], "r") as hf:
            return self._label(hf, file_idx).astype("float")

    def mass_weights(self, idx, power, hf):
        """Sample idx's loss weights, mass ** power per pixel (or ring) normalized to a mean of 1 per image, shaped
        (1, nY, nX) (or (1, radial_bins)) to multiply every target's map (or curve).

        hf: sample idx's image h5py.File to read its mass map from.
        """
        file_idx, aug_idx = divmod(idx, len(self.augmentations))  # Sample idx's file and augmentation (see __init__)
        if self.radial_bins is None:
            mass = hf["mass_annotation"][()]
            weights = augment_array(mass**power, *self.augmentations[aug_idx])  # Rotated/flipped like the label
        else:
            if file_idx not in self.ring_masses:  # The mass in each ring, from the file the curve is measured on
                with h5py.File(self.curve_paths[file_idx], "r") as curve_file:
                    self.ring_masses[file_idx] = radial_profile(curve_file, "mass", self.radial_bins)
            weights = self.ring_masses[file_idx] ** power
        weights = weights[None].astype("float")
        # Mean 1, so every image counts equally however massive; an image with no mass is weighted uniformly
        return weights / weights.mean() if weights.mean() > 0 else np.ones_like(weights)

    def radii(self, idx):
        """Ring centers (kpc) of sample idx's radial curve, from the field of view of the image it was measured on."""
        file_idx = idx // len(self.augmentations)  # The file sample idx comes from (see __init__)
        with h5py.File(self.curve_paths[file_idx], "r") as hf:
            return ring_radii(hf.attrs["fov_kpc"], self.radial_bins)

    def __getitem__(self, idx):
        file_idx, aug_idx = divmod(idx, len(self.augmentations))  # Sample idx's file and augmentation (see __init__)
        rotations, flip = self.augmentations[aug_idx]
        path = self.img_paths[file_idx]
        with h5py.File(path, "r") as hf:
            image = np.array(hf["spectra"]).astype("float")
            label = self._label(hf, file_idx)
            # Read while the file is open; computed before the label is augmented, as mass_weights augments them itself
            weights = self.mass_weights(idx, self.mass_weight_power, hf) if self.mass_weight_power > 0 else None
        if rotations % 2 and image.shape[0] != image.shape[1]:
            raise ValueError(
                f"{path}: 90-degree rotations need a square image, not {image.shape[:2]}; use augment='major_axis'"
            )
        image = augment_array(image, rotations, flip)
        if self.radial_bins is None:
            # The annotations are projected onto the same pixels as the datacube's two sky axes
            if label.shape[1:] != image.shape[:2]:
                raise ValueError(f"{path}: {self.targets} maps are {label.shape[1:]}, but the image is {image.shape}")
            label = np.stack([augment_array(target_map, rotations, flip) for target_map in label])
        label = label.astype("float")

        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        if weights is None:
            weights = np.ones_like(label)
        return image, label, weights, idx


class CoNNGaFitImageInferenceDataset:
    """PyTorch-style dataset of datacubes to run a trained network on, with no labels.

    paths: the hdf5 files to load, each holding a 'spectra' datacube (y, x, velocity channel) -
        VOF's *_fullSpectra.hdf5 outputs, or real observations converted with fits_to_conngafit.py.
    transform: callable applied to each loaded datacube (e.g. torchvision ToTensor/Normalize).

    The names attribute holds each datacube's filename without extension, in dataset order.
    """

    def __init__(self, paths, transform=None):
        self.img_paths = list(paths)
        missing = [path for path in self.img_paths if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(f"No datacube file(s): {missing}")
        self.transform = transform
        self.names = [os.path.splitext(os.path.basename(path))[0] for path in self.img_paths]

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        with h5py.File(self.img_paths[idx], "r") as hf:
            image = np.array(hf["spectra"]).astype("float")
        if self.transform:
            image = self.transform(image)
        return image
