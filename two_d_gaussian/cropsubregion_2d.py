import numpy as np
import taichi as ti
import taichi.math as tm
from scipy.stats import norm


def _ring_mask_kernel(size: int) -> np.ndarray:
    """
    Create a normalized *ring* kernel used to estimate background:
    - 1 outside a disk (ring region)
    - 0 inside the disk
    Then normalized to sum to 1.
    """
    if size % 2 == 0:
        raise ValueError(f"background_kernel_size must be odd, got {size}")
    r = size // 2
    yy, xx = np.ogrid[:size, :size]
    cx = cy = r
    # ring = outside a disk of radius r
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2 > r * r).astype(np.float32)
    s = float(ring.sum())
    if s <= 0:
        raise ValueError("Background kernel sum is zero; increase background_kernel_size.")
    return ring / s


def cropsubregion_statistic(
    imgs: np.ndarray,
    *,
    boxsz: int = 7,
    false_positive_rate: float = 1e-5,
    min_pixels: int = 5,
    max_pixels: int = 1000,
    min_distance: int = 3,
    max_emitters_per_frame: int = 200,
    background_kernel_size: int = 11,
    boundary_distance: int | None = None,
    taichi_arch: str = "gpu",
) -> dict:
    """
    Detect candidate emitters and crop subregions (2D SMLM).

    Parameters
    ----------
    imgs:
        Input image stack, shape (T, H, W). dtype can be uint16/float/etc.
    boxsz:
        Subregion size (pixels). Must be odd.
    false_positive_rate:
        Controls detection threshold via one-sided Gaussian quantile.
        threshold = norm.ppf(1 - false_positive_rate)
    min_pixels, max_pixels:
        Size constraint for connected components (clusters) on the thresholded mask.
    min_distance:
        Minimum allowed distance (pixels) between returned emitters in the same frame.
    max_emitters_per_frame:
        Upper bound on the number of emitters returned per frame.
    background_kernel_size:
        Odd size for ring kernel used to estimate background via convolution.
    boundary_distance:
        Extra boundary margin (pixels) beyond half-box. If None, uses half_box.
        Emitter centers must be at least boundary_distance from edges.
    taichi_arch:
        "gpu" or "cpu". NOTE: do NOT call ti.init repeatedly in production pipelines.
        Prefer initializing once in your main entrypoint.

    Returns
    -------
    dict with:
      - "subregions": (N, boxsz, boxsz) float32
      - "coordinates": (N, 2) int32   (row, col) = (y, x) in image index space
      - "frame_index": (N,) int32     frame index per subregion
    """
    # -------------------------
    # Validate inputs
    # -------------------------
    if imgs.ndim != 3:
        raise ValueError(f"imgs must have shape (T,H,W), got {imgs.shape}")
    num_frames, height, width = imgs.shape

    if boxsz % 2 == 0:
        raise ValueError(f"boxsz must be odd, got {boxsz}")
    half_box = boxsz // 2

    if boundary_distance is None:
        boundary_distance = half_box

    if boundary_distance < half_box:
        # You still can allow this, but it will force clamping and produce edge-biased crops.
        # Usually not desired for SMLM fitting.
        boundary_distance = half_box

    if not (0.0 < false_positive_rate < 1.0):
        raise ValueError("false_positive_rate must be in (0, 1).")
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError("Invalid cluster size bounds (min_pixels/max_pixels).")
    if max_emitters_per_frame <= 0:
        raise ValueError("max_emitters_per_frame must be positive.")
    if min_distance < 0:
        raise ValueError("min_distance must be >= 0.")

    # One-sided threshold (Gaussian approximation)
    z_thresh = float(norm.ppf(1.0 - false_positive_rate))

    # Build CPU-side masks/kernels
    valid_region = np.zeros((height, width), dtype=np.int32)
    valid_region[
        boundary_distance: height - boundary_distance,
        boundary_distance: width - boundary_distance,
    ] = 1

    bg_kernel = _ring_mask_kernel(background_kernel_size).astype(np.float32)
    ksz = bg_kernel.shape[0]
    kpad = ksz // 2

    # -------------------------
    # Taichi init (best practice: init once outside)
    # print(f"Initializing Taichi with arch={taichi_arch}...")
    ti.init(arch=ti.gpu if taichi_arch == "gpu" else ti.cpu)

    # ti.init(arch=ti.gpu)

    # -------------------------
    # Taichi fields
    # -------------------------
    imgs_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))
    valid_region_ti = ti.field(dtype=ti.i32, shape=(height, width))

    bg_kernel_ti = ti.field(dtype=ti.f32, shape=(ksz, ksz))
    bg_est_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))

    emitter_mask_ti = ti.field(dtype=ti.i32, shape=(num_frames, height, width))

    # Connected components
    labels_ti = ti.field(dtype=ti.i32, shape=(num_frames, height, width))
    parent_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))

    # Cluster properties
    cluster_sizes_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))
    cluster_max_ti = ti.field(dtype=ti.f32, shape=(num_frames, height * width))
    cluster_argmax_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, height * width))

    # Output (per frame, bounded)
    selected_xy_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, max_emitters_per_frame))
    selected_count_ti = ti.field(dtype=ti.i32, shape=(num_frames))
    crops_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))

    # Upload inputs
    imgs_ti.from_numpy(np.asarray(imgs, dtype=np.float32))
    valid_region_ti.from_numpy(valid_region)
    bg_kernel_ti.from_numpy(bg_kernel)

    # -------------------------
    # Kernels
    # -------------------------
    @ti.kernel
    def estimate_background():
        """
        Estimate background by convolving with a normalized ring kernel.
        Also clamp background <= raw intensity to avoid negative "signal".
        """
        for f, i, j in ti.ndrange(num_frames, height, width):
            s = 0.0
            for ki, kj in ti.ndrange(ksz, ksz):
                ii = tm.clamp(i + ki - kpad, 0, height - 1)
                jj = tm.clamp(j + kj - kpad, 0, width - 1)
                s += imgs_ti[f, ii, jj] * bg_kernel_ti[ki, kj]
            bg_est_ti[f, i, j] = tm.min(imgs_ti[f, i, j], s)

    @ti.kernel
    def threshold_emitters():
        """
        Z-score threshold:
          z = (I - bg) / sqrt(bg)
        """
        eps = 1e-6
        for f, i, j in ti.ndrange(num_frames, height, width):
            bg = bg_est_ti[f, i, j]
            z = (imgs_ti[f, i, j] - bg) / (tm.sqrt(bg) + eps)
            emitter_mask_ti[f, i, j] = 1 if (z > z_thresh and valid_region_ti[i, j] == 1) else 0

    @ti.func
    def uf_find(f: int, x: int) -> int:
        while parent_ti[f, x] != x:
            parent_ti[f, x] = parent_ti[f, parent_ti[f, x]]
            x = parent_ti[f, x]
        return x

    @ti.func
    def uf_union(f: int, a: int, b: int):
        ra = uf_find(f, a)
        rb = uf_find(f, b)
        if ra != rb:
            parent_ti[f, rb] = ra

    @ti.kernel
    def connected_components_4n():
        """
        Two-pass connected components (4-neighborhood) using Union-Find.
        Note: labeling order is deterministic due to scan order, but this is
        still a relatively heavy kernel for large frames.
        """
        for f in range(num_frames):
            # init parent table
            for idx in range(height * width):
                parent_ti[f, idx] = idx
            # clear labels
            for i, j in ti.ndrange(height, width):
                labels_ti[f, i, j] = 0

            label_counter = 1
            # First pass: provisional labels + unions
            for i, j in ti.ndrange(height, width):
                if emitter_mask_ti[f, i, j] == 1:
                    left = labels_ti[f, i, j - 1] if j > 0 else 0
                    up = labels_ti[f, i - 1, j] if i > 0 else 0

                    if left > 0 and up > 0:
                        m = tm.min(left, up)
                        labels_ti[f, i, j] = m
                        uf_union(f, left, up)
                    elif left > 0:
                        labels_ti[f, i, j] = left
                    elif up > 0:
                        labels_ti[f, i, j] = up
                    else:
                        labels_ti[f, i, j] = label_counter
                        label_counter += 1

            # Second pass: compress labels to roots
            for i, j in ti.ndrange(height, width):
                lab = labels_ti[f, i, j]
                if lab > 0:
                    labels_ti[f, i, j] = uf_find(f, lab)

    @ti.kernel
    def compute_cluster_stats():
        """
        For each cluster label:
          - count pixels
          - max intensity
          - argmax position (row, col)
        """
        for f, c in ti.ndrange(num_frames, height * width):
            cluster_sizes_ti[f, c] = 0
            cluster_max_ti[f, c] = -1e12
            cluster_argmax_ti[f, c] = ti.Vector([-1, -1])

        # pass 1: sizes and max value
        for f, i, j in ti.ndrange(num_frames, height, width):
            lab = labels_ti[f, i, j]
            if lab > 0:
                ti.atomic_add(cluster_sizes_ti[f, lab], 1)
                ti.atomic_max(cluster_max_ti[f, lab], imgs_ti[f, i, j])

        # pass 2: argmax (ties keep last encountered)
        for f, i, j in ti.ndrange(num_frames, height, width):
            lab = labels_ti[f, i, j]
            if lab > 0:
                if imgs_ti[f, i, j] == cluster_max_ti[f, lab]:
                    cluster_argmax_ti[f, lab] = ti.Vector([i, j])

    @ti.kernel
    def select_and_crop():
        """
        Select valid clusters, apply:
          - cluster size filter
          - min-distance (greedy in cluster-index order)
        Then crop boxsz x boxsz around each selected position.
        """
        for f in range(num_frames):
            count = 0

            # iterate all possible cluster ids
            for c in range(height * width):
                sz = cluster_sizes_ti[f, c]
                if sz >= min_pixels and sz <= max_pixels:
                    p = cluster_argmax_ti[f, c]
                    cy, cx = p[0], p[1]  # (row, col)

                    # reject invalid argmax
                    if cy < 0 or cx < 0:
                        continue

                    # min-distance check against already-selected points
                    ok = True
                    for k in range(count):
                        py, px = selected_xy_ti[f, k][0], selected_xy_ti[f, k][1]
                        d = tm.length(tm.vec2(cy - py, cx - px))
                        if d < min_distance:
                            ok = False
                            break

                    if ok:
                        if count < max_emitters_per_frame:
                            selected_xy_ti[f, count] = ti.Vector([cy, cx])

                            # crop (clamping shouldn’t trigger due to valid_region+boundary_distance,
                            # but keep it safe)
                            for ii, jj in ti.ndrange(boxsz, boxsz):
                                yy = tm.clamp(cy + ii - half_box, 0, height - 1)
                                xx = tm.clamp(cx + jj - half_box, 0, width - 1)
                                crops_ti[f, count, ii, jj] = imgs_ti[f, yy, xx]

                            count += 1

            selected_count_ti[f] = count

    # -------------------------
    # Run pipeline
    # -------------------------
    estimate_background()
    threshold_emitters()
    connected_components_4n()
    compute_cluster_stats()
    select_and_crop()

    # -------------------------
    # Pack outputs (flatten across frames)
    # -------------------------
    counts = selected_count_ti.to_numpy().astype(np.int32)
    total = int(counts.sum())

    subregions = np.empty((total, boxsz, boxsz), dtype=np.float32)
    coords = np.empty((total, 2), dtype=np.int32)
    frame_index = np.empty((total,), dtype=np.int32)

    # Pull Taichi fields once
    sel_xy = selected_xy_ti.to_numpy().astype(np.int32)                 # (T, maxK, 2)
    crops = crops_ti.to_numpy().astype(np.float32)                      # (T, maxK, boxsz, boxsz)

    out = 0
    for f in range(num_frames):
        k = int(counts[f])
        if k == 0:
            continue
        coords[out: out + k] = sel_xy[f, :k]
        subregions[out: out + k] = crops[f, :k]
        frame_index[out: out + k] = f
        out += k

    ti.reset()

    return {
        "subregions": subregions,
        "coordinates": coords,        # (row, col)
        "frame_index": frame_index,   # per-subregion frame
    }
