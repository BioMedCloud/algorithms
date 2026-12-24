# import the crop function realted libraries
import numpy as np
import taichi as ti
import taichi.math as tm
from scipy.stats import norm
from utilities.biplane_registration import biplane_registration
import cv2

'''define auxiliary functions'''
def generate_circular_mask(size, radius):
    center = size // 2
    y, x = np.ogrid[:size, :size]
    mask = (x - center) ** 2 + (y - center) ** 2 > radius ** 2
    return mask.astype(int)

'''define the crop subregion functions'''
def cropsubregion_statistic(imgs,     # Input image, first axis is frame index
                  camera_gain_map = None,
                  camera_var_map = None,
                  boxsz = 7,    # Size of the subregion cropping
                  false_positive_rate = 1e-5,    # False positive rate for identifying emitters compared to background
                  min_pixels = 5, # Minimum cluster size to qualify as an emitter
                  max_pixels = 1000, # Maximum cluster size to qualify as an emitter
                  min_distance = 3, # Minimum distance between emitters
                  max_emitters_per_frame=200, # Maximum number of coordinates to return
                  background_estimation_mask_size = 11, # Radius of the mask for estimating background
                  boundary_distance = 10    # Distance from the image boundary to consider valid emitters
                  ):
    ti.init(arch=ti.gpu)  # Initialize the Taichi environment

    num_frames, height, width = imgs.shape  # Get the dimensions of the image

    threshold = norm.ppf(1 - false_positive_rate)  # One-sided threshold

    if camera_gain_map is None:
        camera_gain_map = np.ones((height, width)        )
    if camera_var_map is None:
        camera_var_map = np.zeros((height, width))   

    # Generate the valida region mask in numpy
    valid_region_mask = np.zeros((height, width), dtype=np.int32)
    valid_region_mask[boxsz:height-boxsz, boxsz:width-boxsz] = 1
    

    # Generate the background estimate mask in numpy   
    radius = background_estimation_mask_size//2
    background_estimate_mask = generate_circular_mask(background_estimation_mask_size, radius)
    background_estimate_mask = background_estimate_mask/np.sum(background_estimate_mask)

    kernel_size = background_estimate_mask.shape[0]
    padding = kernel_size // 2

    # Taichi Fields
    imgs_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Input images
    camera_gain_map_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera gain map
    camera_var_map_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera gain map

    valid_region_mask_ti = ti.field(dtype=ti.i32, shape=(height, width))  # Mask for valid regions. This maks has one in the middle while zeros on the edges.
    background_estimate_mask_ti = ti.field(dtype=ti.f32, shape=(kernel_size, kernel_size))  # Kernel for background estimation
    background_estimate_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Output after convolution

    # copy numpy arrays to taichi fields
    imgs_ti.from_numpy(imgs)
    camera_gain_map_ti.from_numpy(camera_gain_map)
    camera_var_map_ti.from_numpy(camera_var_map)
    valid_region_mask_ti.from_numpy(valid_region_mask)  # Copy the valid region mask to Taichi field
    background_estimate_mask_ti.from_numpy(background_estimate_mask)    

    # Define the Taichi kernel for background estimation
    @ti.kernel
    def background_estimation():
        for frame in range(num_frames):  # Parallelize over frames
            for i, j in ti.ndrange(height, width):
                sum_val = 0.0
                for ki, kj in ti.ndrange(kernel_size, kernel_size):
                    # Compute corresponding image coordinates
                    x = tm.clamp(i + ki - padding, 0, height - 1)
                    y = tm.clamp(j + kj - padding, 0, width - 1)
                    
                    # Apply convolution
                    sum_val += imgs_ti[frame, x, y] * background_estimate_mask_ti[ki, kj]
                
                # Store the result
                background_estimate_ti[frame, i, j] = tm.min(imgs_ti[frame, i, j], sum_val)



    # define the taichi fields
    emitters_mask_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Output after thresholding
    

    @ti.kernel
    def thresholding():
        for frame in range(num_frames):
            for i, j in ti.ndrange(height, width):
                Z_score = (imgs_ti[frame, i, j] - background_estimate_ti[frame, i, j]) / (tm.sqrt(background_estimate_ti[frame, i, j]) + 1e-6)
                emitters_mask_ti[frame, i, j] = 1.0 if (Z_score > threshold and valid_region_mask_ti[i, j] > 0) else 0.0



    # Define Taichi Fields
    labeled_clusters_ti = ti.field(dtype=ti.i32, shape=(num_frames, height, width))  # Label field
    label_equiv_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))  # Union-Find parent mapping

    @ti.func
    def find_root(frame: int, label: int) -> int:
        """Find root label using Union-Find with path compression."""
        while label_equiv_ti[frame, label] != label:
            label_equiv_ti[frame, label] = label_equiv_ti[frame, label_equiv_ti[frame, label]]  # Path compression
            label = label_equiv_ti[frame, label]
        return label

    @ti.func
    def union_labels(frame: int, label1: int, label2: int):
        """Merge two labels using Union-Find."""
        root1 = find_root(frame, label1)
        root2 = find_root(frame, label2)
        if root1 != root2:
            label_equiv_ti[frame, root2] = root1  # Merge smaller into larger

    @ti.kernel
    def label_components():
        """Connected Component Labeling using Two-Pass Method with Union-Find."""
        for frame in range(num_frames):  # Parallel across frames
            label_counter = 1  # Start labels from 1

            # Initialize equivalence table (Each label points to itself initially)
            for i in range(height * width):
                label_equiv_ti[frame, i] = i

            # First Pass: Assign Labels & Track Equivalences
            for i, j in ti.ndrange(height, width):
                if emitters_mask_ti[frame, i, j] == 1:
                    left_label = labeled_clusters_ti[frame, i, j - 1] if j > 0 else 0
                    top_label = labeled_clusters_ti[frame, i - 1, j] if i > 0 else 0

                    if left_label > 0 and top_label > 0:
                        merged_label = min(left_label, top_label)
                        labeled_clusters_ti[frame, i, j] = merged_label
                        union_labels(frame, left_label, top_label)  # Merge labels
                    elif left_label > 0:
                        labeled_clusters_ti[frame, i, j] = left_label
                    elif top_label > 0:
                        labeled_clusters_ti[frame, i, j] = top_label
                    else:
                        labeled_clusters_ti[frame, i, j] = label_counter
                        label_counter += 1

            # Second Pass: Resolve Labels (Union-Find Path Compression)
            for i, j in ti.ndrange(height, width):
                label = labeled_clusters_ti[frame, i, j]
                if label > 0:
                    labeled_clusters_ti[frame, i, j] = find_root(frame, label)
                    


    # Fields to store results
    cluster_sizes_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))  # Cluster size counter
    max_intensity_ti = ti.field(dtype=ti.f32, shape=(num_frames, height * width))  # Max intensity per cluster
    max_positions_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, height * width))  # Max pixel (x, y) per cluster


    @ti.kernel
    def compute_cluster_properties():
        # Step 1: Initialize arrays
        for frame, cluster in ti.ndrange(num_frames, height * width):
            cluster_sizes_ti[frame, cluster] = 0  # Reset counts
            max_intensity_ti[frame, cluster] = -1e6  # Initialize with very small values

        # Step 2: Compute cluster sizes and max intensity positions
        for frame, i, j in ti.ndrange(num_frames, height, width):
            label = labeled_clusters_ti[frame, i, j]  # Cluster label
            if label > 0:  # Only process valid clusters
                label_idx = int(label)  # Convert label to integer index

                # Update cluster size count
                ti.atomic_add(cluster_sizes_ti[frame, label_idx], 1)
                
                # Atomically update max intensity
                ti.atomic_max(max_intensity_ti[frame, label_idx], imgs_ti[frame, i, j])
        
        # Step 3: Second Pass to find the exact max intensity position
        for frame, i, j in ti.ndrange(num_frames, height, width):
            label = labeled_clusters_ti[frame, i, j]  # Cluster label
            if label > 0:  # Only process valid clusters
                label_idx = int(label)  # Convert label to integer index
                pixel_value = imgs_ti[frame, i, j]

                # If this pixel matches the max intensity, store its position
                if pixel_value == max_intensity_ti[frame, label_idx]:
                    max_positions_ti[frame, label_idx] = ti.Vector([i, j])    
                    

    half_boxsz = boxsz // 2

    # Output storage for cropped regions
    cropped_subregions_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_gain_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_var_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_frame_index_ti = ti.field(dtype=ti.i32, shape=(num_frames, max_emitters_per_frame))
    valid_emitters_count_ti = ti.field(dtype=ti.i32, shape=(num_frames))  # Number of valid emitters per frame
    selected_emitters_coordinates_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, max_emitters_per_frame)) # Selected emitters

    @ti.kernel
    def crop_subregions():
        """Parallel kernel to detect valid emitters, filter by min_distance, and crop subregions."""
        for frame in range(num_frames):  # Parallel over frames
            valid_emitter_idx = 0  # Counter for valid emitters in this frame
            
            # Step 1: Identify valid emitters based on cluster size
            for cluster in range(height * width):  # Check all clusters
                if min_pixels <= cluster_sizes_ti[frame, cluster] <= max_pixels:  # Valid emitter
                    emitter_x, emitter_y = max_positions_ti[frame, cluster]  # Extract emitter position
                    
                    # **Apply minimum distance within image boundary filter**
                    is_valid = True
                    if emitter_x < boundary_distance or emitter_x >= (height - boundary_distance):
                        is_valid = False
                    if emitter_y < boundary_distance or emitter_y >= (width - boundary_distance):
                        is_valid = False

                    for k in range(valid_emitter_idx):  # Compare with already selected emitters
                        prev_x, prev_y = selected_emitters_coordinates_ti[frame, k]
                        dist = tm.sqrt((emitter_x - prev_x) ** 2 + (emitter_y - prev_y) ** 2)
                        if dist < min_distance:
                            is_valid = False
                            break  # Reject if too close
                    
                    if is_valid:  # If emitter passes min_distance filter, store it
                        valid_index = ti.atomic_add(valid_emitter_idx, 1)

                        # Store the selected emitter
                        selected_emitters_coordinates_ti[frame, valid_index] = ti.Vector([emitter_x, emitter_y])  # Store for future comparison

                        cropped_subregions_frame_index_ti[frame, valid_index] = frame
                        # Step 2: Crop subregion around emitter
                        for i, j in ti.ndrange(boxsz, boxsz):
                            x = emitter_x + i - half_boxsz
                            y = emitter_y + j - half_boxsz

                            # Clamp to prevent out-of-bounds access
                            x = tm.clamp(x, 0, height - 1)
                            y = tm.clamp(y, 0, width - 1)

                            # Store cropped region
                            cropped_subregions_ti[frame, valid_index, i, j] = imgs_ti[frame, x, y]      ## Store the cropped region in y, x order
                            cropped_subregions_gain_ti[frame, valid_index, i, j] = camera_gain_map_ti[x, y]
                            cropped_subregions_var_ti[frame, valid_index, i, j] = camera_var_map_ti[x, y]
            # Store the number of valid emitters for this frame
            valid_emitters_count_ti[frame] = valid_emitter_idx

    '''run all processes'''
    background_estimation()
    thresholding()
    label_components()
    compute_cluster_properties()
    crop_subregions()

    '''store the final results'''
    valid_emitters_count = valid_emitters_count_ti.to_numpy()
    total_counts = sum(valid_emitters_count)
    # define tensors to store final coordinates and cropped regions
    final_coords_field = ti.Vector.field(2, dtype=ti.i32, shape=(total_counts))
    final_cropped_regions_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_gain_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_var_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_frame_index_field = ti.field(dtype=ti.i32, shape=(total_counts))
    total_subregion_counts = ti.field(dtype=ti.i32, shape=())

    @ti.kernel
    def store_final_results():
        """Store final coordinates and cropped subregions into global tensors."""
        global_index = 0  # Counter for storing in final tensors
        
        for frame in range(num_frames):  # Loop over frames in parallel
            for e in range(valid_emitters_count_ti[frame]):  # Loop over valid emitters
                # Compute the final index (atomic to prevent race conditions)
                idx = ti.atomic_add(total_subregion_counts[None], 1)

                # Store coordinates
                final_coords_field[idx] = selected_emitters_coordinates_ti[frame, e]
                final_cropped_regions_frame_index_field[idx] = cropped_subregions_frame_index_ti[frame, e]
                # Store cropped subregion
                for dx, dy in ti.ndrange(boxsz, boxsz):
                    final_cropped_regions_field[idx, dx, dy] = cropped_subregions_ti[frame, e, dx, dy]
                    final_cropped_regions_gain_field[idx, dx, dy] = cropped_subregions_gain_ti[frame, e, dx, dy]
                    final_cropped_regions_var_field[idx, dx, dy] = cropped_subregions_var_ti[frame, e, dx, dy]

    store_final_results()

    result = {'subregions': final_cropped_regions_field.to_numpy(),     
    'gain': final_cropped_regions_gain_field.to_numpy(),
    'var': final_cropped_regions_var_field.to_numpy(),
    'coordinates': final_coords_field.to_numpy(), 
    'frame_index': final_cropped_regions_frame_index_field.to_numpy()}

    ti.reset()

    return result

def cropsubregion_statistic_biplane(images_p1,     # Input image, first axis is frame index
                  images_p2,     # Input image, first axis is frame index
                  warp_matrix_cv,     # affine transformation matrix between images_p1 and images_p2 from cv2.getAffineTransform
                  camera_gain_map_p1 = None,
                  camera_var_map_p1 = None,
                  camera_gain_map_p2 = None,
                  camera_var_map_p2 = None,
                  boxsz = 15,    # Size of the subregion cropping
                  estimated_PSF_size = 9,   # Size of the PSF
                  false_positive_rate = 1e-10,    # False positive rate for identifying emitters compared to background
                  min_pixels = 3, # Minimum cluster size to qualify as an emitter
                  max_pixels = 1000, # Maximum cluster size to qualify as an emitter
                  min_distance = 8, # Minimum distance between emitters
                  max_emitters_per_frame=200, # Maximum number of coordinates to return
                  background_estimation_mask_size = 11 # Radius of the mask for estimating background
                  ):
    ti.init(arch=ti.gpu)  # Initialize the Taichi environment

    num_frames, height, width = images_p1.shape  # Get the dimensions of the image    
    images_p1_transformed, images_p2 = biplane_registration(images_p1, images_p2, warp_matrix_cv)   # biplane registration

    threshold = norm.ppf(1 - false_positive_rate)  # One-sided threshold
    
    if camera_gain_map_p1 is None:
        camera_gain_map_p1 = np.ones((height, width)        )
    if camera_var_map_p1 is None:
        camera_var_map_p1 = np.zeros((height, width))
    if camera_gain_map_p2 is None:
        camera_gain_map_p2 = np.ones((height, width))
    if camera_var_map_p2 is None:
        camera_var_map_p2 = np.zeros((height, width))

    # Generate the background estimate mask in numpy
    radius = background_estimation_mask_size//2
    background_estimate_mask = generate_circular_mask(background_estimation_mask_size, radius)
    background_estimate_mask = background_estimate_mask/np.sum(background_estimate_mask)

    kernel_size = background_estimate_mask.shape[0]
    padding = kernel_size // 2   

    # Taichi Fields
    images_p1_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Input images
    images_p2_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Input images
    images_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Combined images
    camera_gain_map_p1_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera gain map
    camera_var_map_p1_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera variance map
    camera_gain_map_p2_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera gain map
    camera_var_map_p2_ti = ti.field(dtype=ti.f32, shape=(height, width))  # Camera variance map
    background_estimate_mask_ti = ti.field(dtype=ti.f32, shape=(kernel_size, kernel_size))  # Kernel for background estimation
    background_estimate_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Output after convolution

    # copy numpy arrays to taichi fields
    images_p1_ti.from_numpy(images_p1)
    images_p2_ti.from_numpy(images_p2)
    images_ti.from_numpy(images_p1_transformed + images_p2)
    background_estimate_mask_ti.from_numpy(background_estimate_mask)

    # copy camera gain and variance maps to taichi fields
    camera_gain_map_p1_ti.from_numpy(camera_gain_map_p1)
    camera_var_map_p1_ti.from_numpy(camera_var_map_p1)
    camera_gain_map_p2_ti.from_numpy(camera_gain_map_p2)
    camera_var_map_p2_ti.from_numpy(camera_var_map_p2)
    # Define the Taichi kernel for background estimation
    @ti.kernel
    def background_estimation():
        for frame in range(num_frames):  # Parallelize over frames
            for i, j in ti.ndrange(height, width):
                sum_val = 0.0
                for ki, kj in ti.ndrange(kernel_size, kernel_size):
                    # Compute corresponding image coordinates
                    x = tm.clamp(i + ki - padding, 0, height - 1)
                    y = tm.clamp(j + kj - padding, 0, width - 1)
                    
                    # Apply convolution
                    sum_val += images_ti[frame, x, y] * background_estimate_mask_ti[ki, kj]
                
                # Store the result
                background_estimate_ti[frame, i, j] = tm.min(images_ti[frame, i, j], sum_val)



    # define the taichi fields
    emitters_mask_ti = ti.field(dtype=ti.f32, shape=(num_frames, height, width))  # Output after thresholding
    

    @ti.kernel
    def thresholding():
        for frame in range(num_frames):
            for i, j in ti.ndrange(height, width):
                Z_score = (images_ti[frame, i, j] - background_estimate_ti[frame, i, j]) / (tm.sqrt(background_estimate_ti[frame, i, j]) + 1e-6)
                emitters_mask_ti[frame, i, j] = 1.0 if Z_score > threshold else 0.0

    # Define Taichi Fields
    labeled_clusters_ti = ti.field(dtype=ti.i32, shape=(num_frames, height, width))  # Label field
    label_equiv_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))  # Union-Find parent mapping

    @ti.func
    def find_root(frame: int, label: int) -> int:
        """Find root label using Union-Find with path compression."""
        while label_equiv_ti[frame, label] != label:
            label_equiv_ti[frame, label] = label_equiv_ti[frame, label_equiv_ti[frame, label]]  # Path compression
            label = label_equiv_ti[frame, label]
        return label

    @ti.func
    def union_labels(frame: int, label1: int, label2: int):
        """Merge two labels using Union-Find."""
        root1 = find_root(frame, label1)
        root2 = find_root(frame, label2)
        if root1 != root2:
            label_equiv_ti[frame, root2] = root1  # Merge smaller into larger

    @ti.kernel
    def label_components():
        """Connected Component Labeling using Two-Pass Method with Union-Find."""
        for frame in range(num_frames):  # Parallel across frames
            label_counter = 1  # Start labels from 1

            # Initialize equivalence table (Each label points to itself initially)
            for i in range(height * width):
                label_equiv_ti[frame, i] = i

            # First Pass: Assign Labels & Track Equivalences
            for i, j in ti.ndrange(height, width):
                if emitters_mask_ti[frame, i, j] == 1:
                    left_label = labeled_clusters_ti[frame, i, j - 1] if j > 0 else 0
                    top_label = labeled_clusters_ti[frame, i - 1, j] if i > 0 else 0

                    if left_label > 0 and top_label > 0:
                        merged_label = min(left_label, top_label)
                        labeled_clusters_ti[frame, i, j] = merged_label
                        union_labels(frame, left_label, top_label)  # Merge labels
                    elif left_label > 0:
                        labeled_clusters_ti[frame, i, j] = left_label
                    elif top_label > 0:
                        labeled_clusters_ti[frame, i, j] = top_label
                    else:
                        labeled_clusters_ti[frame, i, j] = label_counter
                        label_counter += 1

            # Second Pass: Resolve Labels (Union-Find Path Compression)
            for i, j in ti.ndrange(height, width):
                label = labeled_clusters_ti[frame, i, j]
                if label > 0:
                    labeled_clusters_ti[frame, i, j] = find_root(frame, label)
                    

    # Fields to store results
    cluster_sizes_ti = ti.field(dtype=ti.i32, shape=(num_frames, height * width))  # Cluster size counter
    max_intensity_ti = ti.field(dtype=ti.f32, shape=(num_frames, height * width))  # Max intensity per cluster
    max_positions_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, height * width))  # Max pixel (x, y) per cluster


    @ti.kernel
    def compute_cluster_properties():
        # Step 1: Initialize arrays
        for frame, cluster in ti.ndrange(num_frames, height * width):
            cluster_sizes_ti[frame, cluster] = 0  # Reset counts
            max_intensity_ti[frame, cluster] = -1e6  # Initialize with very small values

        # Step 2: Compute cluster sizes and max intensity positions
        for frame, i, j in ti.ndrange(num_frames, height, width):
            label = labeled_clusters_ti[frame, i, j]  # Cluster label
            if label > 0:  # Only process valid clusters
                label_idx = int(label)  # Convert label to integer index

                # Update cluster size count
                ti.atomic_add(cluster_sizes_ti[frame, label_idx], 1)
                
                # Atomically update max intensity
                ti.atomic_max(max_intensity_ti[frame, label_idx], images_ti[frame, i, j])
        
        # Step 3: Second Pass to find the exact max intensity position
        for frame, i, j in ti.ndrange(num_frames, height, width):
            label = labeled_clusters_ti[frame, i, j]  # Cluster label
            if label > 0:  # Only process valid clusters
                label_idx = int(label)  # Convert label to integer index
                pixel_value = images_ti[frame, i, j]

                # If this pixel matches the max intensity, store its position
                if pixel_value == max_intensity_ti[frame, label_idx]:
                    max_positions_ti[frame, label_idx] = ti.Vector([i, j])    
                    

    half_boxsz = boxsz // 2
    half_psf_size = estimated_PSF_size // 2

    # Output emitters coordinates
    valid_emitters_count_ti = ti.field(dtype=ti.i32, shape=(num_frames))  # Number of valid emitters per frame
    selected_emitters_coordinates_ti = ti.Vector.field(2, dtype=ti.i32, shape=(num_frames, max_emitters_per_frame)) # Selected emitters

    @ti.kernel
    def detect_valid_emitters():
        """Parallel kernel to detect valid emitters, filter by min_distance, and crop subregions."""
        for frame in range(num_frames):  # Parallel over frames
            valid_emitter_index = 0  # Counter for valid emitters in this frame
            
            # Step 1: Identify valid emitters based on cluster size
            for cluster in range(height * width):  # Check all clusters
                if min_pixels <= cluster_sizes_ti[frame, cluster] <= max_pixels:  # Valid emitter
                    emitter_x, emitter_y = max_positions_ti[frame, cluster]  # Extract emitter position
                    is_valid = True
                    # **Apply PSF filter** if the center part of the subregion takes 80% of the total intensity, then it is a valid emitter
                    center_intensity = 0.0
                    total_intensity = 0.0

                    # Calculate total intensity in the box region
                    for i in range(-half_boxsz, half_boxsz + 1):
                        for j in range(-half_boxsz, half_boxsz + 1):
                            x = tm.clamp(emitter_x + i, 0, height - 1)
                            y = tm.clamp(emitter_y + j, 0, width - 1)
                            total_intensity += images_ti[frame, x, y] - background_estimate_ti[frame, x, y]
                            
                            # If within PSF center region, add to center intensity
                            if (i*i + j*j) <= half_psf_size * half_psf_size:  # Circular region  
                                center_intensity += images_ti[frame, x, y] - background_estimate_ti[frame, x, y]

                    if total_intensity > 0 and center_intensity/total_intensity < 0.7:
                        is_valid = False
                        
                    # **Apply minimum distance filter**
                    
                    for k in range(valid_emitter_index):  # Compare with already selected emitters
                        prev_x, prev_y = selected_emitters_coordinates_ti[frame, k]
                        # dist = tm.sqrt((emitter_x - prev_x) ** 2 + (emitter_y - prev_y) ** 2)
                        dist = tm.length(tm.vec2(emitter_x - prev_x, emitter_y - prev_y))
                        if dist < min_distance:
                            is_valid = False
                            break  # Reject if too close
                    
                    # **Apply zero pixel filter**
                    for i, j in ti.ndrange(boxsz, boxsz):
                        x = emitter_x + i - half_boxsz
                        y = emitter_y + j - half_boxsz
                        x = tm.clamp(x, 0, height - 1)
                        y = tm.clamp(y, 0, width - 1)
                        if images_p1_ti[frame, x, y] == 0:
                            is_valid = False
                    
                    if is_valid:  # If emitter passes min_distance filter, store it
                        valid_index = ti.atomic_add(valid_emitter_index, 1)
                        # Store the selected emitter
                        selected_emitters_coordinates_ti[frame, valid_index] = ti.Vector([emitter_x, emitter_y])  # Store for future comparison
            
            # Store the number of valid emitters for this frame
            valid_emitters_count_ti[frame] = valid_emitter_index

    warp_matrix_inv_ti = ti.Matrix.field(2, 3, dtype=ti.f32, shape=())
    # Invert the warp matrix (p2 coordinates→p1 coordinates)  
    warp_matrix_inv_ti[None] = ti.Matrix(cv2.invertAffineTransform(warp_matrix_cv))
    subpixel_offset = ti.Vector.field(2, dtype=ti.f32, shape=(num_frames, max_emitters_per_frame))

    # Output storage for cropped regions
    cropped_subregions_p1_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_p2_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_gain_p1_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_gain_p2_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_var_p1_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_var_p2_ti = ti.field(dtype=ti.f32, shape=(num_frames, max_emitters_per_frame, boxsz, boxsz))
    cropped_subregions_frame_index_ti = ti.field(dtype=ti.i32, shape=(num_frames, max_emitters_per_frame))

    #TODO: out the frame index to the cropped subregion

    @ti.kernel
    def crop_subregion():
        """Parallel kernel to crop subregions."""
        for frame in range(num_frames):  # Parallel over frames
            valid_emitter_idx = 0  # Counter for valid emitters in this frame
            num_coordinates = valid_emitters_count_ti[frame]

            for index in range(num_coordinates):
                # Get original point
                point_on_plane2 = selected_emitters_coordinates_ti[frame, index]      # coordinates from fixed plane 2
                # convert to OpenCV (x, y)
                pt_cv = ti.Vector([point_on_plane2[1], point_on_plane2[0], 1])
                # Apply transformation using matrix multiplication
                pt1_cv = warp_matrix_inv_ti[None] @ pt_cv
                # convert back to (y, x) in taichi
                point_on_plane1 = ti.Vector([pt1_cv[1], pt1_cv[0]])
                
                # Get integer pixel coordinates
                transformed_point = ti.Vector([ti.cast(ti.round(point_on_plane1[0]), ti.i32), 
                                            ti.cast(ti.round(point_on_plane1[1]), ti.i32)])
                
                # Calculate sub-pixel offset (fractional part)
                sub_pixel_offset = ti.Vector([point_on_plane1[0] - transformed_point[0], 
                                            point_on_plane1[1] - transformed_point[1]])

                valid_index = ti.atomic_add(valid_emitter_idx, 1)

                subpixel_offset[frame, valid_index] = sub_pixel_offset
                cropped_subregions_frame_index_ti[frame, valid_index] = frame
                # Step 2: Crop subregion around emitter
                for i, j in ti.ndrange(boxsz, boxsz):
                    x_p1 = ti.cast(point_on_plane1[0], ti.i32) + i - half_boxsz 
                    y_p1 = ti.cast(point_on_plane1[1], ti.i32) + j - half_boxsz

                    x_p2 = ti.cast(point_on_plane2[0], ti.i32) + i - half_boxsz 
                    y_p2 = ti.cast(point_on_plane2[1], ti.i32) + j - half_boxsz

                    # Clamp to prevent out-of-bounds access
                    x_p1 = tm.clamp(x_p1, 0, height - 1)
                    y_p1 = tm.clamp(y_p1, 0, width - 1)
                    x_p2 = tm.clamp(x_p2, 0, height - 1)
                    y_p2 = tm.clamp(y_p2, 0, width - 1)

                    # Store cropped region
                    cropped_subregions_p1_ti[frame, valid_index, i, j] = images_p1_ti[frame, x_p1, y_p1]
                    cropped_subregions_p2_ti[frame, valid_index, i, j] = images_p2_ti[frame, x_p2, y_p2]
                    cropped_subregions_gain_p1_ti[frame, valid_index, i, j] = camera_gain_map_p1_ti[x_p1, y_p1]
                    cropped_subregions_gain_p2_ti[frame, valid_index, i, j] = camera_gain_map_p2_ti[x_p2, y_p2]
                    cropped_subregions_var_p1_ti[frame, valid_index, i, j] = camera_var_map_p1_ti[x_p1, y_p1]
                    cropped_subregions_var_p2_ti[frame, valid_index, i, j] = camera_var_map_p2_ti[x_p2, y_p2]
    '''run all processes'''
    background_estimation()
    thresholding()
    label_components()
    compute_cluster_properties()
    detect_valid_emitters()
    crop_subregion()

    '''store the final results'''
    valid_emitters_count = valid_emitters_count_ti.to_numpy()
    total_counts = sum(valid_emitters_count)
    # define tensors to store final coordinates and cropped regions
    final_coords_field = ti.Vector.field(2, dtype=ti.i32, shape=(total_counts))
    final_subpixel_offset_field = ti.Vector.field(2, dtype=ti.f32, shape=(total_counts))
    final_cropped_regions_p1_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_p2_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_gain_p1_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_gain_p2_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_var_p1_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_var_p2_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_frame_index_field = ti.field(dtype=ti.i32, shape=(total_counts))
    total_subregion_counts = ti.field(dtype=ti.i32, shape=())

    @ti.kernel
    def store_final_results():
        """Store final coordinates and cropped subregions into global tensors."""
        global_index = 0  # Counter for storing in final tensors
        
        for frame in range(num_frames):  # Loop over frames in parallel
            for e in range(valid_emitters_count_ti[frame]):  # Loop over valid emitters
                # Compute the final index (atomic to prevent race conditions)
                idx = ti.atomic_add(total_subregion_counts[None], 1)

                # Store coordinates
                final_coords_field[idx] = selected_emitters_coordinates_ti[frame, e]
                final_subpixel_offset_field[idx] = subpixel_offset[frame, e]
                final_cropped_regions_frame_index_field[idx] = cropped_subregions_frame_index_ti[frame, e]
                # Store cropped subregion
                for dx, dy in ti.ndrange(boxsz, boxsz):
                    final_cropped_regions_p1_field[idx, dx, dy] = cropped_subregions_p1_ti[frame, e, dx, dy]
                    final_cropped_regions_p2_field[idx, dx, dy] = cropped_subregions_p2_ti[frame, e, dx, dy]
                    final_cropped_regions_gain_p1_field[idx, dx, dy] = cropped_subregions_gain_p1_ti[frame, e, dx, dy]
                    final_cropped_regions_gain_p2_field[idx, dx, dy] = cropped_subregions_gain_p2_ti[frame, e, dx, dy]
                    final_cropped_regions_var_p1_field[idx, dx, dy] = cropped_subregions_var_p1_ti[frame, e, dx, dy]
                    final_cropped_regions_var_p2_field[idx, dx, dy] = cropped_subregions_var_p2_ti[frame, e, dx, dy]
    store_final_results()


    result = {'subregions_p1': final_cropped_regions_p1_field.to_numpy(), 
    'subregions_p2': final_cropped_regions_p2_field.to_numpy(),         
    'gain_p1': final_cropped_regions_gain_p1_field.to_numpy(),
    'gain_p2': final_cropped_regions_gain_p2_field.to_numpy(),
    'var_p1': final_cropped_regions_var_p1_field.to_numpy(),
    'var_p2': final_cropped_regions_var_p2_field.to_numpy(),
    'coordinates': final_coords_field.to_numpy(), 
    'offsets': final_subpixel_offset_field.to_numpy(),
    'frame_index': final_cropped_regions_frame_index_field.to_numpy()}

    ti.reset()

    return result

def cropsubregion_thresholding(imgs,  # 第1个轴是frame编号
                     intsty_threshold =25,
                     dist_threshold =5,
                     camera_gain_map = None,
                     camera_var_map = None,
                     boxsz=7,
                     max_num_coords=1000,
                     compare_through_z=False,
                     arch: str='gpu'):  # 找出一个三维数组中的闪光，切出一堆三维小块
    # t0 = time()
    ti.init(arch=ti.gpu if arch == 'gpu' else ti.cpu)
    # print(time() - t0)
    # t0 = time()

    # Constants
    num_frames, height, width = imgs.shape  # Get the dimensions of the image
    padding = boxsz // 2

    if camera_gain_map is None:
        camera_gain_map = np.ones((height, width)        )
    if camera_var_map is None:
        camera_var_map = np.zeros((height, width))   

    # Define tensors
    # print('shape =', n_frames, image_size, image_size)
    imgs_field = ti.field(dtype=ti.f32, shape=imgs.shape)
    camera_gain_map_field = ti.field(dtype=ti.f32, shape=(height, width))  # Camera gain map
    camera_var_map_field = ti.field(dtype=ti.f32, shape=(height, width))  # Camera var map
    filtered_img1 = ti.field(dtype=ti.f32, shape=imgs.shape)
    filtered_img2 = ti.field(dtype=ti.f32, shape=imgs.shape)
    img_unif = ti.field(dtype=ti.f32, shape=imgs.shape)
    dilated_image = ti.field(dtype=ti.f32, shape=imgs.shape)
    loc_max = ti.field(dtype=ti.i32, shape=imgs.shape)
    
    im_max = ti.field(dtype=ti.i32, shape=imgs.shape)
    # print("J", time() - t0)
    # t0 = time()
    print(imgs.shape)
    imgs_field.from_numpy(imgs)
    camera_gain_map_field.from_numpy(camera_gain_map)
    camera_var_map_field.from_numpy(camera_var_map)    
    # print("K", time() - t0)
    # t0 = time()

    # Define new tensors
    cropped_subregions_field = ti.field(dtype=ti.f32, shape=(num_frames, boxsz, boxsz, max_num_coords))
    cropped_subregions_gain_field = ti.field(dtype=ti.f32, shape=(num_frames, boxsz, boxsz, max_num_coords))
    cropped_subregions_var_field = ti.field(dtype=ti.f32, shape=(num_frames, boxsz, boxsz, max_num_coords))
    cropped_subregions_frame_index_ti = ti.field(dtype=ti.i32, shape=(num_frames, max_num_coords))
    coords_field = ti.field(dtype=ti.i32, shape=(num_frames, 2, max_num_coords))
    coords_count_field = ti.field(dtype=ti.i32, shape=[num_frames])

    @ti.kernel
    def unif_filter(img_in: ti.template(), img_out: ti.template(), kernel_size: int):  # type: ignore
        padding = kernel_size // 2
        kernel_area = kernel_size * kernel_size
        for z, x, y in img_out:
            sum = 0.0
            for i in range(-padding, padding + 1):
                for j in range(-padding, padding + 1):
                    img_x = tm.clamp(x + i, 0, height - 1)
                    img_y = tm.clamp(y + j, 0, height - 1)
                    sum += img_in[z, img_x, img_y]
            img_out[z, x, y] = sum / kernel_area

    if compare_through_z:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        for k in range(-padding, padding + 1):
                            img_x = tm.clamp(x + i, 0, height - 1)
                            img_y = tm.clamp(y + j, 0, height - 1)
                            img_z = tm.clamp(z + k, 0, num_frames - 1)
                            max_val = tm.max(max_val, img_in[img_z, img_x, img_y])
                img_out[z, x, y] = max_val
    else:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        img_x = tm.clamp(x + i, 0, height - 1)
                        img_y = tm.clamp(y + j, 0, height - 1)
                        max_val = tm.max(max_val, img_in[z, img_x, img_y])
                img_out[z, x, y] = max_val

    @ti.kernel
    def compute_loc_max_and_im_max():
        for z, x, y in loc_max:
            loc_max[z, x, y] = img_unif[z, x, y] > 0.99 * dilated_image[z, x, y]
        for z, x, y in loc_max:
            im_max[z, x, y] = loc_max[z, x, y] and (img_unif[z, x, y] > intsty_threshold)

    @ti.kernel
    def subtract_images(img1: ti.template(), img2: ti.template(), img_out: ti.template()):  # type: ignore
        for z, x, y in img_out:
            img_out[z, x, y] = img1[z, x, y] - img2[z, x, y]

    @ti.func
    def is_neighboring_region(z: int, x: int, y: int, distance: int) -> int:
        found_neighbor = 0
        for dx in range(-distance, distance + 1):
            for dy in range(-distance, distance + 1):
                nx, ny = x + dx, y + dy
                if nx >= 0 and nx < height and ny >= 0 and ny < height and im_max[z, nx, ny]:
                    found_neighbor += 1

        # Subtract 1 to account for the current region itself
        return found_neighbor - 1
    
    @ti.func
    def is_within_boundary(z: int, x: int, y: int, distance: int) -> int:
        return (x >= distance and x < height - distance) and (y >= distance and y < height - distance)


    @ti.kernel
    def compute_cropped_regions(distance: int):
        for z, x, y in im_max:
            if im_max[z, x, y]:
                # Check if there are neighboring regions within the specified distance
                has_neighbor = is_neighboring_region(z, x, y, distance)
                within_boundary = is_within_boundary(z, x, y, boxsz)
                # Only crop regions if there are no neighboring regions within the specified distance
                if has_neighbor == 0 and within_boundary:
                    index = ti.atomic_add(coords_count_field[z], 1)
                    if index < max_num_coords:
                        coords_field[z, 0, index] = x
                        coords_field[z, 1, index] = y
                        cropped_subregions_frame_index_ti = z
                        for i, j in ti.ndrange(boxsz, boxsz):
                            local_x = x - padding + i
                            local_y = y - padding + j
                            cropped_subregions_field[z, i, j, index] = imgs_field[z, local_x, local_y]
                            cropped_subregions_gain_field[z, i, j, index] = camera_gain_map_field[local_x, local_y]
                            cropped_subregions_var_field[z, i, j, index] = camera_var_map_field[local_x, local_y]

    # Perform the necessary operations for crop_subregion
    # print("I", time() - t0)
    # t0 = time()
    unif_filter(imgs_field, filtered_img1, 3)
    unif_filter(imgs_field, filtered_img2, 9)
    # print("A", time() - t0)
    # t0 = time()
    subtract_images(filtered_img1, filtered_img2, img_unif)
    # print("B", time() - t0)
    # t0 = time()
    dilate_image_3d(img_unif, dilated_image)
    # print("C", time() - t0)
    # t0 = time()
    compute_loc_max_and_im_max()
    # print("D", time() - t0)
    # t0 = time()
    # Compute cropped regions and final coordinates in parallel
    compute_cropped_regions(dist_threshold)
    # print("E", time() - t0)
    # t0 = time()
    # print('coordinates: ', coords_field.to_numpy())
    # Calculate the number of subregions
    coords_count = coords_count_field.to_numpy()
    total_counts = np.sum(coords_count)
    # print("F", time() - t0)
    # t0 = time()
    # print('Total number of subregions: ', total_counts)

    # define tensors to store final coordinates and cropped regions
    final_coords_field = ti.field(dtype=ti.i32, shape=(total_counts, 2))
    final_cropped_regions_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_gain_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_var_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_frame_index_field = ti.field(dtype=ti.i32, shape=(total_counts))
    total_subregion_counts = ti.field(dtype=ti.i32, shape=1)



    @ti.kernel
    def copy_results():
        for k,l in ti.ndrange(num_frames, max_num_coords):
            if l < coords_count_field[k]:
                index = ti.atomic_add(total_subregion_counts[0], 1)
                final_coords_field[index, 0] = coords_field[k, 0, l]
                final_coords_field[index, 1] = coords_field[k, 1, l]
                final_cropped_regions_frame_index_field[index] = cropped_subregions_frame_index_ti[k, l]
                # print(coords_field[k, 1, l])
                for i, j in ti.ndrange(boxsz, boxsz):
                    final_cropped_regions_field[index, i, j] = cropped_subregions_field[k, i, j, l]        # the i, j order is changed because of the way we store the cropped regions in the field. It has to do with the localization method.
                    final_cropped_regions_gain_field[index, i, j]   = cropped_subregions_gain_field[k, i, j, l]  
                    final_cropped_regions_var_field[index, i, j]   = cropped_subregions_var_field[k, i, j, l]            

    copy_results()


    result = {'subregions': final_cropped_regions_field.to_numpy(),     
    'gain': final_cropped_regions_gain_field.to_numpy(),
    'var': final_cropped_regions_var_field.to_numpy(),
    'coordinates': final_coords_field.to_numpy(), 
    'frame_index': final_cropped_regions_frame_index_field.to_numpy()}

    ti.reset()
    # print("G", time() - t0)
    # t0 = time()
    return result

def cropsubregion_model_generation(imgs,  # 第1个轴是frame编号
                     intensity_threshold_low = 25,
                     intensity_threshold_high = 40,
                     dist_threshold = 12,
                     boxsz=15,
                     max_num_coords=1000,
                     compare_through_z=False,
                     arch: str='gpu'):  # 找出一个三维数组中的闪光，切出一堆三维小块
    # t0 = time()
    ti.init(arch=ti.gpu if arch == 'gpu' else ti.cpu)
    # print(time() - t0)
    # t0 = time()
    # Constants
    n_frames = imgs.shape[0]  # Assuming 10 frames in the dataset
    image_size = imgs.shape[1]  # Assuming the SMLM dataset size
    padding = boxsz // 2
    # Define tensors
    # print('shape =', n_frames, image_size, image_size)
    imgs_field = ti.field(dtype=ti.f32, shape=imgs.shape)
    img_unif = ti.field(dtype=ti.f32, shape=imgs.shape)
    dilated_image = ti.field(dtype=ti.f32, shape=imgs.shape)
    loc_max = ti.field(dtype=ti.i32, shape=imgs.shape)
    
    im_max_low = ti.field(dtype=ti.i32, shape=imgs.shape)
    im_max_high = ti.field(dtype=ti.i32, shape=imgs.shape)
    # print("J", time() - t0)
    # t0 = time()
    print(imgs.shape)
    imgs_field.from_numpy(imgs)
    # print("K", time() - t0)
    # t0 = time()

    # Define new tensors
    cropped_regions_field = ti.field(dtype=ti.f32, shape=(n_frames, boxsz, boxsz, max_num_coords))
    coords_field = ti.field(dtype=ti.i32, shape=(n_frames, 2, max_num_coords))
    coords_count_field = ti.field(dtype=ti.i32, shape=[n_frames])

    @ti.kernel
    def combined_unif_filter_and_subtract(img_in: ti.template(), img_out: ti.template(), kernel_size1: int, kernel_size2: int):
        padding1 = kernel_size1 // 2
        kernel_area1 = kernel_size1 * kernel_size1

        padding2 = kernel_size2 // 2
        kernel_area2 = kernel_size2 * kernel_size2

        for z, x, y in img_out:
            sum1 = 0.0
            sum2 = 0.0

            for i in range(-padding2, padding2 + 1):
                for j in range(-padding2, padding2 + 1):
                    img_x = tm.clamp(x + i, 0, image_size - 1)
                    img_y = tm.clamp(y + j, 0, image_size - 1)

                    intensity = img_in[z, img_x, img_y]

                    if abs(i) <= padding1 and abs(j) <= padding1:
                        sum1 += intensity  # Smaller kernel (3×3)

                    sum2 += intensity  # Larger kernel (9×9)

            img_out[z, x, y] = (sum1 / kernel_area1) - (sum2 / kernel_area2)  # Perform subtraction in the same step

    if compare_through_z:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        for k in range(-padding, padding + 1):
                            img_x = tm.clamp(x + i, 0, image_size - 1)
                            img_y = tm.clamp(y + j, 0, image_size - 1)
                            img_z = tm.clamp(z + k, 0, n_frames - 1)
                            max_val = tm.max(max_val, img_in[img_z, img_x, img_y])
                img_out[z, x, y] = max_val
    else:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        img_x = tm.clamp(x + i, 0, image_size - 1)
                        img_y = tm.clamp(y + j, 0, image_size - 1)
                        max_val = tm.max(max_val, img_in[z, img_x, img_y])
                img_out[z, x, y] = max_val

    @ti.kernel
    def compute_loc_max_and_im_max():
        for z, x, y in loc_max:
            loc_max[z, x, y] = img_unif[z, x, y] > 0.99 * dilated_image[z, x, y]
        for z, x, y in loc_max:
            im_max_low[z, x, y] = loc_max[z, x, y] and (img_unif[z, x, y] > intensity_threshold_low)
            im_max_high[z, x, y] = loc_max[z, x, y] and (img_unif[z, x, y] > intensity_threshold_high)


    @ti.func
    def is_neighboring_region(z: int, x: int, y: int, distance: int) -> int:
        found_neighbor = 0
        for dx in range(-distance, distance + 1):
            for dy in range(-distance, distance + 1):
                nx, ny = x + dx, y + dy
                if nx >= 0 and nx < image_size and ny >= 0 and ny < image_size and im_max_low[z, nx, ny]:
                    found_neighbor += 1

        # Subtract 1 to account for the current region itself
        return found_neighbor - 1
    
    @ti.func
    def is_within_boundary(z: int, x: int, y: int, distance: int) -> int:
        return (x >= distance and x < image_size - distance) and (y >= distance and y < image_size - distance)


    @ti.kernel
    def compute_cropped_regions(distance: int):
        for z, x, y in im_max_high:
            if im_max_high[z, x, y]:
                # Check if there are neighboring regions within the specified distance
                has_neighbor = is_neighboring_region(z, x, y, distance)
                within_boundary = is_within_boundary(z, x, y, boxsz)
                # Only crop regions if there are no neighboring regions within the specified distance
                if has_neighbor == 0 and within_boundary:
                    index = ti.atomic_add(coords_count_field[z], 1)
                    if index < max_num_coords:
                        coords_field[z, 0, index] = x
                        coords_field[z, 1, index] = y
                        for i, j in ti.ndrange(boxsz, boxsz):
                            local_x = x - padding + i
                            local_y = y - padding + j
                            cropped_regions_field[z, i, j, index] = imgs_field[z, local_x, local_y]

    # Perform the necessary operations for crop_subregion
    # print("I", time() - t0)
    # t0 = time()
    combined_unif_filter_and_subtract(imgs_field, img_unif, 3, 9)
    # print("B", time() - t0)
    # t0 = time()
    dilate_image_3d(img_unif, dilated_image)
    # print("C", time() - t0)
    # t0 = time()
    compute_loc_max_and_im_max()
    # print("D", time() - t0)
    # t0 = time()
    # Compute cropped regions and final coordinates in parallel
    compute_cropped_regions(dist_threshold)
    # print("E", time() - t0)
    # t0 = time()
    # print('coordinates: ', coords_field.to_numpy())
    # Calculate the number of subregions
    coords_count = coords_count_field.to_numpy()
    total_counts = np.sum(coords_count)
    # print("F", time() - t0)
    # t0 = time()
    # print('Total number of subregions: ', total_counts)

    # define tensors to store final coordinates and cropped regions
    final_coords_field = ti.field(dtype=ti.i32, shape=(total_counts, 2))
    final_cropped_regions_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    total_subregion_counts = ti.field(dtype=ti.i32, shape=1)



    @ti.kernel
    def copy_results():
        for k,l in ti.ndrange(n_frames, max_num_coords):
            if l < coords_count_field[k]:
                index = ti.atomic_add(total_subregion_counts[0], 1)
                final_coords_field[index, 0] = coords_field[k, 0, l]
                final_coords_field[index, 1] = coords_field[k, 1, l]
                # print(coords_field[k, 1, l])
                for i, j in ti.ndrange(boxsz, boxsz):

                    final_cropped_regions_field[index, i, j] = cropped_regions_field[k, i, j, l]        # Need to ensure the order.
                    

    copy_results()


    result = {'subregions': final_cropped_regions_field.to_numpy(),     
    'coordinates': final_coords_field.to_numpy()}

    ti.reset()
    # print("G", time() - t0)
    # t0 = time()
    return result

def cropsubregion_model_generation_biplane(
        images_p1,  # 第1个轴是frame编号
        images_p2,
        warp_matrix,
        intensity_threshold_low = 25,
        intensity_threshold_high = 40,
        dist_threshold = 20,
        boxsz=25,
        max_num_coords=1000,
        compare_through_z=False,
        arch: str='gpu'):  # 找出一个三维数组中的闪光，切出一堆三维小块
    # t0 = time()
    ti.init(arch=ti.gpu if arch == 'gpu' else ti.cpu)
    padding = boxsz // 2
    images_p1_transformed, images_p2_fixed = biplane_registration(images_p1, images_p2, warp_matrix)
    # Define tensors
    # print('shape =', n_frames, image_size, image_size)
    images_p1_field = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)
    n_frames = images_p1_transformed.shape[0]  # Assuming 10 frames in the dataset
    image_size = images_p1_transformed.shape[1]  # Assuming the SMLM dataset size
    # Define tensors
    # print('shape =', n_frames, image_size, image_size)
    images_p1_field = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)
    images_p2_field = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)
    images_field = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)

    img_unif = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)
    dilated_image = ti.field(dtype=ti.f32, shape=images_p1_transformed.shape)
    loc_max = ti.field(dtype=ti.i32, shape=images_p1_transformed.shape)
    
    im_max_low = ti.field(dtype=ti.i32, shape=images_p1_transformed.shape)
    im_max_high = ti.field(dtype=ti.i32, shape=images_p1_transformed.shape)
    # print("J", time() - t0)
    # t0 = time()
    print(images_p1_transformed.shape)
    images_p1_field.from_numpy(images_p1_transformed)
    images_p2_field.from_numpy(images_p2_fixed)
    images = images_p1_transformed + images_p2_fixed
    images_field.from_numpy(images)
    # print("K", time() - t0)
    # t0 = time()

    # Define new tensors
    cropped_regions_p1_field = ti.field(dtype=ti.f32, shape=(n_frames, boxsz, boxsz, max_num_coords))
    cropped_regions_p2_field = ti.field(dtype=ti.f32, shape=(n_frames, boxsz, boxsz, max_num_coords))
    coords_field = ti.field(dtype=ti.i32, shape=(n_frames, 2, max_num_coords))
    coords_count_field = ti.field(dtype=ti.i32, shape=[n_frames])

    @ti.kernel
    def combined_unif_filter_and_subtract(img_in: ti.template(), img_out: ti.template(), kernel_size1: int, kernel_size2: int):
        padding1 = kernel_size1 // 2
        kernel_area1 = kernel_size1 * kernel_size1

        padding2 = kernel_size2 // 2
        kernel_area2 = kernel_size2 * kernel_size2

        for z, x, y in img_out:
            sum1 = 0.0
            sum2 = 0.0

            for i in range(-padding2, padding2 + 1):
                for j in range(-padding2, padding2 + 1):
                    img_x = tm.clamp(x + i, 0, image_size - 1)
                    img_y = tm.clamp(y + j, 0, image_size - 1)

                    intensity = img_in[z, img_x, img_y]

                    if abs(i) <= padding1 and abs(j) <= padding1:
                        sum1 += intensity  # Smaller kernel (3×3)

                    sum2 += intensity  # Larger kernel (9×9)

            img_out[z, x, y] = (sum1 / kernel_area1) - (sum2 / kernel_area2)  # Perform subtraction in the same step

    if compare_through_z:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        for k in range(-padding, padding + 1):
                            img_x = tm.clamp(x + i, 0, image_size - 1)
                            img_y = tm.clamp(y + j, 0, image_size - 1)
                            img_z = tm.clamp(z + k, 0, n_frames - 1)
                            max_val = tm.max(max_val, img_in[img_z, img_x, img_y])
                img_out[z, x, y] = max_val
    else:
        @ti.kernel
        def dilate_image_3d(img_in: ti.template(), img_out: ti.template()):  # type: ignore
            padding = 2
            for z, x, y in img_out:
                max_val = 0.0
                for i in range(-padding, padding + 1):
                    for j in range(-padding, padding + 1):
                        img_x = tm.clamp(x + i, 0, image_size - 1)
                        img_y = tm.clamp(y + j, 0, image_size - 1)
                        max_val = tm.max(max_val, img_in[z, img_x, img_y])
                img_out[z, x, y] = max_val

    @ti.kernel
    def compute_loc_max_and_im_max():
        for z, x, y in loc_max:
            loc_max[z, x, y] = img_unif[z, x, y] == dilated_image[z, x, y]
        for z, x, y in loc_max:
            im_max_low[z, x, y] = loc_max[z, x, y] and (img_unif[z, x, y] > intensity_threshold_low)
            im_max_high[z, x, y] = loc_max[z, x, y] and (img_unif[z, x, y] > intensity_threshold_high)


    @ti.func
    def is_neighboring_region(z: int, x: int, y: int, distance: int) -> int:
        found_neighbor = 0
        for dx in range(-distance, distance + 1):
            for dy in range(-distance, distance + 1):
                nx, ny = x + dx, y + dy
                if nx >= 0 and nx < image_size and ny >= 0 and ny < image_size and im_max_low[z, nx, ny]:
                    found_neighbor += 1

        # Subtract 1 to account for the current region itself
        return found_neighbor - 1
    
    @ti.func
    def is_within_boundary(z: int, x: int, y: int, distance: int) -> int:
        return (x >= distance and x < image_size - distance) and (y >= distance and y < image_size - distance)


    @ti.kernel
    def compute_cropped_regions(distance: int):
        for z, x, y in im_max_high:
            if im_max_high[z, x, y]:
                # Check if there are neighboring regions within the specified distance
                has_neighbor = is_neighboring_region(z, x, y, distance)
                within_boundary = is_within_boundary(z, x, y, boxsz)
                # Only crop regions if there are no neighboring regions within the specified distance
                if has_neighbor == 0 and within_boundary:
                    index = ti.atomic_add(coords_count_field[z], 1)
                    if index < max_num_coords:
                        coords_field[z, 0, index] = x
                        coords_field[z, 1, index] = y
                        for i, j in ti.ndrange(boxsz, boxsz):
                            local_x = x - padding + i
                            local_y = y - padding + j
                            cropped_regions_p1_field[z, i, j, index] = images_p1_field[z, local_x, local_y]
                            cropped_regions_p2_field[z, i, j, index] = images_p2_field[z, local_x, local_y]

    # Perform the necessary operations for crop_subregion
    # print("I", time() - t0)
    # t0 = time()
    combined_unif_filter_and_subtract(images_field, img_unif, 3, 9)
    # print("B", time() - t0)
    # t0 = time()
    dilate_image_3d(img_unif, dilated_image)
    # print("C", time() - t0)
    # t0 = time()
    compute_loc_max_and_im_max()
    # print("D", time() - t0)
    # t0 = time()
    # Compute cropped regions and final coordinates in parallel
    compute_cropped_regions(dist_threshold)
    # print("E", time() - t0)
    # t0 = time()
    # print('coordinates: ', coords_field.to_numpy())
    # Calculate the number of subregions
    coords_count = coords_count_field.to_numpy()
    total_counts = np.sum(coords_count)
    # print("F", time() - t0)
    # t0 = time()
    # print('Total number of subregions: ', total_counts)

    # define tensors to store final coordinates and cropped regions
    final_coords_field = ti.field(dtype=ti.i32, shape=(total_counts, 2))
    final_cropped_regions_p1_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    final_cropped_regions_p2_field = ti.field(dtype=ti.f32, shape=(total_counts, boxsz, boxsz))
    total_subregion_counts = ti.field(dtype=ti.i32, shape=1)



    @ti.kernel
    def copy_results():
        for k,l in ti.ndrange(n_frames, max_num_coords):
            if l < coords_count_field[k]:
                index = ti.atomic_add(total_subregion_counts[0], 1)
                final_coords_field[index, 0] = coords_field[k, 0, l]
                final_coords_field[index, 1] = coords_field[k, 1, l]
                # print(coords_field[k, 1, l])
                for i, j in ti.ndrange(boxsz, boxsz):

                    final_cropped_regions_p1_field[index, i, j] = cropped_regions_p1_field[k, i, j, l]
                    final_cropped_regions_p2_field[index, i, j] = cropped_regions_p2_field[k, i, j, l]
                    

    copy_results()


    result = {'subregions_p1': final_cropped_regions_p1_field.to_numpy(), 
    'subregions_p2': final_cropped_regions_p2_field.to_numpy(),
    'coordinates': final_coords_field.to_numpy()}

    ti.reset()
    # print("G", time() - t0)
    # t0 = time()
    return result

def cropsubregion_bead(imgs, boxsz=7, max_num_coords=1000, compare_r = 2):
    boxr = boxsz // 2
    
    data = imgs

    # print('cropsubregion_numpy', data.shape)

    is_local_maximum = data > np.maximum(np.maximum(np.pad(data[:-compare_r], [[compare_r, 0], [0, 0]], 'edge'),
                                                    np.pad(data[compare_r:], [[0, compare_r], [0, 0]], 'edge')),
                                         np.maximum(np.pad(data[:, :-compare_r], [[0, 0], [compare_r, 0]], 'edge'),
                                                    np.pad(data[:, compare_r:], [[0, 0], [0, compare_r]], 'edge'))) * 1.1 + 25
    
    a, b = np.mgrid[:data.shape[0], :data.shape[1]]
    a = a[is_local_maximum]
    b = b[is_local_maximum]

    mask = np.logical_and(np.logical_and(a >= boxr, a <= data.shape[0] - boxr - 1), np.logical_and(b >= boxr, b <= data.shape[1] - boxr - 1))
    a = a[mask]
    b = b[mask]

    subregions = []
    for i, j in zip(a, b):
        subregion = data[i - boxr: i + boxr + 1, j - boxr: j + boxr + 1]
        subregions.append(subregion)
    # print(subregions)
    subregions = np.array(subregions)
    # subregions = np.max(subregions, axis=1)
    
    mask = subregions[:, boxr, boxr] >= np.max(np.max(subregions, axis=-1), axis=-1)
    subregions = subregions[mask]
    coordinates = np.array([a, b]).T
    coordinates = coordinates[mask]

    if boxsz % 2 == 0:
        subregions = subregions[:, :-1, :-1]

    return [subregions,
            coordinates]