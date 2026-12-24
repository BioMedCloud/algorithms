import cv2
import numpy as np
# define the transformation matrix to aliagn the two images
def warpmtx(qd1, qd2):
    # Compute the maximum along the third dimension
    fixed = np.max(qd1, axis=0)
    moving = np.max(qd2, axis=0)

    # Normalize the images
    fixed = fixed / np.max(fixed)
    moving = moving / np.max(moving)

    # Adjust the brightness of 'moving' to match 'fixed'
    rate = np.mean(fixed) / np.mean(moving)
    moving = moving * rate

    # Convert to float32
    fixed = fixed.astype(np.float32)
    moving = moving.astype(np.float32)

    # Initialize the affine transformation matrix
    warp_matrix = np.eye(2, 3, dtype=np.float32)

    # Define termination criteria
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000, 1e-6)

    # Run the ECC algorithm to find the affine transformation matrix
    (cc, warp_matrix) = cv2.findTransformECC(fixed, moving, warp_matrix, cv2.MOTION_AFFINE, criteria)

    # If the scaling is too much, reset the affine transformation matrix
    if warp_matrix[0,0] < 0.9 or warp_matrix[1,1] < 0.9:
        warp_matrix[:2, :2] = np.eye(2)

    return warp_matrix

def biplane_registration(qd1, qd2, warp_matrix=None):
    if warp_matrix is None:
        warp_matrix = warpmtx(qd1, qd2)
    else:
        warp_matrix = warp_matrix

    qd1_transformed = qd1.copy()
    qd2_fixed = qd2.copy()
    if qd1.ndim == 3:
    # align p1 images with p2 images for each frame
        for i in range(qd1.shape[0]):
            qd1_transformed[i, :, :] = cv2.warpAffine(qd1[i, :, :], warp_matrix, (qd1.shape[2], qd1.shape[1]))
            # set qd2 to 0 where qd1 is 0
            qd2_fixed[i, :, :] = np.where(qd1_transformed[i, :, :] == 0, 0, qd2[i, :, :])
    else:
        qd1_transformed = cv2.warpAffine(qd1_transformed, warp_matrix, (qd1_transformed.shape[1], qd1_transformed.shape[0]), flags=cv2.INTER_CUBIC)  # 在仿射变换时使用三次插值
        qd2_fixed = np.where(qd1_transformed == 0, 0, qd2_fixed)

    return qd1_transformed, qd2_fixed