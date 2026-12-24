import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import warnings
from utilities.colormaps import get_color_map
import matplotlib as mpl

def SR_rendering(localizations, image_size, sigma):
    image = np.zeros(image_size)

    print('localizations.shape =', localizations.shape)
    for x, y in localizations:
        if 0 <= x < image_size[0] and 0 <= y < image_size[1]:
            image[int(x), int(y)] += 1

    image = gaussian_filter(image, sigma=sigma)
    return image

def contrast_stretching(img, percentile):  # 将0~指定百分比的值映射到0~255
    # Calculate the minimum and 95th percentile pixel values
    minval = 0
    maxval = np.percentile(img, percentile)

    # Perform contrast stretching
    img_stretched = (img - minval) / (maxval - minval) * 255

    # Clip values above 255 and below 0
    img_stretched = np.clip(img_stretched, 0, 255)

    return img_stretched


def render(
        points,
        resolution=200,
        x_min=None,
        x_max=None,
        y_min=None,
        y_max=None,
        color_map=None,
        color_remap_percentile=[0, 98],
        gamma=1.,
        transpose=False
        ):  # 基于2D粒子数据渲染图片，返回一个 width * height * 3 的浮点数组
    # import time
    # t0 = time.time()

    if x_min is None:
        x_min = np.min(points[:, 0])
    if x_max is None:
        x_max = np.max(points[:, 0])
    if y_min is None:
        y_min = np.min(points[:, 1])
    if y_max is None:
        y_max = np.max(points[:, 1])
    mask = np.logical_and(
        np.logical_and(points[:, 0] >= x_min, points[:, 0] <= x_max),
        np.logical_and(points[:, 1] >= y_min, points[:, 1] <= y_max)
    )
    points = points[mask]

    result = np.zeros([resolution, int(np.ceil(resolution * (y_max - y_min) / (x_max - x_min))), 3])
    points_int = np.array((points - np.array([x_min, y_min])) * (result.shape[0] / (x_max - x_min)), dtype=np.int32)
    points_int[:, 0] = np.minimum(result.shape[0] - 1, points_int[:, 0])
    points_int[:, 1] = np.minimum(result.shape[1] - 1, points_int[:, 1])

    for i, j in zip(points_int[:, 0], points_int[:, 1]):
        result[i, j, 0] += 1.
    # print(time.time() - t0)
    # t0 = time.time()
    
    if not color_remap_percentile is None:
        display_value_min = np.percentile(result.flatten(), color_remap_percentile[0])
        display_value_max = np.percentile(result.flatten(), color_remap_percentile[1])
        result = np.clip((result - display_value_min) / (display_value_max - display_value_min), 0, 1)
    result = result ** gamma
    
    # Color map
    if color_map is None:
        result[:, :, 1] = result[:, :, 0]
        result[:, :, 2] = result[:, :, 0]
    else:
        # TODO: 这里有没有向量化的实现？
        for i in range(result.shape[0]):
            for j in range(result.shape[1]):
                result[i, j] = np.array(color_map(result[i, j, 0])[:3])
    
    if transpose:
        result = np.transpose(result, [1, 0, 2])

    # print(time.time() - t0)
    
    return result

# TODO: 此函数可以应用CPU多核加速
def render_with_color_map(
        points,
        colors,
        color_map=get_color_map(),
        color_remap_percentile=[1, 99],
        position_percentile=[0.1, 99.9],
        resolution=200,
        brightness=1,
        clamp=True,
        transpose=False
        ):  # 基于3D粒子数据渲染图片，3D指每个粒子除了XY坐标外还有另一个通道的数据（从colors传入），返回一个 width * height * 3 的浮点数组

    if not position_percentile is None:
        mask = np.ones(len(points), dtype=bool)
        for xs in points.T:
            x_min = np.percentile(xs, position_percentile[0])
            x_max = np.percentile(xs, position_percentile[1])
            mask = np.logical_and(mask, np.logical_and(xs >= x_min, xs <= x_max))
        points = points[mask]
        colors = colors[mask]
    if not color_remap_percentile is None:
        display_value_min = np.percentile(colors, color_remap_percentile[0])
        display_value_max = np.percentile(colors, color_remap_percentile[1])
        colors = np.clip((colors - display_value_min) / (display_value_max - display_value_min), 0, 1)
    x_min = np.min(points[:, 0])
    x_max = np.max(points[:, 0])
    y_min = np.min(points[:, 1])
    y_max = np.max(points[:, 1])
    result = np.zeros([resolution, int(np.ceil(resolution * (y_max - y_min) / (x_max - x_min))), 3])
    points_int = np.array((points - np.array([x_min, y_min])) * (result.shape[0] / (x_max - x_min)), dtype=np.int32)
    points_int[:, 0] = np.minimum(result.shape[0] - 1, points_int[:, 0])
    points_int[:, 1] = np.minimum(result.shape[1] - 1, points_int[:, 1])
    for i, j, color in zip(points_int[:, 0], points_int[:, 1], colors):
        result[i, j] += np.array(color_map(color)[:3])
    
    result *= brightness
    if clamp:
        result = np.minimum(1, result)
    
    if transpose:
        result = np.transpose(result, [1, 0, 2])
    
    return result

def plot_complex(a):
    a = a / np.max(np.abs(a))
    image = plt.cm.hsv(np.angle(-a) / (2 * np.pi) + 0.5)
    image = image[:, :, :3]
    image *= np.abs(a)[:, :, np.newaxis]
    plt.imshow(image)

# 此函数已弃用，请使用 render
def SR_visualize(
        all_localizations,
        imgsz,
        amplify_factor=10,
        SR_rendering_sigma=0.5,
        contrast_stretching_percentile=98,
        gamma = 1):  # 基于2D数据渲染图片
    SR_imgsz = [imgsz[0] * amplify_factor, imgsz[1] * amplify_factor]
    SR_localizations = all_localizations * amplify_factor
    SR_image = SR_rendering(SR_localizations, SR_imgsz, SR_rendering_sigma)

    if gamma == None:
        SR_image_contrast = contrast_stretching(SR_image, contrast_stretching_percentile)    # contrast stretching
    else:
        SR_image_contrast = np.clip(SR_image ** gamma, 0, 1) * 255  # gamma correction
        img = SR_image ** gamma
        SR_image_contrast = (img - img.min()) / (img.max() - img.min())*255
    return SR_image_contrast
