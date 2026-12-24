two_d_gaussian: {
  name: '二维高斯',
  params: {
    pixel_size: {
      name: '像素尺寸',
      description: '相机在样品平面的像素尺寸。',
      unit: '微米/像素',
    },
    psf_sigma: {
      name: 'PSF标准差',
      description: '二维高斯拟合的初始PSF标准差。',
      unit: '像素',
    },
    false_positive_rate: {
      name: '假阳性率',
      description: '用于荧光分子检测阈值计算的假阳性率。',
    },
    subregion_size: {
      name: '子区域大小',
      description: '用于裁剪和拟合的图像小块尺寸，通常为奇数。',
      unit: '像素',
    },
    na: {
      name: '数值孔径',
      description: '物镜数值孔径。',
    },
    wavelength: {
      name: '波长',
      description: '荧光发射波长。',
      unit: '微米',
    },
    amplify_factor: {
      name: '放大倍数',
      description: '用于生成超分辨率预览图的上采样倍数。',
    },
    super_resolution_image_rendering_sigma: {
      name: '超分辨渲染Sigma',
      description: '生成超分辨率预览图时使用的高斯模糊标准差。',
    },
    contrast_stretching_percentile: {
      name: '对比度拉伸百分位',
      description: '用于预览图对比度拉伸的百分位数。',
      unit: '%',
    },
  },
}