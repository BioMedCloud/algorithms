two_d_gaussian: {
  name: '2D Gaussian',
  params: {
    pixel_size: {
      name: 'Pixel Size',
      description: 'Camera pixel size in sample space.',
      unit: 'µm/pixel',
    },
    psf_sigma: {
      name: 'PSF Sigma',
      description: 'Initial PSF sigma for 2D Gaussian fitting.',
      unit: 'pixel',
    },
    false_positive_rate: {
      name: 'False Positive Rate',
      description: 'False positive rate used for emitter detection thresholding.',
    },
    subregion_size: {
      name: 'Subregion Size',
      description: 'Patch size used for cropping and fitting.',
      unit: 'pixel',
    },
    na: {
      name: 'Numerical Aperture',
      description: 'Numerical aperture.',
    },
    wavelength: {
      name: 'Wavelength',
      description: 'Emission wavelength.',
      unit: 'µm',
    },
    amplify_factor: {
      name: 'Amplify Factor',
      description: 'Upsampling factor used for super-resolution preview rendering.',
    },
    super_resolution_image_rendering_sigma: {
      name: 'SR Rendering Sigma',
      description: 'Gaussian blur sigma used when rendering the super-resolution preview image.',
    },
    contrast_stretching_percentile: {
      name: 'Contrast Stretching Percentile',
      description: 'Percentile used for contrast stretching in the preview image.',
      unit: '%',
    },
  },
}