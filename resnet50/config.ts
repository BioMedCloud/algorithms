resnet50: {
  name: 'ResNet-50 Fundus Classifier',
  params: {
    task: {
      name: 'Task',
      description: 'dr_grading (DR grades 0-4, or severity-named classes such as No/Mild/Moderate_to_Severe/Proliferative) or disease_classification (classes from your labels).',
    },
    mode: {
      name: 'Mode',
      description: 'train a new model, or predict with model_best.pth from the input folder.',
    },
    multi_label: {
      name: 'Multi-label',
      description: 'One image may have several diseases (disease_classification only).',
    },
    epochs: {
      name: 'Epochs',
      description: 'Maximum number of training epochs.',
    },
    batch_size: {
      name: 'Batch Size',
      description: 'Images per batch; lower it if the GPU runs out of memory.',
    },
    learning_rate: {
      name: 'Learning Rate',
      description: 'Peak AdamW learning rate.',
    },
    weight_decay: {
      name: 'Weight Decay',
      description: 'AdamW weight decay.',
    },
    image_size: {
      name: 'Image Size',
      description: 'Input resolution.',
      unit: 'pixel',
    },
    fundus_preprocess: {
      name: 'Fundus Preprocessing',
      description: 'none, crop (remove black border) or ben_graham (crop + local colour normalisation).',
    },
    freeze_backbone_epochs: {
      name: 'Freeze Backbone Epochs',
      description: 'Train only the classification head for the first N epochs.',
    },
    class_weighting: {
      name: 'Class Weighting',
      description: 'Weight the loss by inverse class frequency.',
    },
    label_smoothing: {
      name: 'Label Smoothing',
      description: 'Label smoothing for single-label tasks.',
    },
    early_stopping_patience: {
      name: 'Early Stopping Patience',
      description: 'Epochs without validation improvement before stopping (0 = off).',
    },
    val_ratio: {
      name: 'Validation Ratio',
      description: 'Validation fraction when the input has no predefined split.',
    },
    test_ratio: {
      name: 'Test Ratio',
      description: 'Test fraction when the input has no predefined split.',
    },
    seed: {
      name: 'Random Seed',
      description: 'Seed for data splitting and training.',
    },
    pretrained: {
      name: 'ImageNet Pretrained',
      description: 'Start from ImageNet-pretrained weights.',
    },
    tta: {
      name: 'Test-time Augmentation',
      description: 'Average predictions over the image and its horizontal flip.',
    },
    threshold: {
      name: 'Decision Threshold',
      description: 'Probability threshold for multi-label prediction.',
    },
    bootstrap: {
      name: 'Bootstrap Resamples',
      description: 'Resamples for 95% confidence intervals (0 = off).',
    },
    gradcam_samples: {
      name: 'Grad-CAM Samples',
      description: 'Number of test images rendered with Grad-CAM heat maps.',
    },
    num_workers: {
      name: 'Data Loader Workers',
      description: 'Number of data-loading processes.',
    },
    model_path: {
      name: 'Model Path',
      description: 'Checkpoint path relative to the input folder (predict mode).',
    },
  },
}
