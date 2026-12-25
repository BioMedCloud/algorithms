resnet50: {
  name: 'ResNet-50 眼底分类',
  params: {
    task: {
      name: '任务',
      description: 'dr_grading：糖网分级（标签0-4，或含 no/mild/moderate/severe/proliferative 的类别名，如四分类数据集，按严重程度排序）；disease_classification：按标签中的类别做疾病分类。',
    },
    mode: {
      name: '模式',
      description: 'train：训练新模型；predict：用输入文件夹中的 model_best.pth 进行预测。',
    },
    multi_label: {
      name: '多标签',
      description: '一张图可同时有多种疾病（仅用于疾病分类）。',
    },
    epochs: {
      name: '训练轮数',
      description: '最大训练轮数。',
    },
    batch_size: {
      name: '批大小',
      description: '每批图像数量，显存不足时调小。',
    },
    learning_rate: {
      name: '学习率',
      description: 'AdamW 峰值学习率。',
    },
    weight_decay: {
      name: '权重衰减',
      description: 'AdamW 权重衰减系数。',
    },
    image_size: {
      name: '输入尺寸',
      description: '输入网络的图像分辨率。',
      unit: '像素',
    },
    fundus_preprocess: {
      name: '眼底预处理',
      description: 'none：仅缩放；crop：去除黑边；ben_graham：去黑边并做局部颜色归一化。',
    },
    freeze_backbone_epochs: {
      name: '冻结主干轮数',
      description: '前N轮只训练分类头。',
    },
    class_weighting: {
      name: '类别加权',
      description: '按类别频率倒数对损失加权，缓解类别不平衡。',
    },
    label_smoothing: {
      name: '标签平滑',
      description: '单标签任务的标签平滑系数。',
    },
    early_stopping_patience: {
      name: '早停耐心',
      description: '验证集连续多少轮不提升则停止（0为关闭）。',
    },
    val_ratio: {
      name: '验证集比例',
      description: '输入未预先划分时的验证集比例。',
    },
    test_ratio: {
      name: '测试集比例',
      description: '输入未预先划分时的测试集比例。',
    },
    seed: {
      name: '随机种子',
      description: '数据划分与训练的随机种子。',
    },
    pretrained: {
      name: 'ImageNet预训练',
      description: '使用 ImageNet 预训练权重初始化。',
    },
    tta: {
      name: '测试时增强',
      description: '对原图和水平翻转图的预测取平均。',
    },
    threshold: {
      name: '判定阈值',
      description: '多标签预测的概率阈值。',
    },
    bootstrap: {
      name: 'Bootstrap次数',
      description: '计算95%置信区间的重采样次数（0为关闭）。',
    },
    gradcam_samples: {
      name: 'Grad-CAM样本数',
      description: '输出 Grad-CAM 热力图的测试图像数量。',
    },
    num_workers: {
      name: '数据加载进程数',
      description: '数据加载的并行进程数。',
    },
    model_path: {
      name: '模型路径',
      description: '预测模式下，相对输入文件夹的模型文件路径。',
    },
  },
}
