import torch
from torchvision.models.detection import ssd300_vgg16, SSD300_VGG16_Weights
from torchvision.models.detection.ssd import SSDHead


def build_model(model_config, pretrained_backbone_override=None):
    pretrained = pretrained_backbone_override is None and model_config.get("pretrained_detection", True)
    options = dict(score_thresh=float(model_config.get("score_thresh", 0.001)),
                   nms_thresh=float(model_config.get("nms_thresh", 0.55)),
                   detections_per_img=int(model_config.get("detections_per_img", 300)))
    if not pretrained:
        return ssd300_vgg16(weights=None, weights_backbone=None, num_classes=2, **options)
    model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1, **options)
    channels = [layer.in_channels for layer in model.head.classification_head.module_list]
    head = SSDHead(channels, model.anchor_generator.num_anchors_per_location(), 2)
    state = head.state_dict()
    compatible = {k: v for k, v in model.head.state_dict().items() if v.shape == state[k].shape}
    head.load_state_dict(compatible, strict=False)
    model.head = head
    return model
