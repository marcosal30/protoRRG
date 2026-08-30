# features/resnet_features.py
"""
Simplified ResNet features for BLIP integration.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision.models as tv_models


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1
    num_layers = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4
    num_layers = 3

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet_features(nn.Module):
    """
    ResNet feature extractor (without avgpool and fc layers).
    """

    def __init__(self, block, layers, zero_init_residual=False):
        super(ResNet_features, self).__init__()

        self.inplanes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.block = block
        self.layers = layers
        self.layer1 = self._make_layer(block=block, planes=64, num_blocks=layers[0])
        self.layer2 = self._make_layer(block=block, planes=128, num_blocks=layers[1], stride=2)
        self.layer3 = self._make_layer(block=block, planes=256, num_blocks=layers[2], stride=2)
        self.layer4 = self._make_layer(block=block, planes=512, num_blocks=layers[3], stride=2)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, num_blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))

        self.inplanes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x

    def __repr__(self):
        return f'ResNet_features(block={self.block.__name__}, layers={self.layers})'


def resnet101_features(pretrained: bool = True, **kwargs):
    """
    Constructs a ResNet-101 feature extractor, ImageNet-pretrained by default.
    A later checkpoint load (Phase 0/1/2) overrides these weights.
    """
    model = ResNet_features(Bottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained:
        imagenet_sd = tv_models.resnet101(weights=tv_models.ResNet101_Weights.IMAGENET1K_V1).state_dict()
        imagenet_sd = {k: v for k, v in imagenet_sd.items() if not k.startswith("fc.")}
        model.load_state_dict(imagenet_sd)
    return model


def load_resnet_backbone_from_checkpoint(features_module, checkpoint_path, verbose=True):
    """
    Initialize a ResNet_features backbone from a BLIP_Decoder/blip_resnet-style
    checkpoint (visual_encoder.model.<idx>.* keys, Sequential layout), e.g. a
    Phase 0 decoder-warmup checkpoint.

    Mapping (blip_resnet's nn.Sequential index -> ResNet_features named layer):
        visual_encoder.model.0 -> conv1
        visual_encoder.model.1 -> bn1
        visual_encoder.model.2 -> relu   (no params)
        visual_encoder.model.3 -> maxpool (no params)
        visual_encoder.model.4 -> layer1
        visual_encoder.model.5 -> layer2
        visual_encoder.model.6 -> layer3
        visual_encoder.model.7 -> layer4
    """
    index_to_name = {
        "0": "conv1",
        "1": "bn1",
        "4": "layer1",
        "5": "layer2",
        "6": "layer3",
        "7": "layer4",
    }

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt

    converted = OrderedDict()
    for key, value in state_dict.items():
        if not key.startswith("visual_encoder.model."):
            continue
        suffix = key[len("visual_encoder.model."):]
        index, _, rest = suffix.partition(".")
        if index not in index_to_name:
            continue
        new_key = f"{index_to_name[index]}.{rest}" if rest else index_to_name[index]
        converted[new_key] = value

    missing, unexpected = features_module.load_state_dict(converted, strict=False)

    if verbose:
        print(f"[LOAD] ResNet backbone from custom checkpoint: {checkpoint_path}")
        print(f"[LOAD] backbone converted keys: {len(converted)}")
        print(f"[LOAD] backbone missing: {len(missing)}")
        print(f"[LOAD] backbone unexpected: {len(unexpected)}")

    return features_module


def resnet50_features(**kwargs):
    """Constructs a ResNet-50 feature extractor."""
    return ResNet_features(Bottleneck, [3, 4, 6, 3], **kwargs)


def resnet34_features(**kwargs):
    """Constructs a ResNet-34 feature extractor."""
    return ResNet_features(BasicBlock, [3, 4, 6, 3], **kwargs)


def resnet18_features(**kwargs):
    """Constructs a ResNet-18 feature extractor."""
    return ResNet_features(BasicBlock, [2, 2, 2, 2], **kwargs)
