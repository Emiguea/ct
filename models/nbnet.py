import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple, List
import math


class DirectionalConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        directions: int = 4
    ):
        super().__init__()
        self.directions = directions
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=1, bias=False)
            for _ in range(directions)
        ])
        
        self.direction_weights = nn.Parameter(torch.ones(directions) / directions)
        self._init_weights()
    
    def _init_weights(self):
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for i, conv in enumerate(self.convs):
            weight = torch.softmax(self.direction_weights, dim=0)[i]
            outputs.append(weight * conv(x))
        
        return sum(outputs)


class StripDetectionModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        features: int = 64
    ):
        super().__init__()
        
        self.horizontal_conv = nn.Sequential(
            nn.Conv2d(in_channels, features, (1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        
        self.vertical_conv = nn.Sequential(
            nn.Conv2d(in_channels, features, (5, 1), padding=(2, 0), bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, (3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        
        self.fusion = nn.Sequential(
            nn.Conv2d(features * 2, features, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_feat = self.horizontal_conv(x)
        v_feat = self.vertical_conv(x)
        
        combined = torch.cat([h_feat, v_feat], dim=1)
        mask = self.fusion(combined)
        
        return mask, combined


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        use_batchnorm: bool = True
    ):
        super().__init__()
        out_channels = out_channels or in_channels
        
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False))
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        
        self.convs = nn.Sequential(*layers)
        
        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.convs(x)
        return F.relu(out + residual)


class NBNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 64,
        num_blocks: int = 8,
        use_directional_conv: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_directional_conv = use_directional_conv
        
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1, bias=False),
            nn.ReLU(inplace=True)
        )
        
        self.strip_detector = StripDetectionModule(features, features)
        
        if use_directional_conv:
            self.directional_conv = DirectionalConv(features, features, directions=4)
        
        self.encoder_blocks = nn.ModuleList([
            ResidualBlock(features, features) for _ in range(num_blocks // 2)
        ])
        
        self.mid_conv = nn.Sequential(
            nn.Conv2d(features, features * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(inplace=True)
        )
        
        self.decoder_blocks = nn.ModuleList([
            ResidualBlock(features * 2, features * 2) for _ in range(num_blocks // 2)
        ])
        
        self.tail = nn.Sequential(
            nn.Conv2d(features * 2, features, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, out_channels, 3, padding=1, bias=False)
        )
        
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(features * 2 + 1, features, 1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shortcut = x
        
        x = self.head(x)
        
        strip_mask, strip_feat = self.strip_detector(x)
        
        if self.use_directional_conv:
            x = self.directional_conv(x)
        
        x = x * (1 + strip_mask)
        
        for block in self.encoder_blocks:
            x = block(x)
        
        x = self.mid_conv(x)
        
        for block in self.decoder_blocks:
            x = block(x)
        
        noise = self.tail(x)
        
        denoised = shortcut - noise
        
        return denoised, strip_mask


class NBNetLight(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 32,
        num_blocks: int = 4
    ):
        super().__init__()
        
        self.model = NBNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=features,
            num_blocks=num_blocks,
            use_directional_conv=False
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.model(x)


class NBNetInference:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        in_channels: int = 1,
        out_channels: int = 1,
        model_type: str = "full",
        features: int = 64,
        num_blocks: int = 8
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.model_type = model_type
        
        if model_type == "light":
            self.model = NBNetLight(
                in_channels=in_channels,
                out_channels=out_channels
            )
        else:
            self.model = NBNet(
                in_channels=in_channels,
                out_channels=out_channels,
                features=features,
                num_blocks=num_blocks,
                use_directional_conv=True
            )
        
        self.model.to(self.device)
        self.model.eval()
        
        if model_path and Path(model_path).exists():
            self.load_weights(model_path)
        else:
            print(f"Warning: Model weights not found at {model_path}. Using random initialization.")
            print("Please train the model or provide pre-trained weights.")
    
    def load_weights(self, model_path: str):
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['state_dict'], strict=False)
            elif 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
        
        print(f"NBNet weights loaded from: {model_path}")
    
    def preprocess(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            image = image.unsqueeze(0)
        
        if image.max() > 1.0:
            image = image / 255.0
        
        return image.to(self.device)
    
    def postprocess(self, output: torch.Tensor) -> torch.Tensor:
        output = torch.clamp(output, 0, 1)
        
        if output.dim() == 4:
            output = output.squeeze(0)
        
        return output
    
    @torch.no_grad()
    def denoise(self, image: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        original_shape = image.shape
        
        image = self.preprocess(image)
        
        denoised, strip_mask = self.model(image)
        
        denoised = self.postprocess(denoised)
        strip_mask = self.postprocess(strip_mask)
        
        if denoised.dim() == 3 and denoised.size(0) == 1:
            denoised = denoised.squeeze(0)
        
        if strip_mask.dim() == 3 and strip_mask.size(0) == 1:
            strip_mask = strip_mask.squeeze(0)
        
        strip_intensity = float(strip_mask.mean()) * 100.0
        
        metrics = {
            'device': str(self.device),
            'input_shape': tuple(original_shape),
            'output_shape': tuple(denoised.shape),
            'model_type': self.model_type,
            'detected_strip_intensity': strip_intensity,
            'method': 'nbnet_strip_removal'
        }
        
        return denoised, metrics
    
    @torch.no_grad()
    def denoise_with_padding(
        self, 
        image: torch.Tensor, 
        pad_size: int = 8
    ) -> Tuple[torch.Tensor, dict]:
        h, w = image.shape if image.dim() == 2 else image.shape[-2:]
        
        pad_h = ((h + pad_size - 1) // pad_size) * pad_size - h
        pad_w = ((w + pad_size - 1) // pad_size) * pad_size - w
        
        if image.dim() == 2:
            padded = F.pad(image.unsqueeze(0).unsqueeze(0), 
                          (0, pad_w, 0, pad_h), mode='reflect')
            padded = padded.squeeze(0).squeeze(0)
        else:
            padded = F.pad(image.unsqueeze(0), 
                          (0, pad_w, 0, pad_h), mode='reflect')
            padded = padded.squeeze(0)
        
        output, metrics = self.denoise(padded)
        
        if output.dim() == 2:
            output = output[:h, :w]
        else:
            output = output[:, :h, :w]
        
        metrics['padded_shape'] = tuple(padded.shape)
        metrics['final_shape'] = tuple(output.shape)
        
        return output, metrics


class N2NSelfSupervisedWrapper:
    def __init__(
        self,
        base_model: nn.Module,
        device: str = "cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.model = base_model.to(self.device)
        self.model.eval()
    
    def generate_noisy_pair(
        self, 
        image: torch.Tensor, 
        noise_std: float = 0.05
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        noise1 = torch.randn_like(image) * noise_std
        noise2 = torch.randn_like(image) * noise_std
        
        noisy1 = image + noise1
        noisy2 = image + noise2
        
        return torch.clamp(noisy1, 0, 1), torch.clamp(noisy2, 0, 1)
    
    @torch.no_grad()
    def self_supervised_denoise(
        self,
        image: torch.Tensor,
        num_iterations: int = 3,
        noise_std: float = 0.05
    ) -> Tuple[torch.Tensor, dict]:
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        
        image = image.to(self.device)
        
        outputs = []
        
        for _ in range(num_iterations):
            noisy1, noisy2 = self.generate_noisy_pair(image, noise_std)
            
            if hasattr(self.model, 'model'):
                if isinstance(self.model.model, NBNet):
                    denoised, _ = self.model(noisy1)
                elif isinstance(self.model.model, (FFDNet, CBDNet)):
                    if hasattr(self.model.model, 'sigma_map'):
                        denoised = self.model(noisy1, torch.full_like(noisy1[:, :1], noise_std))
                    else:
                        denoised, _ = self.model(noisy1)
                else:
                    denoised = self.model(noisy1)
            else:
                denoised = self.model(noisy1)
            
            outputs.append(denoised)
        
        denoised = torch.mean(torch.stack(outputs), dim=0)
        denoised = torch.clamp(denoised, 0, 1)
        
        metrics = {
            'method': 'n2n_self_supervised',
            'num_iterations': num_iterations,
            'noise_std': noise_std,
            'device': str(self.device)
        }
        
        return denoised, metrics
