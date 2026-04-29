import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple, List


class FFDNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_layers: int = 17,
        features: int = 64,
        downsample: int = 2
    ):
        super(FFDNet, self).__init__()
        
        self.downsample = downsample
        self.in_channels = in_channels
        
        total_in_channels = in_channels + 1
        
        layers = []
        
        layers.append(nn.Conv2d(total_in_channels, features, kernel_size=3, padding=1, bias=False))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        
        layers.append(nn.Conv2d(features, in_channels, kernel_size=3, padding=1, bias=False))
        
        self.net = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor, sigma_map: torch.Tensor) -> torch.Tensor:
        noise = self._forward_impl(x, sigma_map)
        return x - noise
    
    def _forward_impl(self, x: torch.Tensor, sigma_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        if self.downsample > 1:
            x = self._pixel_unshuffle(x, self.downsample)
            sigma_map = self._pixel_unshuffle(sigma_map, self.downsample)
        
        x_with_sigma = torch.cat([x, sigma_map], dim=1)
        
        noise = self.net(x_with_sigma)
        
        if self.downsample > 1:
            noise = F.pixel_shuffle(noise, self.downsample)
        
        return noise
    
    @staticmethod
    def _pixel_unshuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
        b, c, h, w = x.shape
        new_h, new_w = h // scale, w // scale
        
        x = x.view(b, c, new_h, scale, new_w, scale)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(b, c * scale * scale, new_h, new_w)
        
        return x


class FFDNetInference:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        in_channels: int = 1,
        out_channels: int = 1,
        num_layers: int = 17,
        features: int = 64,
        downsample: int = 2,
        sigma: float = 25.0
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.sigma = sigma
        
        self.model = FFDNet(
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            features=features,
            downsample=downsample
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
                self.model.load_state_dict(checkpoint['state_dict'])
            elif 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
        else:
            self.model.load_state_dict(checkpoint)
        
        print(f"FFDNet weights loaded from: {model_path}")
    
    def set_sigma(self, sigma: float):
        self.sigma = sigma
    
    def _create_sigma_map(self, image: torch.Tensor, sigma: float) -> torch.Tensor:
        b, c, h, w = image.shape
        sigma_map = torch.full((b, 1, h, w), sigma / 255.0, dtype=image.dtype, device=image.device)
        return sigma_map
    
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
    def denoise(
        self, 
        image: torch.Tensor, 
        sigma: Optional[float] = None
    ) -> Tuple[torch.Tensor, dict]:
        if sigma is None:
            sigma = self.sigma
        
        original_shape = image.shape
        
        image = self.preprocess(image)
        sigma_map = self._create_sigma_map(image, sigma)
        
        output = self.model(image, sigma_map)
        
        output = self.postprocess(output)
        
        if output.dim() == 3 and output.size(0) == 1:
            output = output.squeeze(0)
        
        metrics = {
            'device': str(self.device),
            'input_shape': tuple(original_shape),
            'output_shape': tuple(output.shape),
            'sigma': sigma
        }
        
        return output, metrics
    
    @torch.no_grad()
    def denoise_with_padding(
        self, 
        image: torch.Tensor, 
        pad_size: int = 10,
        sigma: Optional[float] = None
    ) -> Tuple[torch.Tensor, dict]:
        if sigma is None:
            sigma = self.sigma
        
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
        
        output, metrics = self.denoise(padded, sigma)
        
        if output.dim() == 2:
            output = output[:h, :w]
        else:
            output = output[:, :h, :w]
        
        metrics['padded_shape'] = tuple(padded.shape)
        metrics['final_shape'] = tuple(output.shape)
        
        return output, metrics
    
    @torch.no_grad()
    def denoise_adaptive(
        self,
        image: torch.Tensor,
        noise_estimator,
        pad_size: int = 10
    ) -> Tuple[torch.Tensor, dict]:
        import numpy as np
        from utils.preprocessing import torch_to_numpy, numpy_to_torch
        
        image_np = torch_to_numpy(image) if isinstance(image, torch.Tensor) else image
        
        noise_level = noise_estimator.estimate_noise_level(image_np)
        
        sigma = noise_level * 255.0
        
        return self.denoise_with_padding(image, pad_size=pad_size, sigma=sigma)
