import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple, List


class NoiseEstimationNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        features: int = 64,
        num_layers: int = 5
    ):
        super(NoiseEstimationNet, self).__init__()
        
        layers = []
        
        layers.append(nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=True))
        layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=True))
            layers.append(nn.LeakyReLU(0.1, inplace=True))
        
        layers.append(nn.Conv2d(features, in_channels, kernel_size=3, padding=1, bias=True))
        
        self.net = nn.Sequential(*layers)
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenoisingNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        features: int = 64,
        num_layers: int = 17
    ):
        super(DenoisingNet, self).__init__()
        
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
    
    def forward(self, x: torch.Tensor, noise_map: torch.Tensor) -> torch.Tensor:
        x_with_noise = torch.cat([x, noise_map], dim=1)
        noise = self.net(x_with_noise)
        return x - noise


class CBDNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        denoise_features: int = 64,
        denoise_layers: int = 17,
        estimate_features: int = 64,
        estimate_layers: int = 5
    ):
        super(CBDNet, self).__init__()
        
        self.noise_estimator = NoiseEstimationNet(
            in_channels=in_channels,
            features=estimate_features,
            num_layers=estimate_layers
        )
        
        self.denoiser = DenoisingNet(
            in_channels=in_channels,
            out_channels=out_channels,
            features=denoise_features,
            num_layers=denoise_layers
        )
        
        self.in_channels = in_channels
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        noise_map = self.noise_estimator(x)
        noise_map = F.relu(noise_map)
        
        denoised = self.denoiser(x, noise_map)
        
        return denoised, noise_map
    
    def estimate_noise(self, x: torch.Tensor) -> torch.Tensor:
        noise_map = self.noise_estimator(x)
        noise_map = F.relu(noise_map)
        return noise_map


class CBDNetInference:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        in_channels: int = 1,
        out_channels: int = 1,
        denoise_features: int = 64,
        denoise_layers: int = 17,
        estimate_features: int = 64,
        estimate_layers: int = 5
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        
        self.model = CBDNet(
            in_channels=in_channels,
            out_channels=out_channels,
            denoise_features=denoise_features,
            denoise_layers=denoise_layers,
            estimate_features=estimate_features,
            estimate_layers=estimate_layers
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
            elif 'noise_estimator' in checkpoint or 'denoiser' in checkpoint:
                new_state_dict = {}
                for k, v in checkpoint.items():
                    if k.startswith('noise_estimator.') or k.startswith('denoiser.'):
                        new_state_dict[k] = v
                    else:
                        if 'estimator' in k:
                            new_state_dict['noise_estimator.' + k] = v
                        elif 'denoise' in k:
                            new_state_dict['denoiser.' + k] = v
                if new_state_dict:
                    self.model.load_state_dict(new_state_dict, strict=False)
                else:
                    self.model.load_state_dict(checkpoint, strict=False)
            else:
                self.model.load_state_dict(checkpoint, strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
        
        print(f"CBDNet weights loaded from: {model_path}")
    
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
    def estimate_noise_map(self, image: torch.Tensor) -> torch.Tensor:
        image = self.preprocess(image)
        noise_map = self.model.estimate_noise(image)
        return noise_map
    
    @torch.no_grad()
    def denoise(self, image: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        original_shape = image.shape
        
        image = self.preprocess(image)
        
        denoised, noise_map = self.model(image)
        
        denoised = self.postprocess(denoised)
        noise_map = self.postprocess(noise_map)
        
        if denoised.dim() == 3 and denoised.size(0) == 1:
            denoised = denoised.squeeze(0)
        
        if noise_map.dim() == 3 and noise_map.size(0) == 1:
            noise_map = noise_map.squeeze(0)
        
        avg_noise = float(noise_map.mean()) * 255.0
        
        metrics = {
            'device': str(self.device),
            'input_shape': tuple(original_shape),
            'output_shape': tuple(denoised.shape),
            'estimated_noise_level': avg_noise,
            'method': 'cbdnet_blind'
        }
        
        return denoised, metrics
    
    @torch.no_grad()
    def denoise_with_padding(
        self, 
        image: torch.Tensor, 
        pad_size: int = 10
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
