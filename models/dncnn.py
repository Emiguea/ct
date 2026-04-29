import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Tuple


class DnCNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        num_layers: int = 17,
        features: int = 64
    ):
        super(DnCNN, self).__init__()
        
        layers = []
        
        layers.append(nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False))
        layers.append(nn.ReLU(inplace=True))
        
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))
        
        layers.append(nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=False))
        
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        noise = self.net(x)
        return x - noise


class DnCNNInference:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        in_channels: int = 1,
        out_channels: int = 1,
        num_layers: int = 17,
        features: int = 64
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        
        self.model = DnCNN(
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            features=features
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
        
        print(f"Model weights loaded from: {model_path}")
    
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
        
        output = self.model(image)
        
        output = self.postprocess(output)
        
        if output.dim() == 3 and output.size(0) == 1:
            output = output.squeeze(0)
        
        if original_shape != output.shape:
            if len(original_shape) == 2 and output.dim() == 2:
                pass
            elif len(original_shape) == 3 and output.dim() == 3:
                if original_shape[0] == 1 and output.size(0) == 1:
                    pass
        
        metrics = {
            'device': str(self.device),
            'input_shape': tuple(original_shape),
            'output_shape': tuple(output.shape)
        }
        
        return output, metrics
    
    @torch.no_grad()
    def denoise_with_padding(self, image: torch.Tensor, pad_size: int = 10) -> Tuple[torch.Tensor, dict]:
        h, w = image.shape if image.dim() == 2 else image.shape[-2:]
        
        pad_h = ((h + pad_size - 1) // pad_size) * pad_size - h
        pad_w = ((w + pad_size - 1) // pad_size) * pad_size - w
        
        if image.dim() == 2:
            padded = torch.nn.functional.pad(image.unsqueeze(0).unsqueeze(0), 
                                              (0, pad_w, 0, pad_h), mode='reflect')
            padded = padded.squeeze(0).squeeze(0)
        else:
            padded = torch.nn.functional.pad(image.unsqueeze(0), 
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
