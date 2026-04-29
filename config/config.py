import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any


MODEL_TYPES = {
    'dncnn': 'DnCNN - 基础去噪网络',
    'ffdnet': 'FFDNet - 噪声水平感知网络',
    'cbdnet': 'CBDNet - 盲去噪网络（含噪声估计）',
    'swinir': 'SwinIR - 全局注意力网络',
    'nbnet': 'NBNet - 条纹伪影去除网络'
}


@dataclass
class ModelConfig:
    device: str = "cuda"
    model_type: str = "dncnn"
    model_path: Optional[str] = None
    in_channels: int = 1
    out_channels: int = 1
    
    dncnn_num_layers: int = 17
    dncnn_features: int = 64
    
    ffdnet_num_layers: int = 17
    ffdnet_features: int = 64
    ffdnet_downsample: int = 2
    ffdnet_sigma: float = 25.0
    
    cbdnet_denoise_features: int = 64
    cbdnet_denoise_layers: int = 17
    cbdnet_estimate_features: int = 64
    cbdnet_estimate_layers: int = 5
    
    swinir_model_type: str = "light"
    swinir_embed_dim: int = 60
    swinir_depths: tuple = (6, 6)
    swinir_num_heads: tuple = (6, 6)
    swinir_window_size: int = 8
    swinir_img_size: int = 128
    
    nbnet_model_type: str = "full"
    nbnet_features: int = 64
    nbnet_num_blocks: int = 8
    nbnet_use_directional_conv: bool = True
    
    use_n2n_self_supervised: bool = False
    n2n_num_iterations: int = 3
    n2n_noise_std: float = 0.05


@dataclass
class ImageConfig:
    max_size: int = 2048
    supported_formats: tuple = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm")


@dataclass
class DatabaseConfig:
    db_path: str = "data/records.db"


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    save_processed: bool = True
    save_comparison: bool = True


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.model = ModelConfig()
        self.image = ImageConfig()
        self.database = DatabaseConfig()
        self.output = OutputConfig()
        
        self._init_paths()
    
    def _get_default_model_path(self, model_type: str) -> Path:
        model_filenames = {
            'dncnn': 'dncnn.pth',
            'ffdnet': 'ffdnet.pth',
            'cbdnet': 'cbdnet.pth',
            'swinir': 'swinir.pth',
            'nbnet': 'nbnet.pth'
        }
        filename = model_filenames.get(model_type, 'dncnn.pth')
        return self.base_dir / "models" / "weights" / filename
    
    def _init_paths(self):
        db_path = self.base_dir / self.database.db_path
        self.database.db_path = str(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        output_dir = self.base_dir / self.output.output_dir
        self.output.output_dir = str(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        weights_dir = self.base_dir / "models" / "weights"
        weights_dir.mkdir(parents=True, exist_ok=True)
        
        if self.model.model_path is None:
            default_model = self._get_default_model_path(self.model.model_type)
            if default_model.exists():
                self.model.model_path = str(default_model)
    
    def set_model_type(self, model_type: str):
        if model_type not in MODEL_TYPES:
            raise ValueError(f"Unknown model type: {model_type}. Available: {list(MODEL_TYPES.keys())}")
        
        self.model.model_type = model_type
        
        new_model_path = self._get_default_model_path(model_type)
        if new_model_path.exists():
            self.model.model_path = str(new_model_path)
        else:
            self.model.model_path = None


config = Config()
