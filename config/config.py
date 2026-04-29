import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    device: str = "cuda"
    model_path: Optional[str] = None
    in_channels: int = 1
    out_channels: int = 1
    num_layers: int = 17
    features: int = 64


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
    
    def _init_paths(self):
        db_path = self.base_dir / self.database.db_path
        self.database.db_path = str(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        output_dir = self.base_dir / self.output.output_dir
        self.output.output_dir = str(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.model.model_path is None:
            default_model = self.base_dir / "models" / "weights" / "dncnn.pth"
            if default_model.exists():
                self.model.model_path = str(default_model)


config = Config()
