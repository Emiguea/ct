import cv2
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import json


def setup_logger(
    name: str = "ct_denoiser",
    log_level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def calculate_psnr(
    original: np.ndarray,
    denoised: np.ndarray,
    data_range: float = 255.0
) -> float:
    if original.shape != denoised.shape:
        raise ValueError(f"Images must have the same shape. Got {original.shape} and {denoised.shape}")
    
    if original.dtype != np.float64:
        original = original.astype(np.float64)
    if denoised.dtype != np.float64:
        denoised = denoised.astype(np.float64)
    
    mse = np.mean((original - denoised) ** 2)
    
    if mse == 0:
        return float('inf')
    
    psnr = 10 * np.log10((data_range ** 2) / mse)
    
    return float(psnr)


def calculate_ssim(
    original: np.ndarray,
    denoised: np.ndarray,
    data_range: float = 255.0,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03
) -> float:
    if original.shape != denoised.shape:
        raise ValueError(f"Images must have the same shape. Got {original.shape} and {denoised.shape}")
    
    if len(original.shape) == 3:
        original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    if len(denoised.shape) == 3:
        denoised = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    
    if original.dtype != np.float64:
        original = original.astype(np.float64)
    if denoised.dtype != np.float64:
        denoised = denoised.astype(np.float64)
    
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    
    from scipy.ndimage import uniform_filter
    
    window = np.ones((window_size, window_size), dtype=np.float64)
    window /= window.sum()
    
    mu1 = uniform_filter(original, size=window_size)
    mu2 = uniform_filter(denoised, size=window_size)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = uniform_filter(original ** 2, size=window_size) - mu1_sq
    sigma2_sq = uniform_filter(denoised ** 2, size=window_size) - mu2_sq
    sigma12 = uniform_filter(original * denoised, size=window_size) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
               ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    
    return float(ssim_map.mean())


def calculate_image_metrics(
    original: np.ndarray,
    denoised: np.ndarray,
    data_range: float = 255.0
) -> Dict[str, float]:
    psnr = calculate_psnr(original, denoised, data_range)
    
    try:
        ssim = calculate_ssim(original, denoised, data_range)
    except ImportError:
        ssim = float('nan')
    
    if original.dtype != np.float64:
        original_float = original.astype(np.float64)
    else:
        original_float = original
    
    if denoised.dtype != np.float64:
        denoised_float = denoised.astype(np.float64)
    else:
        denoised_float = denoised
    
    mse = float(np.mean((original_float - denoised_float) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(original_float - denoised_float)))
    
    return {
        'psnr': psnr,
        'ssim': ssim,
        'mse': mse,
        'rmse': rmse,
        'mae': mae
    }


def generate_output_filename(
    input_path: str,
    suffix: str = "denoised",
    extension: Optional[str] = None
) -> str:
    input_path = Path(input_path)
    stem = input_path.stem
    ext = extension if extension else input_path.suffix
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_name = f"{stem}_{suffix}_{timestamp}{ext}"
    
    return str(input_path.parent / new_name)


def ensure_dir(path: str) -> Path:
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def save_parameters_to_json(
    parameters: Dict[str, Any],
    output_path: str
):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(parameters, f, indent=2, ensure_ascii=False, default=str)


def load_parameters_from_json(input_path: str) -> Dict[str, Any]:
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


class AdaptiveNoiseEstimator:
    @staticmethod
    def estimate_noise_level(image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if gray.dtype != np.float32:
            gray = gray.astype(np.float32)
        
        m = gray.shape[0] // 8 * 8
        n = gray.shape[1] // 8 * 8
        
        if m < 8 or n < 8:
            return np.std(gray)
        
        gray = gray[:m, :n]
        
        M = 3
        N = 3
        sigma_sum = 0.0
        count = 0
        
        for i in range(M):
            for j in range(N):
                block = gray[i::M, j::N]
                sigma = AdaptiveNoiseEstimator._imdiffest(block)
                sigma_sum += sigma
                count += 1
        
        return sigma_sum / count if count > 0 else 0.0
    
    @staticmethod
    def _imdiffest(image: np.ndarray) -> float:
        h, w = image.shape
        
        if h < 2 or w < 2:
            return np.std(image)
        
        im_h = image[:-1, :] - image[1:, :]
        im_v = image[:, :-1] - image[:, 1:]
        
        im_h = im_h[:, :-1]
        im_v = im_v[:-1, :]
        
        sigma = np.sqrt((np.mean(im_h ** 2) + np.mean(im_v ** 2)) / 2.0)
        
        return sigma
    
    @staticmethod
    def estimate_from_laplacian(image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        laplacian = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
        return float(np.std(laplacian))


def get_supported_image_extensions() -> list:
    return ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.dcm']
