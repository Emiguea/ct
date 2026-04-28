import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import torch


class ImageLoader:
    SUPPORTED_FORMATS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.dcm'}
    
    @staticmethod
    def load_image(file_path: str, grayscale: bool = True) -> np.ndarray:
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.dcm':
            return ImageLoader._load_dicom(file_path)
        
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        image = cv2.imread(str(file_path), flag)
        
        if image is None:
            raise ValueError(f"Failed to load image: {file_path}")
        
        return image
    
    @staticmethod
    def _load_dicom(file_path: Path) -> np.ndarray:
        try:
            import pydicom
            from pydicom.pixel_data_handlers.util import apply_modality_lut
            
            ds = pydicom.dcmread(str(file_path))
            image = ds.pixel_array
            
            if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
                image = image * ds.RescaleSlope + ds.RescaleIntercept
            
            image = apply_modality_lut(image, ds)
            
            image = ImageLoader._normalize_dicom(image, ds)
            
            return image.astype(np.uint8)
        except ImportError:
            raise ImportError("pydicom is required to load DICOM files. Install with: pip install pydicom")
    
    @staticmethod
    def _normalize_dicom(image: np.ndarray, ds) -> np.ndarray:
        if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
            window_center = ds.WindowCenter
            window_width = ds.WindowWidth
            
            if isinstance(window_center, list):
                window_center = window_center[0]
            if isinstance(window_width, list):
                window_width = window_width[0]
            
            min_val = window_center - window_width / 2
            max_val = window_center + window_width / 2
            
            image = np.clip(image, min_val, max_val)
            image = ((image - min_val) / (max_val - min_val) * 255)
        else:
            image_min = image.min()
            image_max = image.max()
            if image_max > image_min:
                image = ((image - image_min) / (image_max - image_min) * 255)
        
        return image
    
    @staticmethod
    def save_image(file_path: str, image: np.ndarray):
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        cv2.imwrite(str(file_path), image)


class TraditionalFilters:
    @staticmethod
    def gaussian_filter(image: np.ndarray, kernel_size: int = 5, sigma: float = 0) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    
    @staticmethod
    def median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        if kernel_size % 2 == 0:
            kernel_size += 1
        return cv2.medianBlur(image, kernel_size)
    
    @staticmethod
    def bilateral_filter(
        image: np.ndarray,
        d: int = 9,
        sigma_color: float = 75,
        sigma_space: float = 75
    ) -> np.ndarray:
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    
    @staticmethod
    def non_local_means(
        image: np.ndarray,
        h: float = 10,
        template_window_size: int = 7,
        search_window_size: int = 21
    ) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(
                image, None, h, h, template_window_size, search_window_size
            )
        else:
            return cv2.fastNlMeansDenoising(
                image, None, h, template_window_size, search_window_size
            )


class ImagePreprocessor:
    @staticmethod
    def normalize(image: np.ndarray, min_val: float = 0, max_val: float = 255) -> np.ndarray:
        img_min = image.min()
        img_max = image.max()
        
        if img_max == img_min:
            return np.full_like(image, (min_val + max_val) / 2, dtype=np.float32)
        
        normalized = (image - img_min) / (img_max - img_min)
        normalized = normalized * (max_val - min_val) + min_val
        
        return normalized.astype(np.float32)
    
    @staticmethod
    def resize(image: np.ndarray, max_size: int = 2048) -> np.ndarray:
        h, w = image.shape[:2]
        
        if max(h, w) <= max_size:
            return image
        
        scale = max_size / max(h, w)
        new_size = (int(w * scale), int(h * scale))
        
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    
    @staticmethod
    def clahe(
        image: np.ndarray,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8)
    ) -> np.ndarray:
        clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe_obj.apply(image)
    
    @staticmethod
    def unsharp_mask(
        image: np.ndarray,
        kernel_size: int = 5,
        sigma: float = 1.0,
        amount: float = 1.5,
        threshold: float = 0
    ) -> np.ndarray:
        if image.dtype != np.float32:
            image_float = image.astype(np.float32)
        else:
            image_float = image.copy()
        
        blurred = cv2.GaussianBlur(image_float, (kernel_size, kernel_size), sigma)
        
        sharpened = image_float + (image_float - blurred) * amount
        
        if threshold > 0:
            low_contrast_mask = np.absolute(image_float - blurred) < threshold
            sharpened[low_contrast_mask] = image_float[low_contrast_mask]
        
        return np.clip(sharpened, 0, 255).astype(image.dtype)
    
    @staticmethod
    def laplacian_sharpen(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        laplacian = cv2.Laplacian(image, cv2.CV_64F, ksize=kernel_size)
        laplacian = np.uint8(np.absolute(laplacian))
        
        sharpened = cv2.addWeighted(image, 1.0, laplacian, -0.5, 0)
        
        return np.clip(sharpened, 0, 255).astype(np.uint8)
    
    @staticmethod
    def adaptive_histogram_equalization(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            return cv2.equalizeHist(image)


class ImageComparator:
    @staticmethod
    def create_side_by_side(
        image1: np.ndarray,
        image2: np.ndarray,
        labels: Optional[Tuple[str, str]] = None,
        separator_width: int = 2
    ) -> np.ndarray:
        h1, w1 = image1.shape[:2]
        h2, w2 = image2.shape[:2]
        
        max_h = max(h1, h2)
        
        if h1 != max_h:
            image1 = ImageComparator._resize_to_height(image1, max_h)
        if h2 != max_h:
            image2 = ImageComparator._resize_to_height(image2, max_h)
        
        if len(image1.shape) == 2:
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2BGR)
        if len(image2.shape) == 2:
            image2 = cv2.cvtColor(image2, cv2.COLOR_GRAY2BGR)
        
        separator = np.full((max_h, separator_width, 3), 255, dtype=np.uint8)
        
        comparison = np.hstack([image1, separator, image2])
        
        if labels:
            comparison = ImageComparator._add_labels(comparison, labels, w1, separator_width)
        
        return comparison
    
    @staticmethod
    def _resize_to_height(image: np.ndarray, target_height: int) -> np.ndarray:
        h, w = image.shape[:2]
        scale = target_height / h
        new_w = int(w * scale)
        return cv2.resize(image, (new_w, target_height), interpolation=cv2.INTER_AREA)
    
    @staticmethod
    def _add_labels(
        image: np.ndarray,
        labels: Tuple[str, str],
        w1: int,
        separator_width: int
    ) -> np.ndarray:
        h, w = image.shape[:2]
        
        label_height = 40
        labeled_image = np.zeros((h + label_height, w, 3), dtype=np.uint8)
        labeled_image[label_height:, :] = image
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        font_thickness = 2
        font_color = (255, 255, 255)
        
        text_size1 = cv2.getTextSize(labels[0], font, font_scale, font_thickness)[0]
        text_x1 = (w1 - text_size1[0]) // 2
        text_y1 = (label_height + text_size1[1]) // 2
        
        cv2.putText(labeled_image, labels[0], (text_x1, text_y1),
                    font, font_scale, font_color, font_thickness)
        
        x2_start = w1 + separator_width + 1
        text_size2 = cv2.getTextSize(labels[1], font, font_scale, font_thickness)[0]
        text_x2 = x2_start + ((w - x2_start - text_size2[0]) // 2)
        text_y2 = text_y1
        
        cv2.putText(labeled_image, labels[1], (text_x2, text_y2),
                    font, font_scale, font_color, font_thickness)
        
        return labeled_image
    
    @staticmethod
    def create_slider_comparison(
        image1: np.ndarray,
        image2: np.ndarray,
        slider_pos: float = 0.5
    ) -> np.ndarray:
        h, w = image1.shape[:2]
        
        if image2.shape[:2] != (h, w):
            image2 = cv2.resize(image2, (w, h), interpolation=cv2.INTER_AREA)
        
        split_x = int(w * slider_pos)
        
        if len(image1.shape) == 2:
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2BGR)
        if len(image2.shape) == 2:
            image2 = cv2.cvtColor(image2, cv2.COLOR_GRAY2BGR)
        
        result = image1.copy()
        result[:, split_x:] = image2[:, split_x:]
        
        cv2.line(result, (split_x, 0), (split_x, h), (255, 255, 255), 2)
        
        return result


def numpy_to_torch(image: np.ndarray) -> torch.Tensor:
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    
    if len(image.shape) == 2:
        image = np.expand_dims(image, axis=0)
    
    return torch.from_numpy(image).float()


def torch_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.is_cuda:
        tensor = tensor.cpu()
    
    numpy_array = tensor.numpy()
    
    if numpy_array.ndim == 3:
        numpy_array = numpy_array.squeeze(0)
    
    if numpy_array.max() <= 1.0:
        numpy_array = (numpy_array * 255).astype(np.uint8)
    else:
        numpy_array = numpy_array.astype(np.uint8)
    
    return numpy_array
