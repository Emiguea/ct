import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
from datetime import datetime
import torch


@dataclass
class DICOMMetadata:
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_age: Optional[str] = None
    patient_sex: Optional[str] = None
    
    study_instance_uid: Optional[str] = None
    study_description: Optional[str] = None
    study_date: Optional[str] = None
    study_time: Optional[str] = None
    
    series_instance_uid: Optional[str] = None
    series_description: Optional[str] = None
    series_number: Optional[int] = None
    
    sop_instance_uid: Optional[str] = None
    instance_number: Optional[int] = None
    
    modality: Optional[str] = None
    body_part_examined: Optional[str] = None
    
    rows: Optional[int] = None
    columns: Optional[int] = None
    pixel_spacing: Optional[Tuple[float, float]] = None
    slice_thickness: Optional[float] = None
    
    window_center: Optional[Union[float, Tuple[float, ...]]] = None
    window_width: Optional[Union[float, Tuple[float, ...]]] = None
    
    rescale_slope: Optional[float] = None
    rescale_intercept: Optional[float] = None
    rescale_type: Optional[str] = None
    
    photometric_interpretation: Optional[str] = None
    bits_allocated: Optional[int] = None
    bits_stored: Optional[int] = None
    high_bit: Optional[int] = None
    pixel_representation: Optional[int] = None
    
    raw_tags: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        result = {}
        for key, value in self.__dict__.items():
            if value is not None:
                if isinstance(value, tuple):
                    result[key] = list(value)
                else:
                    result[key] = value
        return result
    
    def get_summary(self) -> str:
        lines = []
        if self.patient_name:
            lines.append(f"患者姓名: {self.patient_name}")
        if self.patient_id:
            lines.append(f"患者ID: {self.patient_id}")
        if self.patient_age:
            lines.append(f"年龄: {self.patient_age}")
        if self.patient_sex:
            lines.append(f"性别: {self.patient_sex}")
        
        if self.modality:
            lines.append(f"检查类型: {self.modality}")
        if self.body_part_examined:
            lines.append(f"检查部位: {self.body_part_examined}")
        if self.study_description:
            lines.append(f"检查描述: {self.study_description}")
        
        if self.rows and self.columns:
            lines.append(f"图像尺寸: {self.columns} x {self.rows}")
        if self.pixel_spacing:
            lines.append(f"像素间距: {self.pixel_spacing[0]:.4f} x {self.pixel_spacing[1]:.4f} mm")
        if self.slice_thickness:
            lines.append(f"层厚: {self.slice_thickness:.2f} mm")
        
        if self.window_center is not None and self.window_width is not None:
            wc = self.window_center[0] if isinstance(self.window_center, tuple) else self.window_center
            ww = self.window_width[0] if isinstance(self.window_width, tuple) else self.window_width
            lines.append(f"窗宽窗位: WW={ww:.0f}, WL={wc:.0f}")
        
        if self.study_date:
            try:
                date_str = datetime.strptime(self.study_date, "%Y%m%d").strftime("%Y-%m-%d")
                lines.append(f"检查日期: {date_str}")
            except:
                lines.append(f"检查日期: {self.study_date}")
        
        return "\n".join(lines)


class DICOMParser:
    PHOTOMETRIC_MONOCHROME1 = "MONOCHROME1"
    PHOTOMETRIC_MONOCHROME2 = "MONOCHROME2"
    PHOTOMETRIC_RGB = "RGB"
    PHOTOMETRIC_PALETTE = "PALETTE COLOR"
    PHOTOMETRIC_YBR_FULL = "YBR_FULL"
    PHOTOMETRIC_YBR_FULL_422 = "YBR_FULL_422"
    PHOTOMETRIC_YBR_PARTIAL_422 = "YBR_PARTIAL_422"
    PHOTOMETRIC_YBR_ICT = "YBR_ICT"
    PHOTOMETRIC_YBR_RCT = "YBR_RCT"
    
    @classmethod
    def parse_pixel_data(
        cls,
        ds,
        apply_windowing: bool = True,
        preferred_window: Optional[int] = 0
    ) -> Tuple[np.ndarray, DICOMMetadata]:
        metadata = cls._extract_metadata(ds)
        
        pixel_array = ds.pixel_array
        
        pixel_array = cls._apply_pixel_representation(
            pixel_array,
            metadata.pixel_representation,
            metadata.bits_stored,
            metadata.high_bit
        )
        
        pixel_array = cls._apply_photometric_interpretation(
            pixel_array,
            metadata.photometric_interpretation,
            ds
        )
        
        pixel_array = cls._apply_rescale(
            pixel_array,
            metadata.rescale_slope,
            metadata.rescale_intercept
        )
        
        if apply_windowing and metadata.window_center is not None and metadata.window_width is not None:
            pixel_array = cls._apply_windowing(
                pixel_array,
                metadata.window_center,
                metadata.window_width,
                preferred_window
            )
        
        pixel_array = cls._normalize_to_uint8(pixel_array)
        
        return pixel_array, metadata
    
    @classmethod
    def _extract_metadata(cls, ds) -> DICOMMetadata:
        metadata = DICOMMetadata()
        
        def get_attr(name, default=None):
            if hasattr(ds, name):
                attr = getattr(ds, name)
                if attr is not None and attr != "":
                    return attr
            return default
        
        metadata.patient_id = get_attr('PatientID')
        metadata.patient_name = str(get_attr('PatientName', '')) if get_attr('PatientName') else None
        metadata.patient_age = get_attr('PatientAge')
        metadata.patient_sex = get_attr('PatientSex')
        
        metadata.study_instance_uid = get_attr('StudyInstanceUID')
        metadata.study_description = get_attr('StudyDescription')
        metadata.study_date = get_attr('StudyDate')
        metadata.study_time = get_attr('StudyTime')
        
        metadata.series_instance_uid = get_attr('SeriesInstanceUID')
        metadata.series_description = get_attr('SeriesDescription')
        metadata.series_number = get_attr('SeriesNumber')
        
        metadata.sop_instance_uid = get_attr('SOPInstanceUID')
        metadata.instance_number = get_attr('InstanceNumber')
        
        metadata.modality = get_attr('Modality')
        metadata.body_part_examined = get_attr('BodyPartExamined')
        
        metadata.rows = get_attr('Rows')
        metadata.columns = get_attr('Columns')
        
        pixel_spacing = get_attr('PixelSpacing')
        if pixel_spacing is not None:
            if isinstance(pixel_spacing, (list, tuple)) and len(pixel_spacing) >= 2:
                metadata.pixel_spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]))
            elif hasattr(pixel_spacing, '__iter__'):
                ps_list = list(pixel_spacing)
                if len(ps_list) >= 2:
                    metadata.pixel_spacing = (float(ps_list[0]), float(ps_list[1]))
        
        metadata.slice_thickness = get_attr('SliceThickness')
        if metadata.slice_thickness is not None:
            metadata.slice_thickness = float(metadata.slice_thickness)
        
        window_center = get_attr('WindowCenter')
        window_width = get_attr('WindowWidth')
        
        if window_center is not None:
            if isinstance(window_center, (list, tuple)):
                metadata.window_center = tuple(float(x) for x in window_center)
            else:
                try:
                    metadata.window_center = float(window_center)
                except (ValueError, TypeError):
                    metadata.window_center = None
        
        if window_width is not None:
            if isinstance(window_width, (list, tuple)):
                metadata.window_width = tuple(float(x) for x in window_width)
            else:
                try:
                    metadata.window_width = float(window_width)
                except (ValueError, TypeError):
                    metadata.window_width = None
        
        rescale_slope = get_attr('RescaleSlope')
        rescale_intercept = get_attr('RescaleIntercept')
        metadata.rescale_type = get_attr('RescaleType')
        
        if rescale_slope is not None:
            try:
                metadata.rescale_slope = float(rescale_slope)
            except (ValueError, TypeError):
                metadata.rescale_slope = 1.0
        else:
            metadata.rescale_slope = 1.0
        
        if rescale_intercept is not None:
            try:
                metadata.rescale_intercept = float(rescale_intercept)
            except (ValueError, TypeError):
                metadata.rescale_intercept = 0.0
        else:
            metadata.rescale_intercept = 0.0
        
        metadata.photometric_interpretation = get_attr('PhotometricInterpretation')
        metadata.bits_allocated = get_attr('BitsAllocated')
        metadata.bits_stored = get_attr('BitsStored')
        metadata.high_bit = get_attr('HighBit')
        metadata.pixel_representation = get_attr('PixelRepresentation')
        
        metadata.raw_tags = {}
        important_tags = [
            'Manufacturer', 'ManufacturerModelName', 'InstitutionName',
            'KVP', 'ExposureTime', 'XRayTubeCurrent', 'FilterType'
        ]
        for tag in important_tags:
            value = get_attr(tag)
            if value is not None:
                metadata.raw_tags[tag] = str(value)
        
        return metadata
    
    @classmethod
    def _apply_pixel_representation(
        cls,
        pixel_array: np.ndarray,
        pixel_representation: Optional[int],
        bits_stored: Optional[int],
        high_bit: Optional[int]
    ) -> np.ndarray:
        if pixel_representation == 1 and bits_stored is not None:
            if pixel_array.dtype not in (np.int16, np.int32, np.int64):
                max_val = 2 ** bits_stored
                half_max = max_val // 2
                
                sign_mask = 1 << (bits_stored - 1) if bits_stored > 0 else 0
                
                pixel_array = pixel_array.astype(np.int32)
                
                sign_bits = (pixel_array & sign_mask) != 0
                pixel_array[sign_bits] = pixel_array[sign_bits] - (1 << bits_stored)
        
        return pixel_array
    
    @classmethod
    def _apply_photometric_interpretation(
        cls,
        pixel_array: np.ndarray,
        photometric_interpretation: Optional[str],
        ds
    ) -> np.ndarray:
        if photometric_interpretation is None:
            return pixel_array
        
        pi = photometric_interpretation.strip().upper()
        
        if pi == cls.PHOTOMETRIC_MONOCHROME1:
            max_val = pixel_array.max()
            if max_val > 0:
                pixel_array = max_val - pixel_array
        
        elif pi == cls.PHOTOMETRIC_RGB:
            if len(pixel_array.shape) == 3 and pixel_array.shape[2] == 3:
                pass
        
        elif pi == cls.PHOTOMETRIC_PALETTE:
            try:
                from pydicom.pixel_data_handlers.util import apply_color_lut
                pixel_array = apply_color_lut(pixel_array, ds)
            except Exception:
                pass
        
        elif pi in [cls.PHOTOMETRIC_YBR_FULL, cls.PHOTOMETRIC_YBR_FULL_422]:
            if len(pixel_array.shape) == 3 and pixel_array.shape[2] == 3:
                try:
                    from pydicom.pixel_data_handlers.util import convert_color_space
                    pixel_array = convert_color_space(pixel_array, 'YBR_FULL', 'RGB')
                except Exception:
                    pass
        
        return pixel_array
    
    @classmethod
    def _apply_rescale(
        cls,
        pixel_array: np.ndarray,
        rescale_slope: Optional[float],
        rescale_intercept: Optional[float]
    ) -> np.ndarray:
        slope = rescale_slope if rescale_slope is not None else 1.0
        intercept = rescale_intercept if rescale_intercept is not None else 0.0
        
        if slope != 1.0 or intercept != 0.0:
            pixel_array = pixel_array.astype(np.float64)
            pixel_array = pixel_array * slope + intercept
        
        return pixel_array
    
    @classmethod
    def _apply_windowing(
        cls,
        pixel_array: np.ndarray,
        window_center: Union[float, Tuple[float, ...]],
        window_width: Union[float, Tuple[float, ...]],
        preferred_window: int = 0
    ) -> np.ndarray:
        if isinstance(window_center, tuple):
            idx = min(preferred_window, len(window_center) - 1)
            wc = float(window_center[idx])
        else:
            wc = float(window_center)
        
        if isinstance(window_width, tuple):
            idx = min(preferred_window, len(window_width) - 1)
            ww = float(window_width[idx])
        else:
            ww = float(window_width)
        
        if ww <= 0:
            return pixel_array
        
        min_val = wc - ww / 2
        max_val = wc + ww / 2
        
        pixel_array = np.clip(pixel_array, min_val, max_val)
        
        return pixel_array
    
    @classmethod
    def _normalize_to_uint8(cls, pixel_array: np.ndarray) -> np.ndarray:
        if pixel_array.dtype == np.uint8:
            return pixel_array
        
        pixel_array = pixel_array.astype(np.float64)
        
        min_val = pixel_array.min()
        max_val = pixel_array.max()
        
        if max_val == min_val:
            return np.full_like(pixel_array, 128, dtype=np.uint8)
        
        pixel_array = (pixel_array - min_val) / (max_val - min_val) * 255
        pixel_array = np.clip(pixel_array, 0, 255)
        
        return pixel_array.astype(np.uint8)


@dataclass
class LoadResult:
    image: np.ndarray
    metadata: Optional[DICOMMetadata] = None
    is_dicom: bool = False
    
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.image.shape


class ImageLoader:
    SUPPORTED_FORMATS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.dcm'}
    
    @staticmethod
    def load_image(
        file_path: str,
        grayscale: bool = True,
        apply_dicom_windowing: bool = True
    ) -> LoadResult:
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if file_path.suffix.lower() == '.dcm':
            return ImageLoader._load_dicom(file_path, apply_windowing=apply_dicom_windowing)
        
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        image = cv2.imread(str(file_path), flag)
        
        if image is None:
            raise ValueError(f"Failed to load image: {file_path}. "
                           f"File may be corrupted or in an unsupported format.")
        
        return LoadResult(image=image, metadata=None, is_dicom=False)
    
    @staticmethod
    def _load_dicom(
        file_path: Path,
        apply_windowing: bool = True
    ) -> LoadResult:
        try:
            import pydicom
        except ImportError:
            raise ImportError(
                "pydicom is required to load DICOM files. "
                "Install with: pip install pydicom"
            )
        
        try:
            ds = pydicom.dcmread(str(file_path), force=True)
        except Exception as e:
            raise ValueError(f"Failed to read DICOM file: {file_path}. Error: {e}")
        
        if 'PixelData' not in ds:
            raise ValueError(f"DICOM file has no pixel data: {file_path}")
        
        try:
            image, metadata = DICOMParser.parse_pixel_data(
                ds,
                apply_windowing=apply_windowing
            )
        except Exception as e:
            raise ValueError(f"Failed to parse DICOM pixel data: {e}")
        
        return LoadResult(image=image, metadata=metadata, is_dicom=True)
    
    @staticmethod
    def load_and_extract_metadata(
        file_path: str,
        apply_dicom_windowing: bool = True
    ) -> Tuple[np.ndarray, Optional[DICOMMetadata]]:
        result = ImageLoader.load_image(
            file_path,
            grayscale=True,
            apply_dicom_windowing=apply_dicom_windowing
        )
        return result.image, result.metadata
    
    @staticmethod
    def is_dicom_file(file_path: str) -> bool:
        file_path = Path(file_path)
        
        if file_path.suffix.lower() == '.dcm':
            return True
        
        try:
            import pydicom
            pydicom.dcmread(str(file_path), stop_before_pixels=True, force=True)
            return True
        except Exception:
            return False
    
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
