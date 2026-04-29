import time
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
import torch

from models.dncnn import DnCNNInference
from models.ffdnet import FFDNetInference
from models.cbdnet import CBDNetInference
from models.swinir import SwinIRInference
from models.nbnet import NBNetInference, N2NSelfSupervisedWrapper
from utils.preprocessing import (
    ImageLoader,
    TraditionalFilters,
    ImagePreprocessor,
    ImageComparator,
    numpy_to_torch,
    torch_to_numpy
)
from utils.helpers import (
    calculate_image_metrics,
    generate_output_filename,
    AdaptiveNoiseEstimator,
    setup_logger
)
from utils.database import DatabaseManager, ProcessingMethod


logger = setup_logger("ct_denoiser")


ModelInferenceType = Union[
    DnCNNInference, 
    FFDNetInference, 
    CBDNetInference, 
    SwinIRInference, 
    NBNetInference
]


DEEP_LEARNING_METHODS = ['dncnn', 'ffdnet', 'cbdnet', 'swinir', 'nbnet']
TRADITIONAL_METHODS = ['gaussian', 'median', 'bilateral', 'nlm']
ALL_METHODS = DEEP_LEARNING_METHODS + TRADITIONAL_METHODS


class ModelFactory:
    @staticmethod
    def create_model(
        method: str,
        model_path: Optional[str] = None,
        device: str = "cuda",
        config: Optional[Dict[str, Any]] = None
    ) -> ModelInferenceType:
        config = config or {}
        
        if method == "dncnn":
            return DnCNNInference(
                model_path=model_path,
                device=device,
                in_channels=config.get('in_channels', 1),
                out_channels=config.get('out_channels', 1),
                num_layers=config.get('dncnn_num_layers', 17),
                features=config.get('dncnn_features', 64)
            )
        
        elif method == "ffdnet":
            return FFDNetInference(
                model_path=model_path,
                device=device,
                in_channels=config.get('in_channels', 1),
                out_channels=config.get('out_channels', 1),
                num_layers=config.get('ffdnet_num_layers', 17),
                features=config.get('ffdnet_features', 64),
                downsample=config.get('ffdnet_downsample', 2),
                sigma=config.get('ffdnet_sigma', 25.0)
            )
        
        elif method == "cbdnet":
            return CBDNetInference(
                model_path=model_path,
                device=device,
                in_channels=config.get('in_channels', 1),
                out_channels=config.get('out_channels', 1),
                denoise_features=config.get('cbdnet_denoise_features', 64),
                denoise_layers=config.get('cbdnet_denoise_layers', 17),
                estimate_features=config.get('cbdnet_estimate_features', 64),
                estimate_layers=config.get('cbdnet_estimate_layers', 5)
            )
        
        elif method == "swinir":
            return SwinIRInference(
                model_path=model_path,
                device=device,
                in_channels=config.get('in_channels', 1),
                out_channels=config.get('out_channels', 1),
                model_type=config.get('swinir_model_type', 'light'),
                img_size=config.get('swinir_img_size', 128)
            )
        
        elif method == "nbnet":
            return NBNetInference(
                model_path=model_path,
                device=device,
                in_channels=config.get('in_channels', 1),
                out_channels=config.get('out_channels', 1),
                model_type=config.get('nbnet_model_type', 'full'),
                features=config.get('nbnet_features', 64),
                num_blocks=config.get('nbnet_num_blocks', 8)
            )
        
        else:
            raise ValueError(f"Unknown model type: {method}")


class DenoisingPipeline:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        db_path: Optional[str] = None,
        default_method: str = "dncnn",
        config: Optional[Dict[str, Any]] = None
    ):
        self.model_path = model_path
        self.device = device
        self.default_method = default_method
        self.config = config or {}
        
        self.denoisers: Dict[str, ModelInferenceType] = {}
        self.db_manager: Optional[DatabaseManager] = None
        
        if db_path:
            self.db_manager = DatabaseManager(db_path)
        
        self._init_default_model()
    
    def _init_default_model(self):
        if self.default_method in DEEP_LEARNING_METHODS:
            try:
                self.denoisers[self.default_method] = ModelFactory.create_model(
                    method=self.default_method,
                    model_path=self.model_path,
                    device=self.device,
                    config=self.config
                )
                logger.info(f"Default model ({self.default_method}) initialized on {self.device}")
            except Exception as e:
                logger.warning(f"Failed to initialize default model ({self.default_method}): {e}")
                logger.warning("Traditional methods will still be available")
    
    def get_or_create_denoiser(self, method: str) -> Optional[ModelInferenceType]:
        if method not in DEEP_LEARNING_METHODS:
            return None
        
        if method in self.denoisers:
            return self.denoisers[method]
        
        try:
            model_path = self._get_model_path_for_method(method)
            denoiser = ModelFactory.create_model(
                method=method,
                model_path=model_path,
                device=self.device,
                config=self.config
            )
            self.denoisers[method] = denoiser
            logger.info(f"Model ({method}) initialized on {self.device}")
            return denoiser
        except Exception as e:
            logger.warning(f"Failed to initialize model ({method}): {e}")
            return None
    
    def _get_model_path_for_method(self, method: str) -> Optional[str]:
        if self.model_path:
            return self.model_path
        
        if self.config and 'model_paths' in self.config:
            return self.config['model_paths'].get(method)
        
        return None
    
    def process_image(
        self,
        input_path: str,
        method: str = "dncnn",
        apply_sharpen: bool = False,
        sharpen_amount: float = 1.5,
        apply_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        save_output: bool = True,
        output_dir: Optional[str] = None,
        reference_image_path: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        start_time = time.time()
        
        logger.info(f"Processing image: {input_path}")
        logger.info(f"Method: {method}")
        
        load_result = ImageLoader.load_image(input_path, grayscale=True)
        image = load_result.image
        input_shape = image.shape
        logger.info(f"Input image shape: {input_shape}")
        if load_result.is_dicom:
            logger.info("Input is a DICOM file")
        
        noise_level = AdaptiveNoiseEstimator.estimate_noise_level(image)
        logger.info(f"Estimated noise level: {noise_level:.2f}")
        
        preprocessed = image.copy()
        if apply_clahe:
            preprocessed = ImagePreprocessor.clahe(
                preprocessed,
                clip_limit=clahe_clip_limit
            )
        
        if method == "dncnn":
            denoised, metrics = self._denoise_dncnn(preprocessed, **kwargs)
        elif method == "ffdnet":
            denoised, metrics = self._denoise_ffdnet(preprocessed, noise_level, **kwargs)
        elif method == "cbdnet":
            denoised, metrics = self._denoise_cbdnet(preprocessed, **kwargs)
        elif method == "swinir":
            denoised, metrics = self._denoise_swinir(preprocessed, **kwargs)
        elif method == "nbnet":
            denoised, metrics = self._denoise_nbnet(preprocessed, **kwargs)
        elif method == "gaussian":
            denoised = TraditionalFilters.gaussian_filter(
                preprocessed,
                kernel_size=kwargs.get('kernel_size', 5),
                sigma=kwargs.get('sigma', 0)
            )
            metrics = {'method': 'gaussian'}
        elif method == "median":
            denoised = TraditionalFilters.median_filter(
                preprocessed,
                kernel_size=kwargs.get('kernel_size', 5)
            )
            metrics = {'method': 'median'}
        elif method == "bilateral":
            denoised = TraditionalFilters.bilateral_filter(
                preprocessed,
                d=kwargs.get('d', 9),
                sigma_color=kwargs.get('sigma_color', 75),
                sigma_space=kwargs.get('sigma_space', 75)
            )
            metrics = {'method': 'bilateral'}
        elif method == "nlm":
            denoised = TraditionalFilters.non_local_means(
                preprocessed,
                h=kwargs.get('h', 10),
                template_window_size=kwargs.get('template_window_size', 7),
                search_window_size=kwargs.get('search_window_size', 21)
            )
            metrics = {'method': 'nlm'}
        else:
            raise ValueError(f"Unknown method: {method}")
        
        if apply_sharpen:
            denoised = ImagePreprocessor.unsharp_mask(
                denoised,
                amount=sharpen_amount
            )
        
        processing_time = time.time() - start_time
        logger.info(f"Processing time: {processing_time:.3f}s")
        
        quality_metrics = None
        if reference_image_path:
            try:
                ref_result = ImageLoader.load_image(reference_image_path, grayscale=True)
                reference = ref_result.image
                if reference.shape == denoised.shape:
                    quality_metrics = calculate_image_metrics(reference, denoised)
                    logger.info(f"PSNR: {quality_metrics['psnr']:.2f} dB")
                    logger.info(f"SSIM: {quality_metrics['ssim']:.4f}")
            except Exception as e:
                logger.warning(f"Failed to calculate quality metrics: {e}")
        
        output_path = None
        comparison_path = None
        
        if save_output and output_dir:
            output_dir_path = Path(output_dir)
            output_dir_path.mkdir(parents=True, exist_ok=True)
            
            output_filename = generate_output_filename(
                input_path, suffix=f"{method}_denoised")
            output_path = str(output_dir_path / Path(output_filename).name)
            ImageLoader.save_image(output_path, denoised)
            logger.info(f"Saved output to: {output_path}")
            
            comparison = ImageComparator.create_side_by_side(
                image, denoised,
                labels=("Original", f"Denoised ({method.upper()})")
            )
            comparison_filename = generate_output_filename(
                input_path, suffix=f"{method}_comparison")
            comparison_path = str(output_dir_path / Path(comparison_filename).name)
            ImageLoader.save_image(comparison_path, comparison)
            logger.info(f"Saved comparison to: {comparison_path}")
        
        parameters = {
            'method': method,
            'apply_sharpen': apply_sharpen,
            'sharpen_amount': sharpen_amount,
            'apply_clahe': apply_clahe,
            'clahe_clip_limit': clahe_clip_limit,
            'noise_level': noise_level,
            **kwargs
        }
        
        if self.db_manager:
            record_id = self.db_manager.add_record(
                input_path=input_path,
                method=method,
                parameters=parameters,
                input_shape=input_shape,
                output_shape=denoised.shape,
                processing_time=processing_time,
                output_path=output_path,
                comparison_path=comparison_path
            )
            logger.info(f"Saved record to database: ID {record_id}")
        
        result = {
            'original': image,
            'denoised': denoised,
            'input_path': input_path,
            'output_path': output_path,
            'comparison_path': comparison_path,
            'method': method,
            'parameters': parameters,
            'input_shape': input_shape,
            'output_shape': denoised.shape,
            'processing_time': processing_time,
            'noise_level': noise_level,
            'metrics': metrics,
            'quality_metrics': quality_metrics
        }
        
        return result
    
    def _denoise_dncnn(
        self,
        image: np.ndarray,
        use_padding: bool = True,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        denoiser = self.get_or_create_denoiser("dncnn")
        if denoiser is None:
            raise RuntimeError("DnCNN model is not initialized")
        
        torch_image = numpy_to_torch(image)
        
        if use_padding:
            output, metrics = denoiser.denoise_with_padding(torch_image)
        else:
            output, metrics = denoiser.denoise(torch_image)
        
        denoised_np = torch_to_numpy(output)
        
        return denoised_np, metrics
    
    def _denoise_ffdnet(
        self,
        image: np.ndarray,
        noise_level: float,
        use_padding: bool = True,
        sigma: Optional[float] = None,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        denoiser = self.get_or_create_denoiser("ffdnet")
        if denoiser is None:
            raise RuntimeError("FFDNet model is not initialized")
        
        if sigma is None:
            sigma = noise_level * 255.0
        
        torch_image = numpy_to_torch(image)
        
        if use_padding:
            output, metrics = denoiser.denoise_with_padding(torch_image, sigma=sigma)
        else:
            output, metrics = denoiser.denoise(torch_image, sigma=sigma)
        
        denoised_np = torch_to_numpy(output)
        
        return denoised_np, metrics
    
    def _denoise_cbdnet(
        self,
        image: np.ndarray,
        use_padding: bool = True,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        denoiser = self.get_or_create_denoiser("cbdnet")
        if denoiser is None:
            raise RuntimeError("CBDNet model is not initialized")
        
        torch_image = numpy_to_torch(image)
        
        if use_padding:
            output, metrics = denoiser.denoise_with_padding(torch_image)
        else:
            output, metrics = denoiser.denoise(torch_image)
        
        denoised_np = torch_to_numpy(output)
        
        return denoised_np, metrics
    
    def _denoise_swinir(
        self,
        image: np.ndarray,
        use_padding: bool = True,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        denoiser = self.get_or_create_denoiser("swinir")
        if denoiser is None:
            raise RuntimeError("SwinIR model is not initialized")
        
        torch_image = numpy_to_torch(image)
        
        if use_padding:
            output, metrics = denoiser.denoise_with_padding(torch_image, pad_size=8)
        else:
            output, metrics = denoiser.denoise(torch_image)
        
        denoised_np = torch_to_numpy(output)
        
        return denoised_np, metrics
    
    def _denoise_nbnet(
        self,
        image: np.ndarray,
        use_padding: bool = True,
        use_n2n: bool = False,
        n2n_iterations: int = 3,
        n2n_noise_std: float = 0.05,
        **kwargs
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        denoiser = self.get_or_create_denoiser("nbnet")
        if denoiser is None:
            raise RuntimeError("NBNet model is not initialized")
        
        torch_image = numpy_to_torch(image)
        
        if use_n2n:
            n2n_wrapper = N2NSelfSupervisedWrapper(denoiser.model, device=self.device)
            output, metrics = n2n_wrapper.self_supervised_denoise(
                torch_image,
                num_iterations=n2n_iterations,
                noise_std=n2n_noise_std
            )
            if use_padding:
                pass
        else:
            if use_padding:
                output, metrics = denoiser.denoise_with_padding(torch_image, pad_size=8)
            else:
                output, metrics = denoiser.denoise(torch_image)
        
        denoised_np = torch_to_numpy(output)
        
        return denoised_np, metrics
    
    def compare_methods(
        self,
        input_path: str,
        methods: list = None,
        output_dir: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Dict[str, Any]]:
        if methods is None:
            methods = ['dncnn', 'ffdnet', 'cbdnet', 'swinir', 'nbnet', 'gaussian', 'median', 'bilateral', 'nlm']
        
        results = {}
        
        for method in methods:
            try:
                logger.info(f"Comparing method: {method}")
                result = self.process_image(
                    input_path=input_path,
                    method=method,
                    save_output=False,
                    output_dir=output_dir,
                    **kwargs
                )
                results[method] = result
            except Exception as e:
                logger.error(f"Error with method {method}: {e}")
                results[method] = {'error': str(e)}
        
        return results
    
    def get_available_methods(self) -> Dict[str, str]:
        method_descriptions = {
            'dncnn': 'DnCNN - 基础深度学习去噪网络',
            'ffdnet': 'FFDNet - 噪声水平感知网络（支持多种噪声）',
            'cbdnet': 'CBDNet - 盲去噪网络（自动估计噪声）',
            'swinir': 'SwinIR - 全局注意力网络（保留边缘细节）',
            'nbnet': 'NBNet - 条纹伪影去除网络（CT专用）',
            'gaussian': '高斯滤波 - 传统方法',
            'median': '中值滤波 - 传统方法',
            'bilateral': '双边滤波 - 传统方法',
            'nlm': '非局部均值 - 传统方法'
        }
        return method_descriptions
    
    def get_processing_history(
        self,
        limit: int = 100,
        method: Optional[str] = None
    ) -> list:
        if self.db_manager is None:
            logger.warning("Database not initialized")
            return []
        
        records = self.db_manager.get_all_records(limit=limit, method=method)
        
        return [
            {
                'id': r.id,
                'input_path': r.input_path,
                'output_path': r.output_path,
                'method': r.method,
                'parameters': r.parameters,
                'processing_time': r.processing_time,
                'created_at': r.created_at
            }
            for r in records
        ]
    
    def load_parameters_from_history(self, record_id: int) -> Optional[Dict[str, Any]]:
        if self.db_manager is None:
            logger.warning("Database not initialized")
            return None
        
        record = self.db_manager.get_record(record_id)
        if record is None:
            logger.warning(f"Record not found: {record_id}")
            return None
        
        return record.parameters
Record not found: {record_id}")
            return None
        
        return record.parameters
