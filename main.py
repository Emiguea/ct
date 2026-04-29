import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from config.config import config
from core.denoiser import DenoisingPipeline
from utils.preprocessing import (
    ImageLoader, 
    ImageComparator,
    DICOMMetadata
)
from utils.helpers import setup_logger


logger = setup_logger("ct_app")


class CTImageDenoiserApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("CT/X-Ray 影像去噪系统 - 多模型增强版")
        self.root.geometry("1400x900")
        self.root.minsize(1200, 800)
        
        self.current_image_path: Optional[str] = None
        self.original_image: Optional[np.ndarray] = None
        self.denoised_image: Optional[np.ndarray] = None
        self.comparison_image: Optional[np.ndarray] = None
        self.current_result: Optional[Dict[str, Any]] = None
        self.current_dicom_metadata: Optional[DICOMMetadata] = None
        self.current_is_dicom: bool = False
        
        self.pipeline = DenoisingPipeline(
            model_path=config.model.model_path,
            device=config.model.device,
            db_path=config.database.db_path
        )
        
        self._create_widgets()
        self._setup_styles()
        
        logger.info("Application initialized")
    
    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'))
        style.configure('Header.TLabel', font=('Arial', 11, 'bold'))
        style.configure('Info.TLabel', font=('Arial', 9))
        style.configure('Big.TButton', font=('Arial', 10), padding=5)
    
    def _create_widgets(self):
        self._create_menu()
        
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(0, weight=1)
        
        self._create_control_panel(main_frame)
        
        display_frame = ttk.Frame(main_frame)
        display_frame.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        
        self._create_display_panel(display_frame)
    
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="打开影像...", command=self._open_image)
        file_menu.add_separator()
        file_menu.add_command(label="保存去噪结果...", command=self._save_denoised)
        file_menu.add_command(label="保存对比图...", command=self._save_comparison)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit)
        
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="视图", menu=view_menu)
        view_menu.add_command(label="原图", command=lambda: self._show_view('original'))
        view_menu.add_command(label="去噪结果", command=lambda: self._show_view('denoised'))
        view_menu.add_command(label="分屏对比", command=lambda: self._show_view('comparison'))
        view_menu.add_separator()
        view_menu.add_command(label="查看 DICOM 元数据", command=self._show_dicom_metadata)
        
        history_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="历史记录", menu=history_menu)
        history_menu.add_command(label="查看历史...", command=self._show_history)
        history_menu.add_command(label="加载历史参数...", command=self._load_history_params)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_control_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="控制面板", padding="10")
        control_frame.grid(row=0, column=0, sticky="nsew")
        
        row = 0
        
        ttk.Label(control_frame, text="影像去噪系统", style='Title.TLabel').grid(
            row=row, column=0, columnspan=2, pady=(0, 10))
        row += 1
        
        file_frame = ttk.LabelFrame(control_frame, text="文件操作", padding="5")
        file_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        ttk.Button(file_frame, text="打开影像", command=self._open_image, 
                  style='Big.TButton').pack(fill=tk.X, pady=2)
        
        self.file_info_label = ttk.Label(file_frame, text="未加载影像", style='Info.TLabel')
        self.file_info_label.pack(pady=5)
        
        row += 1
        
        method_frame = ttk.LabelFrame(control_frame, text="去噪方法", padding="5")
        method_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        ttk.Label(method_frame, text="选择方法:", style='Header.TLabel').pack(anchor=tk.W)
        
        self.method_var = tk.StringVar(value="dncnn")
        methods = [
            ("深度学习方法:", ""),
            ("  DnCNN - 基础去噪网络", "dncnn"),
            ("  FFDNet - 噪声水平感知", "ffdnet"),
            ("  CBDNet - 盲去噪(自动估计)", "cbdnet"),
            ("  SwinIR - 全局注意力", "swinir"),
            ("  NBNet - 条纹伪影去除", "nbnet"),
            ("传统方法:", ""),
            ("  高斯滤波", "gaussian"),
            ("  中值滤波", "median"),
            ("  双边滤波", "bilateral"),
            ("  非局部均值", "nlm")
        ]
        
        for text, value in methods:
            if value == "":
                label = ttk.Label(method_frame, text=text, style='Header.TLabel')
                label.pack(anchor=tk.W, pady=(5, 0))
            else:
                ttk.Radiobutton(method_frame, text=text, value=value, 
                               variable=self.method_var,
                               command=self._on_method_change).pack(anchor=tk.W)
        
        row += 1
        
        params_frame = ttk.LabelFrame(control_frame, text="参数设置", padding="5")
        params_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        self.params_frame = params_frame
        
        self._create_dynamic_params()
        
        row += 1
        
        enhance_frame = ttk.LabelFrame(control_frame, text="增强选项", padding="5")
        enhance_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.sharpen_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(enhance_frame, text="边缘锐化", 
                       variable=self.sharpen_var).pack(anchor=tk.W)
        
        ttk.Label(enhance_frame, text="锐化强度:").pack(anchor=tk.W, pady=(5, 0))
        self.sharpen_scale = ttk.Scale(enhance_frame, from_=0.5, to=3.0, value=1.5, orient=tk.HORIZONTAL)
        self.sharpen_scale.pack(fill=tk.X)
        self.sharpen_label = ttk.Label(enhance_frame, text="1.5")
        self.sharpen_label.pack(anchor=tk.E)
        self.sharpen_scale.configure(command=self._update_sharpen_label)
        
        self.clahe_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(enhance_frame, text="对比度增强 (CLAHE)",
                       variable=self.clahe_var).pack(anchor=tk.W, pady=(10, 0))
        
        row += 1
        
        action_frame = ttk.LabelFrame(control_frame, text="操作", padding="5")
        action_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        ttk.Button(action_frame, text="开始去噪", command=self._run_denoising,
                  style='Big.TButton').pack(fill=tk.X, pady=2)
        
        ttk.Button(action_frame, text="对比所有方法", command=self._run_all_methods,
                  style='Big.TButton').pack(fill=tk.X, pady=2)
        
        row += 1
        
        view_frame = ttk.LabelFrame(control_frame, text="视图控制", padding="5")
        view_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.view_var = tk.StringVar(value="original")
        views = [
            ("显示原图", "original"),
            ("显示去噪结果", "denoised"),
            ("分屏对比", "comparison")
        ]
        
        for text, value in views:
            ttk.Radiobutton(view_frame, text=text, value=value,
                           variable=self.view_var,
                           command=self._on_view_change).pack(anchor=tk.W)
        
        row += 1
        
        info_frame = ttk.LabelFrame(control_frame, text="处理信息", padding="5")
        info_frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=5)
        
        self.info_text = tk.Text(info_frame, height=8, width=30, font=('Consolas', 9))
        self.info_text.pack(fill=tk.BOTH)
        
        row += 1
        
        for i in range(row + 1):
            control_frame.rowconfigure(i, weight=0)
    
    def _create_dynamic_params(self):
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        
        method = self.method_var.get()
        
        if method == "dncnn":
            ttk.Label(self.params_frame, text="DnCNN 参数:", style='Header.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="基础深度学习去噪网络", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="适合: 通用噪声去除", 
                     style='Info.TLabel').pack(anchor=tk.W)
            
            self.pad_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.params_frame, text="使用边缘填充", 
                           variable=self.pad_var).pack(anchor=tk.W, pady=5)
        
        elif method == "ffdnet":
            ttk.Label(self.params_frame, text="FFDNet 参数:", style='Header.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="噪声水平感知网络", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="特点: 单模型支持多种噪声水平", 
                     style='Info.TLabel').pack(anchor=tk.W)
            
            self.pad_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.params_frame, text="使用边缘填充", 
                           variable=self.pad_var).pack(anchor=tk.W, pady=5)
            
            ttk.Label(self.params_frame, text="噪声水平 Sigma (留空=自动估计):").pack(anchor=tk.W, pady=(5, 0))
            self.ffdnet_sigma_var = tk.DoubleVar(value=0.0)
            sigma_spin = ttk.Spinbox(self.params_frame, from_=0.0, to=100.0, increment=5.0,
                                     textvariable=self.ffdnet_sigma_var, width=10)
            sigma_spin.pack(anchor=tk.W)
        
        elif method == "cbdnet":
            ttk.Label(self.params_frame, text="CBDNet 参数:", style='Header.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="盲去噪网络（含噪声估计）", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="特点: 自动估计噪声水平，无需手动设置", 
                     style='Info.TLabel').pack(anchor=tk.W)
            
            self.pad_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.params_frame, text="使用边缘填充", 
                           variable=self.pad_var).pack(anchor=tk.W, pady=5)
            
            ttk.Label(self.params_frame, text="处理未知噪声场景推荐", 
                     style='Info.TLabel').pack(anchor=tk.W, pady=5)
        
        elif method == "swinir":
            ttk.Label(self.params_frame, text="SwinIR 参数:", style='Header.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="全局注意力网络", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="特点: 大感受野，保留边缘细节", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="适合: 保留病灶边缘细节", 
                     style='Info.TLabel').pack(anchor=tk.W)
            
            self.pad_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.params_frame, text="使用边缘填充", 
                           variable=self.pad_var).pack(anchor=tk.W, pady=5)
            
            ttk.Label(self.params_frame, text="模型类型:").pack(anchor=tk.W, pady=(5, 0))
            self.swinir_type_var = tk.StringVar(value="light")
            swinir_types = [
                ("轻量版 (light)", "light"),
                ("标准版 (medium)", "medium"),
                ("完整版 (full)", "full")
            ]
            for text, value in swinir_types:
                ttk.Radiobutton(self.params_frame, text=text, value=value,
                               variable=self.swinir_type_var).pack(anchor=tk.W)
        
        elif method == "nbnet":
            ttk.Label(self.params_frame, text="NBNet 参数:", style='Header.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="条纹伪影去除网络", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="特点: 定向滤波处理CT条纹伪影", 
                     style='Info.TLabel').pack(anchor=tk.W)
            ttk.Label(self.params_frame, text="适合: CT影像条纹、环影去除", 
                     style='Info.TLabel').pack(anchor=tk.W)
            
            self.pad_var = tk.BooleanVar(value=True)
            ttk.Checkbutton(self.params_frame, text="使用边缘填充", 
                           variable=self.pad_var).pack(anchor=tk.W, pady=5)
            
            ttk.Label(self.params_frame, text="模型类型:").pack(anchor=tk.W, pady=(5, 0))
            self.nbnet_type_var = tk.StringVar(value="full")
            nbnet_types = [
                ("完整版 (full)", "full"),
                ("轻量版 (light)", "light")
            ]
            for text, value in nbnet_types:
                ttk.Radiobutton(self.params_frame, text=text, value=value,
                               variable=self.nbnet_type_var).pack(anchor=tk.W)
            
            self.use_n2n_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.params_frame, text="使用N2N自监督增强", 
                           variable=self.use_n2n_var).pack(anchor=tk.W, pady=5)
            
            ttk.Label(self.params_frame, text="N2N迭代次数:").pack(anchor=tk.W, pady=(5, 0))
            self.n2n_iter_var = tk.IntVar(value=3)
            n2n_spin = ttk.Spinbox(self.params_frame, from_=1, to=10, increment=1,
                                  textvariable=self.n2n_iter_var, width=10)
            n2n_spin.pack(anchor=tk.W)
        
        elif method == "gaussian":
            ttk.Label(self.params_frame, text="高斯滤波参数:", style='Header.TLabel').pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="卷积核大小 (奇数):").pack(anchor=tk.W, pady=(5, 0))
            self.gauss_kernel_var = tk.IntVar(value=5)
            gauss_spin = ttk.Spinbox(self.params_frame, from_=3, to=31, increment=2,
                                     textvariable=self.gauss_kernel_var, width=10)
            gauss_spin.pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="Sigma (0=自动):").pack(anchor=tk.W, pady=(5, 0))
            self.gauss_sigma_var = tk.DoubleVar(value=0)
            sigma_spin = ttk.Spinbox(self.params_frame, from_=0, to=10, increment=0.5,
                                     textvariable=self.gauss_sigma_var, width=10)
            sigma_spin.pack(anchor=tk.W)
        
        elif method == "median":
            ttk.Label(self.params_frame, text="中值滤波参数:", style='Header.TLabel').pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="卷积核大小 (奇数):").pack(anchor=tk.W, pady=(5, 0))
            self.median_kernel_var = tk.IntVar(value=5)
            median_spin = ttk.Spinbox(self.params_frame, from_=3, to=31, increment=2,
                                      textvariable=self.median_kernel_var, width=10)
            median_spin.pack(anchor=tk.W)
        
        elif method == "bilateral":
            ttk.Label(self.params_frame, text="双边滤波参数:", style='Header.TLabel').pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="直径 d:").pack(anchor=tk.W, pady=(5, 0))
            self.bilat_d_var = tk.IntVar(value=9)
            d_spin = ttk.Spinbox(self.params_frame, from_=1, to=30, increment=2,
                                 textvariable=self.bilat_d_var, width=10)
            d_spin.pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="Sigma Color:").pack(anchor=tk.W, pady=(5, 0))
            self.bilat_sigma_color_var = tk.DoubleVar(value=75)
            sigma_c_spin = ttk.Spinbox(self.params_frame, from_=10, to=200, increment=5,
                                       textvariable=self.bilat_sigma_color_var, width=10)
            sigma_c_spin.pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="Sigma Space:").pack(anchor=tk.W, pady=(5, 0))
            self.bilat_sigma_space_var = tk.DoubleVar(value=75)
            sigma_s_spin = ttk.Spinbox(self.params_frame, from_=10, to=200, increment=5,
                                       textvariable=self.bilat_sigma_space_var, width=10)
            sigma_s_spin.pack(anchor=tk.W)
        
        elif method == "nlm":
            ttk.Label(self.params_frame, text="非局部均值参数:", style='Header.TLabel').pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="滤波强度 h:").pack(anchor=tk.W, pady=(5, 0))
            self.nlm_h_var = tk.DoubleVar(value=10)
            h_spin = ttk.Spinbox(self.params_frame, from_=1, to=50, increment=1,
                                 textvariable=self.nlm_h_var, width=10)
            h_spin.pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="模板窗口大小:").pack(anchor=tk.W, pady=(5, 0))
            self.nlm_template_var = tk.IntVar(value=7)
            template_spin = ttk.Spinbox(self.params_frame, from_=3, to=15, increment=2,
                                        textvariable=self.nlm_template_var, width=10)
            template_spin.pack(anchor=tk.W)
            
            ttk.Label(self.params_frame, text="搜索窗口大小:").pack(anchor=tk.W, pady=(5, 0))
            self.nlm_search_var = tk.IntVar(value=21)
            search_spin = ttk.Spinbox(self.params_frame, from_=10, to=51, increment=2,
                                      textvariable=self.nlm_search_var, width=10)
            search_spin.pack(anchor=tk.W)
    
    def _create_display_panel(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        
        self.canvas_frame = ttk.LabelFrame(parent, text="影像显示")
        self.canvas_frame.grid(row=0, column=0, sticky="nsew")
        
        self.canvas_frame.columnconfigure(0, weight=1)
        self.canvas_frame.rowconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(self.canvas_frame, bg='gray')
        self.canvas.grid(row=0, column=0, sticky="nsew")
        
        scrollbar_y = ttk.Scrollbar(self.canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        scrollbar_y.grid(row=0, column=1, sticky="ns")
        
        scrollbar_x = ttk.Scrollbar(self.canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        scrollbar_x.grid(row=1, column=0, sticky="ew")
        
        self.canvas.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
        
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self._display_placeholder()
    
    def _display_placeholder(self):
        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        
        self.canvas.create_text(
            width // 2, height // 2,
            text="请通过菜单或按钮加载影像",
            font=('Arial', 16),
            fill='white'
        )
    
    def _on_method_change(self):
        self._create_dynamic_params()
    
    def _on_view_change(self):
        view = self.view_var.get()
        self._show_view(view)
    
    def _update_sharpen_label(self, value):
        self.sharpen_label.configure(text=f"{float(value):.1f}")
    
    def _open_image(self):
        filetypes = [
            ("影像文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.dcm"),
            ("PNG 文件", "*.png"),
            ("JPEG 文件", "*.jpg *.jpeg"),
            ("BMP 文件", "*.bmp"),
            ("TIFF 文件", "*.tif *.tiff"),
            ("DICOM 文件", "*.dcm"),
            ("所有文件", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="选择影像文件",
            filetypes=filetypes
        )
        
        if file_path:
            try:
                load_result = ImageLoader.load_image(file_path, grayscale=True)
                self.original_image = load_result.image
                self.current_image_path = file_path
                self.denoised_image = None
                self.comparison_image = None
                self.current_result = None
                self.current_dicom_metadata = load_result.metadata
                self.current_is_dicom = load_result.is_dicom
                
                file_info = Path(file_path)
                info_text = f"文件: {file_info.name}\n"
                info_text += f"尺寸: {self.original_image.shape[1]}x{self.original_image.shape[0]}"
                
                if self.current_is_dicom:
                    info_text += "\n类型: DICOM 医学影像"
                    
                    if self.current_dicom_metadata:
                        if self.current_dicom_metadata.modality:
                            info_text += f"\n检查类型: {self.current_dicom_metadata.modality}"
                
                self.file_info_label.configure(text=info_text)
                
                self.view_var.set("original")
                self._show_image(self.original_image)
                
                self._append_info(f"已加载影像: {file_info.name}")
                self._append_info(f"尺寸: {self.original_image.shape[1]}x{self.original_image.shape[0]}")
                
                if self.current_is_dicom:
                    self._append_info(f"类型: DICOM 医学影像")
                    if self.current_dicom_metadata:
                        if self.current_dicom_metadata.modality:
                            self._append_info(f"检查类型: {self.current_dicom_metadata.modality}")
                        if self.current_dicom_metadata.body_part_examined:
                            self._append_info(f"检查部位: {self.current_dicom_metadata.body_part_examined}")
                        if self.current_dicom_metadata.patient_name:
                            self._append_info(f"患者姓名: {self.current_dicom_metadata.patient_name}")
                
            except Exception as e:
                messagebox.showerror("错误", f"加载影像失败: {str(e)}")
                logger.error(f"Failed to load image: {e}")
    
    def _get_method_params(self) -> Dict[str, Any]:
        method = self.method_var.get()
        params = {}
        
        if method == "dncnn":
            params['use_padding'] = self.pad_var.get()
        
        elif method == "gaussian":
            params['kernel_size'] = self.gauss_kernel_var.get()
            params['sigma'] = self.gauss_sigma_var.get()
        
        elif method == "median":
            params['kernel_size'] = self.median_kernel_var.get()
        
        elif method == "bilateral":
            params['d'] = self.bilat_d_var.get()
            params['sigma_color'] = self.bilat_sigma_color_var.get()
            params['sigma_space'] = self.bilat_sigma_space_var.get()
        
        elif method == "nlm":
            params['h'] = self.nlm_h_var.get()
            params['template_window_size'] = self.nlm_template_var.get()
            params['search_window_size'] = self.nlm_search_var.get()
        
        elif method == "ffdnet":
            params['use_padding'] = self.pad_var.get()
            sigma = self.ffdnet_sigma_var.get()
            if sigma > 0:
                params['sigma'] = sigma
        
        elif method == "cbdnet":
            params['use_padding'] = self.pad_var.get()
        
        elif method == "swinir":
            params['use_padding'] = self.pad_var.get()
            if hasattr(self, 'swinir_type_var'):
                params['swinir_model_type'] = self.swinir_type_var.get()
        
        elif method == "nbnet":
            params['use_padding'] = self.pad_var.get()
            if hasattr(self, 'nbnet_type_var'):
                params['nbnet_model_type'] = self.nbnet_type_var.get()
            if hasattr(self, 'use_n2n_var'):
                params['use_n2n'] = self.use_n2n_var.get()
            if hasattr(self, 'n2n_iter_var'):
                params['n2n_iterations'] = self.n2n_iter_var.get()
        
        return params
    
    def _run_denoising(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载影像")
            return
        
        method = self.method_var.get()
        method_params = self._get_method_params()
        
        self._append_info(f"\n开始去噪处理...")
        self._append_info(f"方法: {method}")
        self.root.update()
        
        try:
            result = self.pipeline.process_image(
                input_path=self.current_image_path,
                method=method,
                apply_sharpen=self.sharpen_var.get(),
                sharpen_amount=self.sharpen_scale.get(),
                apply_clahe=self.clahe_var.get(),
                clahe_clip_limit=2.0,
                save_output=True,
                output_dir=config.output.output_dir,
                **method_params
            )
            
            self.current_result = result
            self.denoised_image = result['denoised']
            
            if len(self.denoised_image.shape) == 2:
                display_original = self.original_image
                display_denoised = self.denoised_image
            else:
                display_original = self.original_image
                display_denoised = self.denoised_image
            
            self.comparison_image = ImageComparator.create_side_by_side(
                display_original,
                display_denoised,
                labels=("原图", f"去噪结果 ({method.upper()})")
            )
            
            self._append_info(f"处理完成!")
            self._append_info(f"耗时: {result['processing_time']:.3f} 秒")
            self._append_info(f"噪声估计: {result['noise_level']:.2f}")
            
            if result.get('quality_metrics'):
                metrics = result['quality_metrics']
                self._append_info(f"PSNR: {metrics['psnr']:.2f} dB")
                self._append_info(f"SSIM: {metrics['ssim']:.4f}")
            
            self.view_var.set("comparison")
            self._show_view("comparison")
            
        except Exception as e:
            messagebox.showerror("错误", f"处理失败: {str(e)}")
            logger.error(f"Denoising failed: {e}", exc_info=True)
            self._append_info(f"错误: {str(e)}")
    
    def _run_all_methods(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载影像")
            return
        
        self._append_info("\n开始对比所有方法...")
        self.root.update()
        
        try:
            results = self.pipeline.compare_methods(
                input_path=self.current_image_path,
                apply_sharpen=self.sharpen_var.get(),
                sharpen_amount=self.sharpen_scale.get(),
                apply_clahe=self.clahe_var.get()
            )
            
            self._append_info("\n方法对比结果:")
            for method, result in results.items():
                if 'error' in result:
                    self._append_info(f"  {method}: 错误 - {result['error']}")
                else:
                    self._append_info(f"  {method}: {result['processing_time']:.3f}秒, 噪声={result['noise_level']:.2f}")
            
            messagebox.showinfo("完成", "方法对比完成，请查看处理信息")
            
        except Exception as e:
            messagebox.showerror("错误", f"对比失败: {str(e)}")
            logger.error(f"Comparison failed: {e}")
    
    def _show_view(self, view: str):
        if view == "original":
            if self.original_image is not None:
                self._show_image(self.original_image)
            else:
                self._display_placeholder()
        
        elif view == "denoised":
            if self.denoised_image is not None:
                self._show_image(self.denoised_image)
            else:
                messagebox.showinfo("提示", "请先运行去噪处理")
        
        elif view == "comparison":
            if self.comparison_image is not None:
                self._show_image(self.comparison_image)
            elif self.denoised_image is not None and self.original_image is not None:
                if len(self.denoised_image.shape) == 2:
                    display_original = self.original_image
                    display_denoised = self.denoised_image
                else:
                    display_original = self.original_image
                    display_denoised = self.denoised_image
                
                self.comparison_image = ImageComparator.create_side_by_side(
                    display_original,
                    display_denoised,
                    labels=("原图", "去噪结果")
                )
                self._show_image(self.comparison_image)
            else:
                messagebox.showinfo("提示", "请先运行去噪处理")
    
    def _show_image(self, image: np.ndarray):
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                display_image = image
        else:
            display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width < 10 or canvas_height < 10:
            canvas_width = 800
            canvas_height = 600
        
        img_height, img_width = display_image.shape[:2]
        
        scale = min(canvas_width / img_width, canvas_height / img_height)
        if scale < 1.0:
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            display_image = cv2.resize(display_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        self.tk_image = tk.PhotoImage(
            data=cv2.imencode('.png', display_image)[1].tobytes()
        )
        
        self.canvas.delete("all")
        
        img_height, img_width = display_image.shape[:2]
        x = max(0, (canvas_width - img_width) // 2)
        y = max(0, (canvas_height - img_height) // 2)
        
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.tk_image)
        self.canvas.configure(scrollregion=self.canvas.bbox(tk.ALL))
    
    def _on_canvas_resize(self, event):
        if self.original_image is not None:
            current_view = self.view_var.get()
            self._show_view(current_view)
    
    def _save_denoised(self):
        if self.denoised_image is None:
            messagebox.showwarning("警告", "没有可保存的去噪结果")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存去噪结果",
            defaultextension=".png",
            filetypes=[
                ("PNG 文件", "*.png"),
                ("JPEG 文件", "*.jpg"),
                ("BMP 文件", "*.bmp"),
                ("TIFF 文件", "*.tif")
            ]
        )
        
        if file_path:
            try:
                ImageLoader.save_image(file_path, self.denoised_image)
                self._append_info(f"已保存去噪结果: {file_path}")
                messagebox.showinfo("完成", "保存成功")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
    def _save_comparison(self):
        if self.comparison_image is None:
            messagebox.showwarning("警告", "没有可保存的对比图")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存对比图",
            defaultextension=".png",
            filetypes=[
                ("PNG 文件", "*.png"),
                ("JPEG 文件", "*.jpg"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                ImageLoader.save_image(file_path, self.comparison_image)
                self._append_info(f"已保存对比图: {file_path}")
                messagebox.showinfo("完成", "保存成功")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
    def _show_history(self):
        history_window = tk.Toplevel(self.root)
        history_window.title("处理历史记录")
        history_window.geometry("800x500")
        
        columns = ("ID", "方法", "文件", "耗时", "时间")
        tree = ttk.Treeview(history_window, columns=columns, show="headings")
        
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        tree.column("文件", width=300)
        
        records = self.pipeline.get_processing_history(limit=100)
        
        for record in records:
            filename = Path(record['input_path']).name
            tree.insert("", tk.END, values=(
                record['id'],
                record['method'],
                filename,
                f"{record['processing_time']:.3f}s",
                record['created_at'][:19]
            ))
        
        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar_y = ttk.Scrollbar(tree, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar_y.set)
    
    def _load_history_params(self):
        history_window = tk.Toplevel(self.root)
        history_window.title("选择历史记录")
        history_window.geometry("800x500")
        
        columns = ("ID", "方法", "文件", "时间")
        tree = ttk.Treeview(history_window, columns=columns, show="headings")
        
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        tree.column("文件", width=400)
        
        records = self.pipeline.get_processing_history(limit=100)
        record_map = {}
        
        for record in records:
            filename = Path(record['input_path']).name
            item_id = tree.insert("", tk.END, values=(
                record['id'],
                record['method'],
                filename,
                record['created_at'][:19]
            ))
            record_map[item_id] = record
        
        tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        def on_select():
            selection = tree.selection()
            if not selection:
                return
            
            item_id = selection[0]
            record = record_map.get(item_id)
            
            if record:
                params = record['parameters']
                
                if 'method' in params:
                    self.method_var.set(params['method'])
                    self._create_dynamic_params()
                
                if 'apply_sharpen' in params:
                    self.sharpen_var.set(params['apply_sharpen'])
                
                if 'sharpen_amount' in params:
                    self.sharpen_scale.set(params['sharpen_amount'])
                    self._update_sharpen_label(params['sharpen_amount'])
                
                if 'apply_clahe' in params:
                    self.clahe_var.set(params['apply_clahe'])
                
                self._append_info(f"\n已加载历史参数 (记录ID: {record['id']})")
                self._append_info(f"方法: {params.get('method', 'unknown')}")
                
                history_window.destroy()
        
        ttk.Button(history_window, text="加载选中的参数", command=on_select).pack(pady=10)
    
    def _show_dicom_metadata(self):
        if not self.current_is_dicom:
            messagebox.showinfo("提示", "当前加载的不是 DICOM 文件")
            return
        
        if self.current_dicom_metadata is None:
            messagebox.showinfo("提示", "没有可用的 DICOM 元数据")
            return
        
        metadata_window = tk.Toplevel(self.root)
        metadata_window.title("DICOM 元数据")
        metadata_window.geometry("600x500")
        metadata_window.minsize(500, 400)
        
        main_frame = ttk.Frame(metadata_window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="DICOM 影像元数据", 
                 font=('Arial', 14, 'bold')).pack(pady=(0, 10))
        
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        summary_frame = ttk.Frame(notebook, padding="10")
        notebook.add(summary_frame, text="摘要信息")
        
        summary_text = tk.Text(summary_frame, wrap=tk.WORD, font=('Consolas', 10))
        summary_text.pack(fill=tk.BOTH, expand=True)
        
        summary_content = self.current_dicom_metadata.get_summary()
        if summary_content:
            summary_text.insert(tk.END, summary_content)
        else:
            summary_text.insert(tk.END, "没有可用的摘要信息")
        
        summary_text.configure(state=tk.DISABLED)
        
        detail_frame = ttk.Frame(notebook, padding="10")
        notebook.add(detail_frame, text="详细信息")
        
        detail_text = tk.Text(detail_frame, wrap=tk.WORD, font=('Consolas', 10))
        detail_scrollbar = ttk.Scrollbar(detail_frame, orient=tk.VERTICAL, command=detail_text.yview)
        detail_text.configure(yscrollcommand=detail_scrollbar.set)
        
        detail_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        detail_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        metadata_dict = self.current_dicom_metadata.to_dict()
        
        detail_lines = []
        detail_lines.append("=" * 50)
        detail_lines.append("患者信息")
        detail_lines.append("=" * 50)
        patient_keys = ['patient_id', 'patient_name', 'patient_age', 'patient_sex']
        for key in patient_keys:
            if key in metadata_dict:
                label = key.replace('_', ' ').title()
                detail_lines.append(f"{label}: {metadata_dict[key]}")
        
        detail_lines.append("")
        detail_lines.append("=" * 50)
        detail_lines.append("检查信息")
        detail_lines.append("=" * 50)
        study_keys = ['modality', 'body_part_examined', 'study_description', 
                      'study_date', 'study_time', 'series_description', 'series_number']
        for key in study_keys:
            if key in metadata_dict:
                label = key.replace('_', ' ').title()
                detail_lines.append(f"{label}: {metadata_dict[key]}")
        
        detail_lines.append("")
        detail_lines.append("=" * 50)
        detail_lines.append("图像信息")
        detail_lines.append("=" * 50)
        image_keys = ['rows', 'columns', 'pixel_spacing', 'slice_thickness',
                      'window_center', 'window_width', 'rescale_slope', 
                      'rescale_intercept', 'rescale_type']
        for key in image_keys:
            if key in metadata_dict:
                label = key.replace('_', ' ').title()
                detail_lines.append(f"{label}: {metadata_dict[key]}")
        
        detail_lines.append("")
        detail_lines.append("=" * 50)
        detail_lines.append("像素格式")
        detail_lines.append("=" * 50)
        pixel_keys = ['photometric_interpretation', 'bits_allocated', 
                      'bits_stored', 'high_bit', 'pixel_representation']
        for key in pixel_keys:
            if key in metadata_dict:
                label = key.replace('_', ' ').title()
                detail_lines.append(f"{label}: {metadata_dict[key]}")
        
        if self.current_dicom_metadata.raw_tags:
            detail_lines.append("")
            detail_lines.append("=" * 50)
            detail_lines.append("其他标签")
            detail_lines.append("=" * 50)
            for tag, value in self.current_dicom_metadata.raw_tags.items():
                detail_lines.append(f"{tag}: {value}")
        
        detail_text.insert(tk.END, "\n".join(detail_lines))
        detail_text.configure(state=tk.DISABLED)
        
        ttk.Button(metadata_window, text="关闭", 
                  command=metadata_window.destroy).pack(pady=10)
    
    def _show_about(self):
        about_text = """
CT/X-Ray 影像去噪系统
版本: 2.0 多模型增强版

基于 Python + PyTorch 构建
支持多种深度学习去噪网络
适用于低剂量 CT、X光等医学影像去噪

深度学习模型:
• DnCNN - 基础深度学习去噪网络
• FFDNet - 噪声水平感知网络（单模型支持多种噪声）
• CBDNet - 盲去噪网络（自动估计噪声水平）
• SwinIR - 全局注意力网络（大感受野，保留边缘细节）
• NBNet - 条纹伪影去除网络（CT条纹/环影专用）
• N2N - 自监督增强模式（无需干净标签训练）

传统滤波方法:
• 高斯滤波
• 中值滤波
• 双边滤波
• 非局部均值 (NLM)

功能特性:
• 多模型对比
• 边缘锐化增强
• 对比度增强 (CLAHE)
• 前后分屏对比
• 参数回溯
• 处理记录留存 (SQLite)
• DICOM 影像支持

技术栈:
• Python 3.x
• PyTorch (深度学习框架)
• OpenCV (图像处理)
• SQLite (数据存储)
• Tkinter (GUI界面)
"""
        messagebox.showinfo("关于", about_text.strip())
    
    def _append_info(self, text: str):
        self.info_text.insert(tk.END, text + "\n")
        self.info_text.see(tk.END)
        self.root.update()
    
    def run(self):
        self._append_info("系统已启动，请加载影像进行处理")
        self.root.mainloop()


def main():
    app = CTImageDenoiserApp()
    app.run()


if __name__ == "__main__":
    main()
