import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageGrab
import threading
import shutil
import tempfile
import torch
import re
import contextlib

# --- TRY IMPORTING OFFICIAL SAM2 ---
try:
    from sam2.build_sam import build_sam2_video_predictor
    HAS_SAM2 = True
except ImportError:
    HAS_SAM2 = False

class SAM2AegisubApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SAM2 Segmenter -> Aegisub (Video/Image/Clipboard)")
        self.root.geometry("1400x950")
        
        # --- Constants ---
        self.COLOR_BG = "#2b2b2b"
        self.COLOR_MASK = (0, 255, 255) # Yellow
        
        # --- Model Configurations ---
        # Key: Display Name, Value: (Config Path relative to sam2 lib, Checkpoint Filename)
        self.MODEL_OPTIONS = {
            "Tiny (Fastest)": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_t.pt"),
            "Small":          ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_s.pt"),
            "Base_Plus":      ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_b+.pt"),
            "Large (Best)":   ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_l.pt"),
        }
        
        # --- State ---
        self.predictor = None
        self.inference_state = None
        self.is_model_loaded = False
        
        # Media
        self.media_path = None
        self.temp_dir = None
        self.frame_paths = []
        self.total_frames = 0
        self.current_frame_idx = 0
        self.fps = 24.0
        self.raw_image = None
        self.is_static_image = False
        
        # Annotations
        self.annotations = {} 
        self.is_tracking = False
        
        # UI State
        self.scale_factor = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.epsilon_val = 2.0
        self.tk_img = None
        self.use_curves = tk.BooleanVar(value=False)
        self.high_accuracy_mode = tk.BooleanVar(value=False)
        self.clip_type = tk.StringVar(value="clip")  # "clip" or "iclip"

        # Exclusion zones settings
        self.exclusion_mode = tk.BooleanVar(value=False)  # Whether we're in exclusion mode
        self.exclusion_zone_mode = tk.StringVar(value="subtract")  # "subtract" or "add_touching"
        self.exclusion_zone = {'mask': None, 'points': [], 'labels': []}  # Global exclusion zone


        # Frame extraction always uses high-quality JPEG (95%) for reliability

        # Zoom and Pan
        self.zoom_factor = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.is_dragging = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0

        self._setup_ui()
        self._bind_shortcuts()
        
        # Update device list after UI is set up
        if HAS_SAM2:
            self._update_device_list()
        
        if not HAS_SAM2:
            messagebox.showerror("Missing Library", "The official 'sam2' library is missing.\n\npip install git+https://github.com/facebookresearch/sam2.git")
        
    def __del__(self):
        """Cleanup temp files on exit"""
        if self.temp_dir and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _setup_ui(self):
        style = ttk.Style()
        style.theme_use('clam')
        self.root.configure(bg=self.COLOR_BG)
        
        # Layout
        self.main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.main_pane.pack(fill=tk.BOTH, expand=True)
        
        # Sidebar
        self.sidebar = ttk.Frame(self.main_pane, width=320)
        self.main_pane.add(self.sidebar, weight=0)
        
        # 0. Model Selector
        lbl_model = ttk.LabelFrame(self.sidebar, text=" Model Configuration ")
        lbl_model.pack(fill=tk.X, padx=5, pady=5)
        
        self.model_var = tk.StringVar(value="Tiny (Fastest)")
        self.cb_models = ttk.Combobox(lbl_model, textvariable=self.model_var, state="readonly")
        self.cb_models['values'] = list(self.MODEL_OPTIONS.keys())
        self.cb_models.pack(fill=tk.X, padx=5, pady=2)

        # Device selector
        device_frame = ttk.Frame(lbl_model)
        device_frame.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(device_frame, text="Device:").pack(side=tk.LEFT)
        self.device_var = tk.StringVar(value="auto")
        self.cb_device = ttk.Combobox(device_frame, textvariable=self.device_var, state="readonly", width=15)
        self._update_device_list()
        self.cb_device.pack(side=tk.LEFT, padx=5)
        
        # GPU help button
        ttk.Button(device_frame, text="?", command=self.show_gpu_help, width=3).pack(side=tk.LEFT, padx=2)
        
        ttk.Button(lbl_model, text="Load / Reload Model", command=self.start_load_model).pack(fill=tk.X, padx=5, pady=5)

        # 1. Media
        lbl_media = ttk.LabelFrame(self.sidebar, text=" Media Input ")
        lbl_media.pack(fill=tk.X, padx=5, pady=5)
        
        btn_frame = ttk.Frame(lbl_media)
        btn_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(btn_frame, text="Open File...", command=self.ask_media).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(btn_frame, text="Paste (Ctrl+V)", command=self.paste_media).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        # 2. Tools
        lbl_tools = ttk.LabelFrame(self.sidebar, text=" Segmentation Tools ")
        lbl_tools.pack(fill=tk.X, padx=5, pady=5)
        self.tool_var = tk.IntVar(value=1)
        ttk.Radiobutton(lbl_tools, text="Positive (Left Click)", variable=self.tool_var, value=1).pack(anchor=tk.W)
        ttk.Radiobutton(lbl_tools, text="Negative (Right Click)", variable=self.tool_var, value=0).pack(anchor=tk.W)

        ttk.Separator(lbl_tools, orient='horizontal').pack(fill='x', pady=5)
        
        # Import Manual Clip
        ttk.Button(lbl_tools, text="Import \\clip string (Ctrl+I)", command=self.import_clip_mask).pack(fill=tk.X, pady=2)
        ttk.Label(lbl_tools, text="(Pastes Aegisub vector as precise mask)", font=("Arial", 8)).pack(anchor=tk.CENTER)
        
        ttk.Separator(lbl_tools, orient='horizontal').pack(fill='x', pady=5)
        ttk.Button(lbl_tools, text="Clear Current Frame", command=self.reset_current_frame).pack(fill=tk.X, pady=2)
        ttk.Button(lbl_tools, text="Clear All Tracked Frames", command=self.clear_all_frames).pack(fill=tk.X, pady=2)

        # 2.5. Exclusion Zones
        lbl_exclusion = ttk.LabelFrame(self.sidebar, text=" Exclusion Zones ")
        lbl_exclusion.pack(fill=tk.X, padx=5, pady=5)

        # Enable/disable checkbox for exclusion mode
        ttk.Checkbutton(lbl_exclusion, text="Exclusion Mode", variable=self.exclusion_mode).pack(anchor=tk.W, padx=5, pady=2)

        # Exclusion mode selection
        mode_frame = ttk.Frame(lbl_exclusion)
        mode_frame.pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(mode_frame, text="Mode:").pack(side=tk.LEFT)
        ttk.Radiobutton(mode_frame, text="Subtract", variable=self.exclusion_zone_mode, value="subtract").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(mode_frame, text="Add Intersecting", variable=self.exclusion_zone_mode, value="add_touching").pack(side=tk.LEFT, padx=5)

        # Exclusion zone controls
        exclusion_frame = ttk.Frame(lbl_exclusion)
        exclusion_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(exclusion_frame, text="Clear Exclusion Zone", command=self.clear_current_exclusions).pack(fill=tk.X, pady=2)

        # 3. Tracking
        self.lbl_track = ttk.LabelFrame(self.sidebar, text=" Memory Tracking ")
        self.lbl_track.pack(fill=tk.X, padx=5, pady=5)
        
        self.btn_track_frame = ttk.Frame(self.lbl_track)
        self.btn_track_frame.pack(fill=tk.X)
        self.btn_back = ttk.Button(self.btn_track_frame, text="◀ Track Back", command=lambda: self.start_tracking(reverse=True))
        self.btn_back.state(["disabled"])
        self.btn_back.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        self.btn_fwd = ttk.Button(self.btn_track_frame, text="Track Fwd ▶", command=lambda: self.start_tracking(reverse=False))
        self.btn_fwd.state(["disabled"])
        self.btn_fwd.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        ttk.Button(self.lbl_track, text="■ Stop Tracking", command=self.stop_tracking).pack(fill=tk.X, pady=5)

        # Single frame tracking controls
        single_frame = ttk.Frame(self.lbl_track)
        single_frame.pack(fill=tk.X, pady=2)

        ttk.Button(single_frame, text="⬅ 1 Frame Back", command=self.track_single_frame_back).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(single_frame, text="1 Frame Forward ➡", command=self.track_single_frame_forward).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        
        # 4. Export
        lbl_exp = ttk.LabelFrame(self.sidebar, text=" Export / Output ")
        lbl_exp.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(lbl_exp, text="Poly Accuracy (0.001=Max Detail):").pack(anchor=tk.W)

        # Accuracy controls frame
        accuracy_frame = ttk.Frame(lbl_exp)
        accuracy_frame.pack(fill=tk.X, padx=5, pady=2)

        # Slider
        self.slider_epsilon = ttk.Scale(accuracy_frame, from_=0.001, to=10.0, orient=tk.HORIZONTAL, command=self.update_epsilon_from_slider)
        self.slider_epsilon.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Text entry for manual input
        self.epsilon_entry = ttk.Entry(accuracy_frame, width=8, justify="center")
        self.epsilon_entry.pack(side=tk.RIGHT, padx=(5, 0))
        self.epsilon_entry.insert(0, "2.000")
        self.epsilon_entry.bind("<Return>", self.update_epsilon_from_entry)
        self.epsilon_entry.bind("<FocusOut>", self.update_epsilon_from_entry)

        self.slider_epsilon.set(max(0.001, 2.0))  # Ensure initial value is within valid range
        
        ttk.Checkbutton(lbl_exp, text="Use Smooth Curves (\\clip/\\iclip b)", variable=self.use_curves).pack(anchor=tk.W, padx=5, pady=2)
        ttk.Checkbutton(lbl_exp, text="High Accuracy Mode (All Contour Points)", variable=self.high_accuracy_mode).pack(anchor=tk.W, padx=5, pady=2)

        # Note: Frames are extracted as high-quality JPEG (95%) for optimal SAM2 compatibility

        # Clip type selection
        clip_frame = ttk.Frame(lbl_exp)
        clip_frame.pack(anchor=tk.W, padx=5, pady=2)
        ttk.Label(clip_frame, text="Clip Type (for copy/export):").pack(side=tk.LEFT)
        ttk.Radiobutton(clip_frame, text="\\clip", variable=self.clip_type, value="clip").pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(clip_frame, text="\\iclip", variable=self.clip_type, value="iclip").pack(side=tk.LEFT, padx=5)
        
        ttk.Separator(lbl_exp, orient='horizontal').pack(fill='x', pady=5)
        ttk.Button(lbl_exp, text="Copy Clip (Whole Track)", command=self.copy_current_clip).pack(fill=tk.X, pady=2)
        ttk.Button(lbl_exp, text="Export full .ASS File", command=self.export_ass).pack(fill=tk.X, pady=2)

        # Status
        self.status_var = tk.StringVar(value="Please Load Model")
        ttk.Label(self.sidebar, textvariable=self.status_var, wraplength=280).pack(side=tk.BOTTOM, fill=tk.X)

        # Right Side (Canvas)
        self.right_area = ttk.Frame(self.main_pane)
        self.main_pane.add(self.right_area, weight=1)
        
        self.canvas = tk.Canvas(self.right_area, bg="black", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", lambda e: self.on_click(e, 1)) # Left Click
        self.canvas.bind("<Button-3>", lambda e: self.on_right_click(e)) # Right Click
        self.canvas.bind("<Configure>", self.render_canvas)


        # Zoom and pan bindings
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)  # Windows
        self.canvas.bind("<Button-4>", self.on_mouse_wheel)    # Linux scroll up
        self.canvas.bind("<Button-5>", self.on_mouse_wheel)    # Linux scroll down
        self.canvas.bind("<ButtonPress-2>", self.start_pan)    # Middle mouse button press
        self.canvas.bind("<B2-Motion>", self.do_pan)           # Middle mouse drag
        self.canvas.bind("<ButtonRelease-2>", self.end_pan)    # Middle mouse release

        # Timeline
        self.controls = ttk.Frame(self.right_area)
        self.controls.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.slider_var = tk.DoubleVar()
        self.slider = ttk.Scale(self.controls, from_=0, to=100, variable=self.slider_var, command=self.on_seek)
        self.slider.state(["disabled"])
        self.slider.pack(fill=tk.X, expand=True, padx=10, pady=5)
        self.lbl_frame = ttk.Label(self.controls, text="0 / 0")
        self.lbl_frame.pack()

        # Frame navigation controls
        nav_frame = ttk.Frame(self.controls)
        nav_frame.pack(pady=2)

        self.btn_frame_back = ttk.Button(nav_frame, text="◀ Previous Frame", command=self.frame_back, state="disabled")
        self.btn_frame_back.pack(side=tk.LEFT, padx=2)

        self.btn_frame_forward = ttk.Button(nav_frame, text="Next Frame ▶", command=self.frame_forward, state="disabled")
        self.btn_frame_forward.pack(side=tk.LEFT, padx=2)

        # Zoom controls
        zoom_frame = ttk.Frame(self.controls)
        zoom_frame.pack(pady=5)

        ttk.Button(zoom_frame, text="🔍 Zoom In", command=self.zoom_in).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="🔎 Zoom Out", command=self.zoom_out).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="📐 Fit to Screen", command=self.zoom_fit).pack(side=tk.LEFT, padx=2)
        ttk.Button(zoom_frame, text="🔄 Reset View", command=self.reset_view).pack(side=tk.LEFT, padx=2)

        # Segmentation controls
        seg_frame = ttk.Frame(self.controls)
        seg_frame.pack(pady=2)

        ttk.Button(seg_frame, text="↶ Undo Last Point", command=self.undo_last_point).pack(side=tk.LEFT, padx=2)
        ttk.Button(seg_frame, text="🔄 Refine Current Frame", command=self.refine_current_frame).pack(side=tk.LEFT, padx=2)

    def _bind_shortcuts(self):
        self.root.bind("<Control-v>", lambda e: self.paste_media())
        self.root.bind("<Control-c>", lambda e: self.copy_current_clip())  # Copy whole track clip
        self.root.bind("<Control-i>", lambda e: self.import_clip_mask())
        # Arrow key navigation
        self.root.bind("<Left>", lambda e: self.frame_back())
        self.root.bind("<Right>", lambda e: self.frame_forward())

    def update_epsilon_from_slider(self, val):
        """Update epsilon value from slider and sync text entry."""
        self.epsilon_val = max(0.001, min(10.0, float(val)))  # Constrain to slider range
        self.epsilon_entry.delete(0, tk.END)
        self.epsilon_entry.insert(0, f"{self.epsilon_val:.3f}")

    def update_epsilon_from_entry(self, event=None):
        """Update epsilon value from text entry and sync slider."""
        try:
            val = float(self.epsilon_entry.get())
            val = max(0.001, min(10.0, val))  # Constrain to slider range
            self.epsilon_val = val
            self.slider_epsilon.set(val)
            self.epsilon_entry.delete(0, tk.END)
            self.epsilon_entry.insert(0, f"{val:.3f}")
        except ValueError:
            # Invalid input, restore current value
            self.epsilon_entry.delete(0, tk.END)
            self.epsilon_entry.insert(0, f"{self.epsilon_val:.3f}")

    # --- ZOOM AND PAN METHODS ---
    def on_mouse_wheel(self, event):
        """Handle mouse wheel zoom."""
        if self.raw_image is None:
            return

        # Get mouse position relative to canvas
        mouse_x = event.x
        mouse_y = event.y

        # Determine zoom direction
        if event.num == 4 or event.delta > 0:  # Scroll up
            zoom_factor = 1.2
        elif event.num == 5 or event.delta < 0:  # Scroll down
            zoom_factor = 0.8
        else:
            return

        # Calculate new zoom
        new_zoom = self.zoom_factor * zoom_factor
        new_zoom = max(0.1, min(5.0, new_zoom))  # Clamp zoom between 0.1x and 5.0x

        if new_zoom != self.zoom_factor:
            # Zoom towards mouse position
            self.zoom_at_point(mouse_x, mouse_y, new_zoom)

    def zoom_at_point(self, mouse_x, mouse_y, new_zoom):
        """Zoom towards a specific point on the canvas."""
        if self.raw_image is None:
            return

        # Convert mouse position to image coordinates before zoom
        h, w = self.raw_image.shape[:2]
        can_w = self.canvas.winfo_width()
        can_h = self.canvas.winfo_height()

        # Calculate current image position at mouse location
        img_x = (mouse_x - self.offset_x - self.pan_x) / self.scale_factor / self.zoom_factor
        img_y = (mouse_y - self.offset_y - self.pan_y) / self.scale_factor / self.zoom_factor

        # Update zoom
        old_zoom = self.zoom_factor
        self.zoom_factor = new_zoom

        # Adjust pan to keep the point under mouse at the same position
        self.pan_x += (img_x * self.scale_factor * old_zoom) - (img_x * self.scale_factor * new_zoom)
        self.pan_y += (img_y * self.scale_factor * old_zoom) - (img_y * self.scale_factor * new_zoom)

        self.render_canvas()

    def zoom_fit(self):
        """Reset zoom to fit image in canvas."""
        self.zoom_factor = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.render_canvas()

    def reset_view(self):
        """Reset both zoom and pan to original view."""
        self.zoom_factor = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.render_canvas()

    def zoom_in(self):
        """Zoom in by 20%."""
        center_x = self.canvas.winfo_width() // 2
        center_y = self.canvas.winfo_height() // 2
        new_zoom = min(5.0, self.zoom_factor * 1.2)
        self.zoom_at_point(center_x, center_y, new_zoom)

    def zoom_out(self):
        """Zoom out by 20%."""
        center_x = self.canvas.winfo_width() // 2
        center_y = self.canvas.winfo_height() // 2
        new_zoom = max(0.1, self.zoom_factor * 0.8)
        self.zoom_at_point(center_x, center_y, new_zoom)

    def start_pan(self, event):
        """Start panning with middle mouse button."""
        self.is_dragging = True
        self.last_mouse_x = event.x
        self.last_mouse_y = event.y
        self.canvas.config(cursor="fleur")  # Change cursor to indicate dragging

    def do_pan(self, event):
        """Handle panning with middle mouse button."""
        if self.is_dragging:
            dx = event.x - self.last_mouse_x
            dy = event.y - self.last_mouse_y

            self.pan_x += dx
            self.pan_y += dy

            self.last_mouse_x = event.x
            self.last_mouse_y = event.y

            self.render_canvas()

    def end_pan(self, event):
        """End panning."""
        self.is_dragging = False
        self.canvas.config(cursor="")  # Reset cursor

    # --- MODEL LOADING ---
    def start_load_model(self):
        if not HAS_SAM2: return
        self.status_var.set("Loading Model... Please wait.")
        threading.Thread(target=self._load_model_thread, daemon=True).start()

    def _update_device_list(self):
        """Update the device combobox with available devices."""
        devices = ["auto"]
        
        try:
            # Check for CUDA/ROCm (both use torch.cuda.is_available())
            cuda_available = torch.cuda.is_available()
            
            # Detect if it's ROCm (AMD) or CUDA (Nvidia)
            is_rocm = False
            try:
                if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                    is_rocm = True
            except:
                pass
            
            if cuda_available:
                device_count = torch.cuda.device_count()
                for i in range(device_count):
                    try:
                        device_name = torch.cuda.get_device_name(i)
                        if is_rocm:
                            devices.append(f"ROCm:{i} ({device_name})")
                        else:
                            devices.append(f"CUDA:{i} ({device_name})")
                    except:
                        if is_rocm:
                            devices.append(f"ROCm:{i} (AMD GPU)")
                        else:
                            devices.append(f"CUDA:{i} (Nvidia GPU)")
            
            # Check for DirectML (Fallback for AMD on Windows)
            try:
                import torch_directml
                dml_device = torch_directml.device()
                devices.append("DirectML (AMD/Intel/Nvidia)")
            except ImportError:
                pass

        except Exception as e:
            print(f"Error detecting GPUs: {e}")
        
        # Always add CPU option
        devices.append("CPU")
        
        self.cb_device['values'] = devices
        if self.device_var.get() not in devices:
            self.device_var.set("auto")

    def show_gpu_help(self):
        """Show help dialog for GPU installation."""
        is_rocm = hasattr(torch.version, 'hip') and torch.version.hip is not None
        
        help_text = f"""GPU Support Information

NVIDIA GPUs (CUDA):
- Install PyTorch with CUDA support:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

AMD GPUs (ROCm/DirectML):
1. ROCm (Native Performance - Linux/WSL preferred):
   - pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm5.7
   - Note: ROCm support on Windows is limited.

2. DirectML (Better compatibility for AMD on Windows):
   - pip install torch-directml
   - This works on almost all AMD/Intel/Nvidia GPUs on Windows.

Current Environment Status:
- PyTorch Version: {torch.__version__}
- CUDA/ROCm Available: {torch.cuda.is_available()}
- Device Count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}
- ROCm Build Detected: {is_rocm}
"""
        # Check for DirectML
        try:
            import torch_directml
            help_text += "- torch-directml: INSTALLED\n"
        except ImportError:
            help_text += "- torch-directml: NOT FOUND\n"

        help_text += "\nNote: After installing requirements, restart this application."
        
        messagebox.showinfo("GPU Installation Help", help_text)

    def _get_device(self):
        """Get the selected device string or object."""
        device_selection = self.device_var.get()
        
        if device_selection == "auto":
            # Auto-detect: prefer GPU if available
            if torch.cuda.is_available():
                return "cuda"
            else:
                try:
                    import torch_directml
                    return torch_directml.device()
                except ImportError:
                    return "cpu"
        elif device_selection == "CPU":
            return "cpu"
        elif device_selection.startswith("DirectML"):
            try:
                import torch_directml
                return torch_directml.device()
            except ImportError:
                return "cpu"
        elif device_selection.startswith("CUDA:") or device_selection.startswith("ROCm:"):
            # Extract device index
            device_idx = int(device_selection.split(":")[1].split(" ")[0])
            # Set the CUDA device
            torch.cuda.set_device(device_idx)
            return "cuda"
        else:
            return "cpu"

    def _load_model_thread(self):
        try:
            selection = self.model_var.get()
            config_name, checkpoint_path = self.MODEL_OPTIONS[selection]
            
            if not os.path.exists(checkpoint_path):
                self.status_var.set(f"Missing {checkpoint_path}!")
                messagebox.showerror("File Missing", f"Could not find checkpoint:\n{checkpoint_path}\n\nPlease download it from SAM2 repo.")
                return

            device = self._get_device()
            device_name = self.device_var.get()
            print(f"Loading {selection} on {device} ({device_name})...")
            
            # --- DIRECTML CRITICAL FIXES ---
            # 1. DirectML does not support torch.inference_mode (causes version_counter error)
            # 2. DirectML sometimes fails at torch.cat with "The parameter is incorrect"
            # 3. DirectML fails with autocast (bfloat16) on many AMD drivers
            # 4. SAM2 uses BFloat16 in many places which DML doesn't support
            is_dml = "privateuseone" in str(device).lower()
            if is_dml:
                print("DirectML detected: Applying aggressive stability monkeypatches...")
                
                # Patch inference_mode
                torch.inference_mode = torch.no_grad
                
                # Patch all forms of autocast to be a no-op
                def disabled_autocast(*args, **kwargs):
                    @contextlib.contextmanager
                    def dummy_ctx(): yield None
                    return dummy_ctx()
                
                torch.autocast = disabled_autocast
                if hasattr(torch, "amp"): torch.amp.autocast = disabled_autocast
                if hasattr(torch.cuda, "amp"): torch.cuda.amp.autocast = disabled_autocast
                if hasattr(torch.cpu, "amp"): torch.cpu.amp.autocast = disabled_autocast
                
                # Patch torch.cat with CPU fallback for "Parameter is incorrect" OR complex
                _orig_cat = torch.cat
                def dml_safe_cat(tensors, dim=0, out=None):
                    is_complex = any(t.dtype in [torch.complex64, torch.complex128] for t in tensors)
                    if is_complex:
                         # No print here to avoid flooding, complex cat is expected to be CPU-only for now
                         orig_device = tensors[0].device
                         cpu_tensors = [t.cpu() for t in tensors]
                         res = _orig_cat(cpu_tensors, dim=dim)
                         return res.to(orig_device)
                    try:
                        return _orig_cat(tensors, dim=dim, out=out)
                    except RuntimeError as e:
                        if "The parameter is incorrect" in str(e) or "ComplexFloat" in str(e):
                            # Move to CPU for this specific operation
                            orig_device = tensors[0].device
                            cpu_tensors = [t.cpu() for t in tensors]
                            res = _orig_cat(cpu_tensors, dim=dim, out=out.cpu() if out is not None else None)
                            return res.to(orig_device)
                        raise e
                torch.cat = dml_safe_cat

                # Patch torch.polar (Complex creation)
                _orig_polar = torch.polar
                def dml_safe_polar(abs, angle, out=None):
                    if "privateuseone" in str(abs.device).lower():
                        res = _orig_polar(abs.cpu(), angle.cpu())
                        return res # Keep on CPU
                    return _orig_polar(abs, angle, out=out)
                torch.polar = dml_safe_polar

                # Patch torch.view_as_complex
                _orig_view_as_complex = torch.view_as_complex
                def dml_safe_view_as_complex(tensor):
                    if "privateuseone" in str(tensor.device).lower():
                        return _orig_view_as_complex(tensor.cpu())
                    return _orig_view_as_complex(tensor)
                torch.view_as_complex = dml_safe_view_as_complex

                # Aggressive BFloat16 redirection & Complex CPU fallback
                _orig_to = torch.Tensor.to
                def safe_to(self, *args, **kwargs):
                    # Redirect BFloat16 -> Float32
                    if "dtype" in kwargs and kwargs["dtype"] == torch.bfloat16:
                        kwargs["dtype"] = torch.float32
                    if len(args) > 0 and args[0] == torch.bfloat16:
                        args = (torch.float32,) + args[1:]
                    
                    # If tensor is complex, or requested complex, ensure it stays/moves to CPU
                    self_is_complex = self.dtype in [torch.complex64, torch.complex128]
                    req_is_complex = ("dtype" in kwargs and kwargs["dtype"] in [torch.complex64, torch.complex128]) or \
                                     (len(args) > 0 and args[0] in [torch.complex64, torch.complex128])
                    
                    if self_is_complex or req_is_complex:
                        if "device" in kwargs: kwargs["device"] = "cpu"
                        if len(args) > 0 and not isinstance(args[0], torch.dtype):
                            args = ("cpu",) + args[1:]
                        return _orig_to(self, *args, **kwargs)
                        
                    return _orig_to(self, *args, **kwargs)
                torch.Tensor.to = safe_to

                # Intercept tensor factory methods
                def patch_factory(name):
                    orig = getattr(torch, name)
                    def safe_factory(*args, **kwargs):
                        # Redirect BFloat16 -> Float32
                        if "dtype" in kwargs and kwargs["dtype"] == torch.bfloat16:
                            kwargs["dtype"] = torch.float32
                        
                        # Redirect Complex -> CPU
                        if "dtype" in kwargs and kwargs["dtype"] in [torch.complex64, torch.complex128]:
                            kwargs["device"] = "cpu"
                            
                        return orig(*args, **kwargs)
                    setattr(torch, name, safe_factory)
                
                for factory in ["empty", "zeros", "ones", "full", "randn", "rand", "arange", "tensor", "as_tensor"]:
                    if hasattr(torch, factory): patch_factory(factory)

                print("Monkeypatches applied (inference_mode, autocast, torch.cat, bfloat16 redirection, complex fallback).")
            # ----------------------------
            
            if str(device).startswith("cuda"):
                try:
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
                    # Only enable TF32 for CUDA (Nvidia), not ROCm
                    if hasattr(torch.version, 'hip') and torch.version.hip is not None:
                        # ROCm - don't enable TF32
                        pass
                    else:
                        # CUDA - enable TF32 if supported
                        if torch.cuda.get_device_properties(0).major >= 8:
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.backends.cudnn.allow_tf32 = True
                except Exception as e:
                    print(f"Warning: Could not enable GPU optimizations: {e}")
            elif "privateuseone" in str(device).lower(): # DirectML
                 print("DirectML detected, using Float32 for stability.")
                 # DirectML typically works best with float32 for SAM2 unless specifically handled

            # Reload predictor
            self.predictor = build_sam2_video_predictor(config_name, checkpoint_path, device=device)
            
            # --- DIRECTML STABILITY ---
            # Cast predictor to float32 for DirectML to avoid "The parameter is incorrect" and slowness
            if is_dml:
                print("DirectML detected: Casting predictor to Float32")
                self.predictor.to(torch.float32)
            # ---------------------------

            self.is_model_loaded = True
            
            # Re-init state if video is already loaded
            if self.temp_dir and len(self.frame_paths) > 0:
                self.inference_state = self.predictor.init_state(video_path=self.temp_dir)
                self.status_var.set(f"Model Loaded ({selection}) on {device_name}.")
            else:
                self.status_var.set(f"Model Loaded ({selection}) on {device_name}. Waiting for media.")
                
        except Exception as e:
            self.status_var.set("Error loading model.")
            print(e)
            messagebox.showerror("Error", f"Failed to load SAM2.\n{e}")

    # --- MEDIA HANDLING ---

    def ask_media(self):
        file_types = [
            ("Video/Image", "*.mp4 *.mkv *.avi *.jpg *.jpeg *.png *.bmp *.webp"),
            ("All Files", "*.*")
        ]
        path = filedialog.askopenfilename(filetypes=file_types)
        if path:
            self.process_media(path)

    def paste_media(self):
        """Handle pasting images from clipboard."""
        if not self.is_model_loaded:
            messagebox.showwarning("Wait", "Please Load Model first.")
            return

        try:
            img_data = ImageGrab.grabclipboard()
            if self.temp_dir: shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = tempfile.mkdtemp()
            
            if isinstance(img_data, Image.Image):
                target_path = os.path.join(self.temp_dir, "clipboard_paste.png")
                img_data.save(target_path)
                self.process_media(target_path, is_paste=True)
                
            elif isinstance(img_data, list) and len(img_data) > 0:
                file_path = img_data[0]
                if os.path.isfile(file_path):
                    self.process_media(file_path)
            else:
                self.status_var.set("Clipboard does not contain a supported image.")
                
        except Exception as e:
            messagebox.showerror("Paste Error", f"Failed to paste: {e}")

    def process_media(self, path, is_paste=False):
        if not self.is_model_loaded:
            messagebox.showwarning("Wait", "Please Load Model first.")
            return


        self.media_path = path
        ext = os.path.splitext(path)[1].lower()
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        self.is_static_image = (ext in image_exts) or is_paste
        
        self.status_var.set("Processing Media...")
        self.root.update()
        
        if not is_paste and self.temp_dir: 
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            self.temp_dir = tempfile.mkdtemp()
        elif not self.temp_dir:
            self.temp_dir = tempfile.mkdtemp()

        self.frame_paths = []
        
        if self.is_static_image:
            img = cv2.imread(path)
            if img is None:
                messagebox.showerror("Error", "Could not read image.")
                return
            out_path = os.path.join(self.temp_dir, "00000.jpg")

            # Validate image data
            if img is None or img.size == 0:
                messagebox.showerror("Error", "Invalid image data.")
                return

            try:
                success = cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not success:
                    messagebox.showerror("Error", "Failed to save image.")
                    return
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {e}")
                return
            self.frame_paths = [out_path]
            self.total_frames = 1
            self.fps = 1.0
            
            self.btn_back.state(["disabled"])
            self.btn_fwd.state(["disabled"])
            self.slider.state(["disabled"])
            self.btn_frame_back.state(["disabled"])
            self.btn_frame_forward.state(["disabled"])
            
        else:
            self.status_var.set("Extracting video frames...")
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                messagebox.showerror("Error", f"Could not open video file: {path}")
                return

            self.fps = cap.get(cv2.CAP_PROP_FPS)
            total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.total_frames = 0

            count = 0

            while True:
                ret, frame = cap.read()
                if not ret: break

                # Validate frame data
                if frame is None or frame.size == 0:
                    count += 1
                    continue

                fname = os.path.join(self.temp_dir, f"{count:05d}.jpg")

                try:
                    # High-quality JPEG (95% quality for minimal artifacts)
                    success = cv2.imwrite(fname, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if success:
                        self.frame_paths.append(fname)
                except Exception as e:
                    continue

                count += 1
                if count % 50 == 0:
                    self.status_var.set(f"Extracted {count}/{total_est}...")
                    self.root.update()
            
            self.total_frames = count
            cap.release()

            # Extraction complete

            # Verify we have frames
            if self.total_frames == 0:
                messagebox.showerror("Error", "No frames could be extracted from video.\nThis might indicate a codec issue or corrupted video.")
                return

            self.btn_back.state(["!disabled"])
            self.btn_fwd.state(["!disabled"])
            self.slider.state(["!disabled"])
            # Enable frame navigation buttons for videos
            if not self.is_static_image:
                self.btn_frame_back.state(["!disabled"])
                self.btn_frame_forward.state(["!disabled"])

        self.status_var.set("Initializing Memory Bank...")

        try:
            self.inference_state = self.predictor.init_state(video_path=self.temp_dir)
            self.annotations = {}
            self.slider.config(to=max(0, self.total_frames - 1))
            self.seek_to(0)
            self.status_var.set("Ready. Left Click(+), Right Click(-).")
        except Exception as e:
             messagebox.showerror("SAM2 Error", f"Failed to init SAM2 state:\n{e}")

    # --- NAVIGATION & SEGMENTATION ---

    def seek_to(self, idx):
        idx = max(0, min(idx, self.total_frames - 1))
        self.current_frame_idx = idx
        self.slider_var.set(idx)
        self.lbl_frame.config(text=f"{idx} / {self.total_frames}")


        if self.frame_paths:
            img = cv2.imread(self.frame_paths[idx])
            self.raw_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.render_canvas()

    def on_seek(self, val):
        self.seek_to(int(float(val)))

    def frame_back(self):
        """Navigate to previous frame."""
        if self.total_frames > 0:
            current = self.current_frame_idx
            self.seek_to(max(0, current - 1))

    def frame_forward(self):
        """Navigate to next frame."""
        if self.total_frames > 0:
            current = self.current_frame_idx
            self.seek_to(min(self.total_frames - 1, current + 1))

    def _get_annotation(self, idx):
        if idx not in self.annotations:
            self.annotations[idx] = {'mask': None, 'points': [], 'labels': []}
        return self.annotations[idx]

    def on_click(self, event, label):
        if not self.inference_state: return
        if self.scale_factor <= 0: return

        cx_canvas = event.x
        cy_canvas = event.y
        x_no_offset = cx_canvas - self.offset_x
        y_no_offset = cy_canvas - self.offset_y
        total_scale = self.scale_factor * self.zoom_factor
        ix = int(x_no_offset / total_scale)
        iy = int(y_no_offset / total_scale)

        ih, iw = self.raw_image.shape[:2]

        if 0 <= ix < iw and 0 <= iy < ih:
            if self.exclusion_mode.get():
                # Exclusion mode - create global exclusion zones
                ann = self._get_exclusion_annotation()
                ann['points'].append([ix, iy])
                ann['labels'].append(label)

                _, out_obj_ids, out_mask_logits = self.predictor.add_new_points(
                    inference_state=self.inference_state,
                    frame_idx=self.current_frame_idx,
                    obj_id=2,  # Use different object ID for exclusions
                    points=np.array(ann['points'], dtype=np.float32),
                    labels=np.array(ann['labels'], dtype=np.int32),
                )

                if 2 in out_obj_ids:
                    idx = out_obj_ids.index(2)
                    mask = (out_mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                    ann['mask'] = mask.astype(np.uint8)

                self.status_var.set("Added exclusion zone point")
            else:
                # Normal segmentation mode
                ann = self._get_annotation(self.current_frame_idx)
                ann['points'].append([ix, iy])
                ann['labels'].append(label)

                _, out_obj_ids, out_mask_logits = self.predictor.add_new_points(
                    inference_state=self.inference_state,
                    frame_idx=self.current_frame_idx,
                    obj_id=1,
                    points=np.array(ann['points'], dtype=np.float32),
                    labels=np.array(ann['labels'], dtype=np.int32),
                )

                if 1 in out_obj_ids:
                    idx = out_obj_ids.index(1)
                    mask = (out_mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                    mask = mask.astype(np.uint8)
                    # Apply exclusion zones if they exist
                    mask = self.apply_exclusion_zones(mask, self.current_frame_idx)
                    ann['mask'] = mask

            self.render_canvas()

    def undo_last_point(self):
        """Undo the last segmentation point added to current frame."""
        if not self.inference_state:
            return

        if self.exclusion_mode.get():
            # Undo global exclusion zone point
            ann = self._get_exclusion_annotation()
            obj_id = 2
            status_msg = "Undid exclusion zone point"
        else:
            # Undo normal segmentation point
            ann = self._get_annotation(self.current_frame_idx)
            obj_id = 1
            status_msg = "Undid segmentation point"

        # Check if there are points to undo
        if not ann['points']:
            return

        # Remove the last point and label
        ann['points'].pop()
        ann['labels'].pop()

        # If no points left, clear the mask
        if not ann['points']:
            ann['mask'] = None
            self.render_canvas()
            self.status_var.set(status_msg)
            return

        # Re-run segmentation with remaining points
        try:
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points(
                inference_state=self.inference_state,
                frame_idx=self.current_frame_idx,
                obj_id=obj_id,
                points=np.array(ann['points'], dtype=np.float32),
                labels=np.array(ann['labels'], dtype=np.int32),
            )

            if obj_id in out_obj_ids:
                idx = out_obj_ids.index(obj_id)
                mask = (out_mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                mask = mask.astype(np.uint8)
                ann['mask'] = mask
            else:
                ann['mask'] = None

        except Exception as e:
            print(f"Error during undo segmentation: {e}")
            ann['mask'] = None

        self.render_canvas()
        self.status_var.set(status_msg)

    def refine_current_frame(self):
        """Refine the segmentation on the current frame by re-running with existing points."""
        if not self.inference_state:
            return

        ann = self._get_annotation(self.current_frame_idx)

        # Check if there are points to refine with
        if not ann['points']:
            self.status_var.set("No points to refine with - add points first")
            return

        try:
            self.status_var.set("Refining current frame...")

            # Re-run segmentation with existing points
            _, out_obj_ids, out_mask_logits = self.predictor.add_new_points(
                inference_state=self.inference_state,
                frame_idx=self.current_frame_idx,
                obj_id=1,
                points=np.array(ann['points'], dtype=np.float32),
                labels=np.array(ann['labels'], dtype=np.int32),
            )

            if 1 in out_obj_ids:
                idx = out_obj_ids.index(1)
                mask = (out_mask_logits[idx] > 0.0).cpu().numpy().squeeze()
                mask = mask.astype(np.uint8)

                # Apply exclusion zones
                mask = self.apply_exclusion_zones(mask)

                ann['mask'] = mask
                self.status_var.set("Frame refined")
            else:
                self.status_var.set("Refinement failed - try adding more points")

        except Exception as e:
            print(f"Refinement error: {e}")
            self.status_var.set("Refinement failed")

        self.render_canvas()

    def on_right_click(self, event):
        """Handle right click - add negative point."""
        self.on_click(event, 0)





    # --- EXCLUSION ZONES METHODS ---
    def _get_exclusion_annotation(self):
        """Get the global exclusion annotation."""
        return self.exclusion_zone

    def clear_current_exclusions(self):
        """Clear the global exclusion zone."""
        self.exclusion_zone = {'mask': None, 'points': [], 'labels': []}
        self.render_canvas()
        self.status_var.set("Cleared exclusion zone")

    def clear_all_exclusions(self):
        """Clear the global exclusion zone (same as clear_current_exclusions for global zone)."""
        self.clear_current_exclusions()

    def apply_exclusion_zones(self, mask, frame_idx=None):
        """
        Apply global exclusion zone to a mask.

        Args:
            mask: Binary mask (numpy array)

        Returns:
            Modified mask with exclusion zones applied
        """
        if self.exclusion_zone['mask'] is None:
            return mask

        mode = self.exclusion_zone_mode.get()

        if mode == "subtract":
            # Subtract exclusion zones from the main mask
            modified_mask = mask.copy()
            modified_mask[self.exclusion_zone['mask'] == 1] = 0
            return modified_mask

        elif mode == "add_touching":
            # Add exclusion zone pixels that touch the main mask
            return self._apply_add_touching(mask)

        return mask

    def _apply_add_touching(self, mask):
        """
        Add only the pixels where main mask touches exclusion zone (boundary intersection).

        Args:
            mask: Binary mask (numpy array)

        Returns:
            Modified mask with only boundary-touching exclusion pixels added
        """
        exclusion_mask = self.exclusion_zone['mask']
        if exclusion_mask is None:
            return mask

        # Create a copy of the mask to modify
        modified_mask = mask.copy()

        # Find pixels where main mask directly intersects with exclusion zone
        # Dilate the main mask by 1 pixel to find adjacent touching pixels
        kernel = np.ones((3, 3), np.uint8)
        dilated_main = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)

        # Intersecting pixels are where dilated main mask overlaps with exclusion zone
        intersecting_pixels = (dilated_main == 1) & (exclusion_mask == 1)

        # Add only these intersecting pixels to the main mask
        modified_mask[intersecting_pixels] = 1

        return modified_mask

    # --- MANUAL CLIP IMPORT FEATURE ---
    def parse_ass_clip_to_mask(self, clip_str, width, height):
        """
        Parses an Aegisub vector string (m, l, b commands) and 
        returns a binary uint8 mask for SAM2.
        """
        # Create black canvas
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # Regex to find all numbers (float or int)
        coords = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", clip_str)]
        
        if len(coords) < 2:
            return None
        
        # Reshape to (N, 2)
        points = np.array(coords).reshape(-1, 2).astype(np.int32)
        
        # Fill the polygon (white on black)
        # Even if it contains Bezier control points, treating them as poly vertices
        # is usually close enough for a "prompt" mask.
        cv2.fillPoly(mask, [points], 1)
        return mask

    def import_clip_mask(self):
        r"""
        Asks user for a \clip string, converts to mask, and feeds to SAM2.
        """
        if not self.inference_state or self.raw_image is None:
            messagebox.showwarning("Error", "Load video/image first.")
            return

        clip_str = simpledialog.askstring("Import Clip", "Paste Aegisub vector (e.g., m 10 10 l 20 20...):")
        if not clip_str: return

        # Remove \clip() wrapper if present
        if "\\clip" in clip_str:
            match = re.search(r'\\clip\(([^)]+)\)', clip_str)
            if match:
                clip_str = match.group(1)
            else:
                clip_str = clip_str.replace("\\clip(", "").replace(")", "")

        h, w = self.raw_image.shape[:2]
        try:
            mask = self.parse_ass_clip_to_mask(clip_str, w, h)
            if mask is None:
                raise ValueError("Could not parse coordinates.")
            
            # Apply color avoidance if enabled
            mask = self.apply_color_avoidance(mask, self.raw_image)

            # Save to annotations for display
            ann = self._get_annotation(self.current_frame_idx)
            ann['mask'] = mask
            
            # --- FEED MASK TO SAM2 ---
            _, _, _ = self.predictor.add_new_mask(
                inference_state=self.inference_state,
                frame_idx=self.current_frame_idx,
                obj_id=1,
                mask=mask.astype(np.float32) 
            )
            
            self.status_var.set("Imported manual mask as prompt!")
            self.render_canvas()
            
        except Exception as e:
            messagebox.showerror("Import Error", f"Failed to import clip:\n{e}")

    # --- TRACKING ---

    def reset_current_frame(self):
        if not self.inference_state: return
        if self.current_frame_idx in self.annotations:
            self.annotations[self.current_frame_idx] = {'mask': None, 'points': [], 'labels': []}
        self.render_canvas()

    def clear_all_frames(self):
        """Clear all masks and points from all frames."""
        self.annotations.clear()
        self.render_canvas()
        self.status_var.set("Cleared all tracked frames")

    def start_tracking(self, reverse=False):
        if not self.inference_state or self.is_static_image: return
        self.is_tracking = True
        direction = "Backward" if reverse else "Forward"
        self.status_var.set(f"Tracking {direction}...")
        threading.Thread(target=self._tracking_loop, args=(reverse,), daemon=True).start()

    def stop_tracking(self):
        self.is_tracking = False

    def track_single_frame_back(self):
        """Track one frame backward from current position."""
        if not self.inference_state or self.is_static_image: return
        if self.current_frame_idx <= 0: return

        target_frame = self.current_frame_idx - 1
        self._track_single_frame(target_frame, reverse=True)

    def track_single_frame_forward(self):
        """Track one frame forward from current position."""
        if not self.inference_state or self.is_static_image: return
        if self.current_frame_idx >= self.total_frames - 1: return

        target_frame = self.current_frame_idx + 1
        self._track_single_frame(target_frame, reverse=False)

    def _track_single_frame(self, target_frame, reverse=False):
        """Track a single frame forward or backward."""
        try:
            self.status_var.set(f"Tracking single frame...")

            # Use SAM2's propagate_in_video for single frame
            for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                self.inference_state,
                start_frame_idx=self.current_frame_idx,
                reverse=reverse
            ):
                if out_frame_idx == target_frame:  # Only process the target frame
                    if 1 in out_obj_ids:
                        idx = out_obj_ids.index(1)
                        mask_logit = out_mask_logits[idx]
                        mask = (mask_logit > 0.0).cpu().numpy().squeeze().astype(np.uint8)

                        # Apply exclusion zones
                        mask = self.apply_exclusion_zones(mask)

                        ann = self._get_annotation(out_frame_idx)
                        ann['mask'] = mask


                    # Jump to the tracked frame
                    self.seek_to(target_frame)
                    break

            self.status_var.set("Single frame tracking complete")

        except Exception as e:
            print(f"Single frame tracking error: {e}")
            self.status_var.set("Single frame tracking failed")

    def _tracking_loop(self, reverse):
        try:
            # Track from current position to end/beginning of video
            start_idx = self.current_frame_idx
            end_idx = 0 if reverse else self.total_frames - 1
            step = -1 if reverse else 1

            # First, try SAM2's automatic propagation
            sam2_tracked_frames = set()
            try:
                for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                    self.inference_state,
                    start_frame_idx=start_idx,
                    reverse=reverse
                ):
                    if not self.is_tracking: break
                    sam2_tracked_frames.add(out_frame_idx)
                    if 1 in out_obj_ids:
                        idx = out_obj_ids.index(1)
                        mask_logit = out_mask_logits[idx]
                        mask = (mask_logit > 0.0).cpu().numpy().squeeze().astype(np.uint8)

                    # Apply exclusion zones to the tracked result
                    mask = self.apply_exclusion_zones(mask, out_frame_idx)
                    ann = self._get_annotation(out_frame_idx)
                    ann['mask'] = mask

                    if out_frame_idx % 2 == 0 or out_frame_idx == start_idx:
                         self.root.after(1, lambda f=out_frame_idx: self.seek_to(f))
            except Exception as e:
                print(f"SAM2 propagation error: {e}")

            # Extend tracking to any remaining frames at the end
            # Find the last successfully tracked frame and mask
            last_tracked_mask = None
            max_tracked_frame = max(sam2_tracked_frames) if sam2_tracked_frames else start_idx

            # Get the mask from the last tracked frame
            ann = self.annotations.get(max_tracked_frame)
            if ann and ann.get('mask') is not None:
                last_tracked_mask = ann['mask']
            else:
                last_tracked_mask = None

            if last_tracked_mask is not None:
                # Fill any remaining frames with the last known mask
                for frame_idx in range(max_tracked_frame + step, end_idx + step, step):
                    if not self.is_tracking: break
                    if frame_idx in sam2_tracked_frames:
                        continue  # Already tracked by SAM2

                    # Get annotation for this frame
                    ann = self._get_annotation(frame_idx)

                    # Only fill if no mask exists
                    if ann['mask'] is None:
                        # Apply exclusion zones to the copied mask for this frame
                        modified_mask = self.apply_exclusion_zones(last_tracked_mask, frame_idx)
                        ann['mask'] = modified_mask.copy()
                        print(f"Filled frame {frame_idx} with mask from frame {max_tracked_frame}")

                if frame_idx % 3 == 0:  # Update UI less frequently for manual frames
                    self.root.after(1, lambda f=frame_idx: self.seek_to(f))

            self.is_tracking = False
            self.root.after(1, lambda: self.status_var.set("Tracking Finished."))
        except Exception as e:
            print(f"Tracking Error: {e}")
            self.is_tracking = False

    def render_canvas(self, _=None):
        if self.raw_image is None: return

        self.canvas.delete("all")
        display_img = self.raw_image.copy()
        ann = self.annotations.get(self.current_frame_idx)

        # Draw main segmentation mask
        if ann and ann['mask'] is not None:
            mask = ann['mask']

            # Enhanced edge-aware smoothing and refinement
            # First, detect edges in the original image to guide mask refinement
            if hasattr(self, 'raw_image') and self.raw_image is not None:
                # Convert to grayscale for edge detection
                gray = cv2.cvtColor(self.raw_image, cv2.COLOR_RGB2GRAY)

                # Multi-scale edge detection for better edge finding
                edges1 = cv2.Canny(gray, 50, 150)  # Standard edges
                edges2 = cv2.Canny(gray, 30, 100)  # More sensitive edges
                edges3 = cv2.Canny(gray, 100, 200)  # Less sensitive edges

                # Combine edge detections
                combined_edges = cv2.bitwise_or(cv2.bitwise_or(edges1, edges2), edges3)

                # Dilate edges slightly to create edge regions
                edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                edge_regions = cv2.dilate(combined_edges, edge_kernel, iterations=1)

                # Refine mask using detected edges
                # Expand mask slightly into edge regions where appropriate
                mask_expanded = cv2.dilate(mask.astype(np.uint8), edge_kernel, iterations=1)

                # Only keep expansions that align with detected edges
                edge_guided_expansion = cv2.bitwise_and(mask_expanded, edge_regions)
                refined_mask = cv2.bitwise_or(mask.astype(np.uint8), edge_guided_expansion)

                # Clean up with morphological operations
                refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, edge_kernel, iterations=1)
                mask = refined_mask

            # Apply smoothing to the refined mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            smoothed_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
            smoothed_mask = cv2.GaussianBlur(smoothed_mask, (5, 5), 1.5)

            # Create edge mask for anti-aliased border drawing
            edge_mask = cv2.Canny(smoothed_mask, 50, 150)
            edge_mask = cv2.dilate(edge_mask, np.ones((2, 2), np.uint8), iterations=1)

            # Create overlay with the smoothed mask
            overlay = np.zeros_like(display_img)
            overlay[smoothed_mask == 1] = self.COLOR_MASK

            # Add anti-aliased border effect
            border_overlay = np.zeros_like(display_img)
            border_overlay[edge_mask > 0] = self.COLOR_MASK
            border_overlay = cv2.GaussianBlur(border_overlay, (3, 3), 0.5)

            # Combine overlays
            display_img = cv2.addWeighted(display_img, 1.0, overlay, 0.4, 0)
            display_img = cv2.addWeighted(display_img, 1.0, border_overlay, 0.3, 0)


        # Draw exclusion zones - always visible, color depends on mode
        if self.exclusion_zone['mask'] is not None:
            mask = self.exclusion_zone['mask']

            # Apply same edge-aware refinement as main segments
            if hasattr(self, 'raw_image') and self.raw_image is not None:
                gray = cv2.cvtColor(self.raw_image, cv2.COLOR_RGB2GRAY)
                edges1 = cv2.Canny(gray, 50, 150)
                edges2 = cv2.Canny(gray, 30, 100)
                edges3 = cv2.Canny(gray, 100, 200)
                combined_edges = cv2.bitwise_or(cv2.bitwise_or(edges1, edges2), edges3)
                edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                edge_regions = cv2.dilate(combined_edges, edge_kernel, iterations=1)

                mask_expanded = cv2.dilate(mask.astype(np.uint8), edge_kernel, iterations=1)
                edge_guided_expansion = cv2.bitwise_and(mask_expanded, edge_regions)
                refined_mask = cv2.bitwise_or(mask.astype(np.uint8), edge_guided_expansion)
                refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, edge_kernel, iterations=1)
                mask = refined_mask

            # Apply smoothing to the refined mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            smoothed_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
            smoothed_mask = cv2.GaussianBlur(smoothed_mask, (5, 5), 1.5)

            mode = self.exclusion_zone_mode.get()

            if mode == "subtract":
                exclusion_color = (255, 100, 100)  # Reddish color for subtract mode
            else:  # add_touching
                exclusion_color = (100, 255, 100)  # Greenish color for add_touching mode

            # Create overlay with the smoothed mask
            overlay = np.zeros_like(display_img)
            overlay[smoothed_mask == 1] = exclusion_color

            # Create anti-aliased border
            edge_mask = cv2.Canny(smoothed_mask, 50, 150)
            edge_mask = cv2.dilate(edge_mask, np.ones((2, 2), np.uint8), iterations=1)

            border_overlay = np.zeros_like(display_img)
            border_overlay[edge_mask > 0] = exclusion_color
            border_overlay = cv2.GaussianBlur(border_overlay, (3, 3), 0.5)

            # Combine overlays
            display_img = cv2.addWeighted(display_img, 1.0, overlay, 0.4, 0)
            display_img = cv2.addWeighted(display_img, 1.0, border_overlay, 0.3, 0)

        h, w = display_img.shape[:2]
        can_w = self.canvas.winfo_width()
        can_h = self.canvas.winfo_height()
        if can_w <= 1: can_w = 800
        if can_h <= 1: can_h = 600

        # Calculate base scale to fit image in canvas
        scale_w = can_w / w
        scale_h = can_h / h
        self.scale_factor = min(scale_w, scale_h)

        # Apply zoom factor
        total_scale = self.scale_factor * self.zoom_factor
        new_w = int(w * total_scale)
        new_h = int(h * total_scale)

        # Calculate centering offsets
        center_offset_x = (can_w - new_w) // 2
        center_offset_y = (can_h - new_h) // 2

        # Apply panning
        self.offset_x = center_offset_x + self.pan_x
        self.offset_y = center_offset_y + self.pan_y

        # Resize image with zoom
        if self.zoom_factor > 1.0:
            interpolation = cv2.INTER_CUBIC  # Better quality for zoom in
        else:
            interpolation = cv2.INTER_AREA   # Better quality for zoom out

        resized = cv2.resize(display_img, (new_w, new_h), interpolation=interpolation)
        self.tk_img = ImageTk.PhotoImage(Image.fromarray(resized))
        self.canvas.create_image(self.offset_x, self.offset_y, anchor=tk.NW, image=self.tk_img)

        if ann:
            for i, (px, py) in enumerate(ann['points']):
                cx = (px * total_scale) + self.offset_x
                cy = (py * total_scale) + self.offset_y
                color = "#00ff00" if ann['labels'][i] == 1 else "#ff0000"
                r = 5
                self.canvas.create_oval(cx-r, cy-r, cx+r, cy+r, fill=color, outline="white", width=2)


    # --- EXPORT LOGIC ---

    def _poly_to_bezier(self, points):
        """Converts polygon points to Aegisub bezier clip string."""
        if len(points) < 3: return ""
        pts = [p[0] for p in points]
        n = len(pts)
        clip_str = f"m {pts[0][0]} {pts[0][1]} "
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            cp1_x = int(p1[0] + (p2[0] - p0[0]) / 6)
            cp1_y = int(p1[1] + (p2[1] - p0[1]) / 6)
            cp2_x = int(p2[0] - (p3[0] - p1[0]) / 6)
            cp2_y = int(p2[1] - (p3[1] - p1[1]) / 6)
            dest_x = p2[0]
            dest_y = p2[1]
            clip_str += f"b {cp1_x} {cp1_y} {cp2_x} {cp2_y} {dest_x} {dest_y} "
        return clip_str.strip()

    def _get_contours_string(self, mask):
        # Use high accuracy mode if enabled (keeps ALL contour points)
        approx_method = cv2.CHAIN_APPROX_NONE if self.high_accuracy_mode.get() else cv2.CHAIN_APPROX_SIMPLE
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, approx_method)
        if not contours: return None
        final_clip = ""
        for cnt in contours:
            if self.high_accuracy_mode.get():
                # In high accuracy mode, use all contour points directly
                approx = cnt
            else:
                # In normal mode, use polygon approximation
                approx = cv2.approxPolyDP(cnt, self.epsilon_val, True)

            if len(approx) < 3: continue
            if self.use_curves.get():
                final_clip += self._poly_to_bezier(approx) + " "
            else:
                start = approx[0][0]
                final_clip += f"m {start[0]} {start[1]} "
                for p in approx[1:]:
                    final_clip += f"l {p[0][0]} {p[0][1]} "
                final_clip += " "
        return final_clip.strip()

    def copy_current_clip(self):
        # Check if we have multiple frames with masks
        frames_with_masks = [f for f, ann in self.annotations.items() if ann.get('mask') is not None]

        if not frames_with_masks:
            self.status_var.set("No masks found to copy.")
            return

        if len(frames_with_masks) == 1:
            # Single frame - use original behavior
            ann = self.annotations[frames_with_masks[0]]
            # Apply exclusion zones if they exist
            mask = self.apply_exclusion_zones(ann['mask'], frames_with_masks[0])
            clip_str = self._get_contours_string(mask)
            if clip_str:
                clip_command = self.clip_type.get()
                final_text = f"\\{clip_command}({clip_str})"
                self.root.clipboard_clear()
                self.root.clipboard_append(final_text)
                self.root.update()
                mode = "Curves" if self.use_curves.get() else "Poly"
                accuracy = "High Accuracy" if self.high_accuracy_mode.get() else f"ε={self.epsilon_val:.3f}"
                self.status_var.set(f"Copied {mode} \\{clip_command} ({accuracy}) to clipboard!")
            else:
                self.status_var.set("Mask too small or invalid.")
            return

        # Multiple frames - create separate clip commands for each frame
        clip_commands = []
        clip_command_type = self.clip_type.get()

        for frame_idx in sorted(frames_with_masks):
            mask = self.annotations[frame_idx]['mask']
            # Apply exclusion zones for this frame
            mask = self.apply_exclusion_zones(mask, frame_idx)
            clip_str = self._get_contours_string(mask)

            if clip_str:
                clip_commands.append(f"\\{clip_command_type}({clip_str})")

        if clip_commands:
            # Join all clip commands with newlines
            final_text = "\n".join(clip_commands)
            self.root.clipboard_clear()
            self.root.clipboard_append(final_text)
            self.root.update()
            mode = "Curves" if self.use_curves.get() else "Poly"
            accuracy = "High Accuracy" if self.high_accuracy_mode.get() else f"ε={self.epsilon_val:.3f}"
            self.status_var.set(f"Copied {len(clip_commands)} separate {mode} \\{clip_command_type} commands ({accuracy}) to clipboard!")
        else:
            self.status_var.set("No valid masks found to copy.")

    def export_ass(self):
        if not self.annotations: return
        path = filedialog.asksaveasfilename(defaultextension=".ass", filetypes=[("Aegisub", "*.ass")])
        if not path: return
        
        lines = []
        lines.append("[Script Info]")
        lines.append(f"Title: SAM2 Segmentation Export")
        if self.raw_image is not None:
            lines.append(f"PlayResX: {self.raw_image.shape[1]}")
            lines.append(f"PlayResY: {self.raw_image.shape[0]}")
        lines.append("")
        lines.append("[V4+ Styles]")
        lines.append("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding")
        lines.append("Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1")
        lines.append("")
        lines.append("[Events]")
        lines.append("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text")
        
        annotations_to_export = self.annotations

        sorted_frames = sorted(annotations_to_export.keys())

        for f in sorted_frames:
            mask = annotations_to_export[f]['mask']
            if mask is None: continue
            
            clip_str = self._get_contours_string(mask)
            if not clip_str: continue
            
            s = self._fmt_time(f / self.fps)
            e = self._fmt_time((f+1) / self.fps)
            
            clip_command = self.clip_type.get()
            lines.append(f"Dialogue: 0,{s},{e},Default,,0,0,0,,{{\\{clip_command}({clip_str})}}")
            
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        accuracy_info = "High Accuracy Mode" if self.high_accuracy_mode.get() else f"Epsilon: {self.epsilon_val:.3f}"
        mode_info = "Curves" if self.use_curves.get() else "Polygon"
        clip_info = f"\\{self.clip_type.get()}"

        messagebox.showinfo("Done", f"Export complete.\nClip Type: {clip_info}\nMode: {mode_info}\nAccuracy: {accuracy_info}")



    def _fmt_time(self, seconds):
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = seconds % 60
        cs = int((s - int(s)) * 100)
        return f"{h}:{m:02d}:{int(s):02d}.{cs:02d}"

if __name__ == "__main__":
    root = tk.Tk()
    app = SAM2AegisubApp(root)
    root.mainloop()