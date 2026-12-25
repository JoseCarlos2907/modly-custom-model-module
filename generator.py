import os
import sys
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

try:
    from rembg import remove as rembg_remove
except ImportError:
    rembg_remove = None

EXTENSION_DIR = Path(__file__).parent.resolve()
MODEL_REPO = "tencent/Hunyuan3D-2mv"

VIEW_SLOTS = ["front", "back", "left", "right"]


class Hunyuan3DMultiviewGenerator:
    """
    Wraps the Hunyuan3D-2mv shape (and optional texture) pipeline.
    """

    def __init__(self, model_dir=None, workspace_dir=None):
        self.model_dir = model_dir
        self.workspace_dir = workspace_dir
        self.shape_pipeline = None
        self.texture_pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    def load(self, model_variant: Optional[str] = None, **kwargs):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        # Parche temporal para evitar el RuntimeError de SingleImageEncoder
        # cuando la versión de transformers no coincide con las claves del checkpoint.
        orig_load_state_dict = torch.nn.Module.load_state_dict

        def _patched_load_state_dict(mod, state_dict, strict=True, assign=False):
            if mod.__class__.__name__ == "SingleImageEncoder":
                return orig_load_state_dict(mod, state_dict, strict=False, assign=assign)
            return orig_load_state_dict(mod, state_dict, strict=strict, assign=assign)

        torch.nn.Module.load_state_dict = _patched_load_state_dict
        try:
            self.shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
                MODEL_REPO,
                subfolder="hunyuan3d-dit-v2-mv",
                device=self.device,
            )
        finally:
            # Restauramos el comportamiento original de PyTorch inmediatamente después
            torch.nn.Module.load_state_dict = orig_load_state_dict

        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            self.texture_pipeline = Hunyuan3DPaintPipeline.from_pretrained(
                MODEL_REPO,
                subfolder="hunyuan3d-paint-v2-mv",
                device=self.device,
            )
        except Exception as e:
            print(f"[hunyuan3d-mv] texture pipeline unavailable, shape-only mode: {e}")
            self.texture_pipeline = None

        return self

    # ------------------------------------------------------------------
    # Preprocess
    # ------------------------------------------------------------------
    def _load_and_clean(self, image_path: str) -> Image.Image:
        img = Image.open(image_path)
        if rembg_remove is not None and img.mode != "RGBA":
            img = rembg_remove(img)
        return img.convert("RGBA")

    def _collect_views(self, images) -> dict:
        views = {}
        if isinstance(images, list):
            for idx, path in enumerate(images):
                if path and idx < len(VIEW_SLOTS):
                    views[VIEW_SLOTS[idx]] = self._load_and_clean(path)
        elif isinstance(images, dict):
            for slot in VIEW_SLOTS:
                path = images.get(slot)
                if path:
                    views[slot] = self._load_and_clean(path)
        elif isinstance(images, str) and images:
            views["front"] = self._load_and_clean(images)

        if "front" not in views:
            raise ValueError("hunyuan3d-mv requires at least a 'front' reference image")
        return views

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    def run(
        self,
        images,
        output_path: str,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        octree_resolution: int = 256,
        generate_texture: bool = True,
        seed: Optional[int] = None,
        **kwargs,
    ) -> str:
        if self.shape_pipeline is None:
            raise RuntimeError("Generator not loaded -- call load() first")

        views = self._collect_views(images)

        generator = None
        if seed is not None and seed >= 0:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        mesh = self.shape_pipeline(
            image=views,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            generator=generator,
        )[0]

        if generate_texture and self.texture_pipeline is not None:
            mesh = self.texture_pipeline(mesh, image=views)
        elif generate_texture and self.texture_pipeline is None:
            print("[hunyuan3d-mv] texture requested but pipeline unavailable; exporting shape-only mesh")

        mesh.export(output_path)
        return output_path

	def generate(self, model_input, params=None, progress_cb=None, cancel_evt=None):
        import tempfile

        params = params or {}
        if progress_cb:
            progress_cb(10, "Preparando imágenes...")

        # Crear una ruta temporal en el workspace para guardar el .glb generado
        out_dir = Path(self.workspace_dir) if self.workspace_dir else Path(tempfile.gettempdir())
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "hunyuan3d_mv_output.glb")

        num_inference_steps = int(params.get("num_inference_steps", 30))
        octree_resolution = int(params.get("octree_resolution", 380))
        guidance_scale = float(params.get("guidance_scale", 5.0))
        seed = params.get("seed", -1)
        if seed is not None and int(seed) < 0:
            seed = None

        if progress_cb:
            progress_cb(30, "Generando malla 3D...")

        result_path = self.run(
            images=model_input,
            output_path=output_path,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            generate_texture=params.get("generate_texture", True),
            seed=seed,
        )

        if progress_cb:
            progress_cb(100, "Completado")

        return result_path


def get_generator():
    return Hunyuan3DMultiviewGenerator()