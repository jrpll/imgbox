# server/model_registry.py
import gc, threading
from typing import Any
import torch
import os

from device import DEVICE, DTYPE, empty_cache

class ModelRegistry:
    def __init__(self):
        self._loaders = {
            'edit': self._load_edit,
            'edit-klein': self._load_edit_klein,
            'remove-background': self._load_remove_background,
            'flux2klein': self._load_flux2klein,
            'flux2klein_pe': self._load_flux2klein_pe,
            'flux2klein-fast': self._load_flux2klein_fast,
            'identity': self._load_identity,
            'sam3': self._load_sam3,
        }
        self._current_name: str | None = None
        self._current_model: Any | None = None
        self._lock = threading.Lock()

    def acquire(self, name: str) -> Any:
        with self._lock:
            if self._current_name == name:
                return self._current_model
            self._unload()
            self._current_model = self._loaders[name]()
            self._current_name = name
            return self._current_model

    def current(self) -> str | None:
        return self._current_name

    def current_model(self) -> Any | None:
        return self._current_model

    def _unload(self) -> None:
        if self._current_model is None:
            return
        self._current_model = None
        self._current_name = None
        gc.collect()
        empty_cache()

    def _load_edit(self):
        from diffusers import StableDiffusion3Pipeline
        from finedits import FINEdits
        pipe = StableDiffusion3Pipeline.from_pretrained(
            "stabilityai/stable-diffusion-3-medium-diffusers",
            torch_dtype=DTYPE,
            token=os.getenv("HUGGING_FACE_TOKEN")
        )
        image_editor = FINEdits(pipe)
        return image_editor

    def _load_edit_klein(self):
        # Whole pipeline, kept on the CPU like SD3's for FINEdits: it moves the parts it needs.
        from diffusers import Flux2KleinPipeline
        from finedits_klein import FINEditsKlein
        pipe = Flux2KleinPipeline.from_pretrained(
            "black-forest-labs/FLUX.2-klein-base-4B",
            torch_dtype=DTYPE,
            token=os.getenv("HUGGING_FACE_TOKEN")
        )
        image_editor = FINEditsKlein(pipe)
        return image_editor

    def _load_flux2klein(self):
        from flux2klein_vp import Flux2KleinVPSDEPipeline
        pipe = Flux2KleinVPSDEPipeline.from_pretrained(
                "black-forest-labs/FLUX.2-klein-base-4B",
                torch_dtype=DTYPE,
                token=os.getenv("HUGGING_FACE_TOKEN"),
                text_encoder=None
        ).to(DEVICE)
        return pipe

    def _load_flux2klein_pe(self):
        from flux2klein_vp import Flux2KleinVPSDEPipeline
        pipe = Flux2KleinVPSDEPipeline.from_pretrained(
                "black-forest-labs/FLUX.2-klein-base-4B",
                torch_dtype=DTYPE,
                token=os.getenv("HUGGING_FACE_TOKEN"),
                transformer=None,
                vae=None
        ).to(DEVICE)
        return pipe

    def _load_flux2klein_fast(self):
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(
                "black-forest-labs/FLUX.2-klein-4B",
                torch_dtype=DTYPE,
                token=os.getenv("HUGGING_FACE_TOKEN"),
                text_encoder=None
        ).to(DEVICE)
        return pipe

    def _load_remove_background(self):
        from transformers import AutoModelForImageSegmentation
        from background_remover import BackgroundRemover
        model = AutoModelForImageSegmentation.from_pretrained(
            'briaai/RMBG-2.0',
            trust_remote_code=True,
            token=os.getenv("HUGGING_FACE_TOKEN")
        ).eval().to(DEVICE)
        background_remover = BackgroundRemover(model)
        return background_remover

    def _load_identity(self):
        from identity import IdentityModel
        return IdentityModel()

    def _load_sam3(self):
        from sam3_segmenter import Sam3Segmenter
        return Sam3Segmenter()
