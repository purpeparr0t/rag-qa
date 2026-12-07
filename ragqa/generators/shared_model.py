"""Shared FLAN-T5 model pool for final evaluation."""

from ragqa.generators.flan_t5 import FlanT5Generator


class SharedModelPool:

    def __init__(self):

        self.owner = None
        self.model_loads = 0

    def create_generator(self, cfg):

        generator = FlanT5Generator(cfg)

        if self.owner is None:

            generator._ensure_loaded()

            self.owner = generator
            self.model_loads += 1

        else:

            shared_fields = (
                "model_id",
                "model_revision",
                "model_configuration",
                "device",
            )

            for field in shared_fields:

                if (
                    getattr(cfg, field)
                    != getattr(self.owner.config, field)
                ):
                    raise ValueError(
                        f"Incompatible shared model: {field}"
                    )

            generator._model = self.owner._model

            generator._tokenizer = (
                self.owner._tokenizer
            )

            generator.model_loading_info = dict(
                self.owner.model_loading_info
            )

        if generator._model is not self.owner._model:
            raise RuntimeError("Model sharing failed.")

        if generator._tokenizer is not self.owner._tokenizer:
            raise RuntimeError("Tokenizer sharing failed.")

        if generator._model.training:
            raise RuntimeError("Model is in training mode.")

        return generator
