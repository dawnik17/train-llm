"""vLLM classifiers: the stock model plus a `score` head on the last token's final hidden state (--runner pooling)."""

import torch.nn.functional as F
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.adapters import as_seq_cls_model
from vllm.model_executor.models.gemma3_mm import Gemma3ForConditionalGeneration
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2
from vllm.model_executor.models.utils import WeightsMapper


class CosineHead:
    """
    A checkpoint with cosine_scale (finetune/model.py's cosine head) is scored on the unit-normalized hidden state.
    Its rows stay as trained: eval/decision.py equalizes their norms and folds in the temperature, after which the
    logits are proportional to training's scale x cos.
    """

    def _init_pooler(self, vllm_config, prefix=""):
        pooler = super()._init_pooler(vllm_config, prefix)
        if not getattr(vllm_config.model_config.hf_config, "cosine_scale", None):
            return pooler
        return DispatchPooler.for_seq_cls(
            vllm_config.model_config.pooler_config,
            classifier=lambda hidden: self.score(F.normalize(hidden, dim=-1)),
        )


class Gemma4ForSequenceClassification(CosineHead, as_seq_cls_model(Gemma4ForConditionalGeneration)):
    pass


class Gemma3ForSequenceClassification(CosineHead, as_seq_cls_model(Gemma3ForConditionalGeneration)):
    # Prefixes apply in order. AutoModel saves (transformers 5) drop SigLIP's vision_model level.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.vision_tower.vision_model.": "vision_tower.vision_model.",
            "model.vision_tower.": "vision_tower.vision_model.",
            "model.language_model.": "language_model.model.",
            "model.multi_modal_projector.": "multi_modal_projector.",
            "lm_head.": "language_model.lm_head.",
        }
    )


class NemotronOmniForSequenceClassification(CosineHead, as_seq_cls_model(NemotronH_Nano_VL_V2)):
    def load_weights(self, weights):
        """The base loader silently skips names it does not know, so load score.weight here."""
        score = []

        def rest():
            for name, weight in weights:
                if name == "score.weight":
                    score.append(weight.clone())
                else:
                    yield name, weight

        loaded = super().load_weights(rest())
        default_weight_loader(self.score.weight, score.pop())
        return loaded
