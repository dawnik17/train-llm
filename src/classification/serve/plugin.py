"""vLLM plugin (entry point vllm.general_plugins): serve classifier checkpoints from finetune/model.py with stock vLLM."""

# Our architecture -> the vLLM model it wraps, whose config hook (attention backend, Mamba state dtype) it reuses.
BASES = {
    "Gemma3ForSequenceClassification": "Gemma3ForConditionalGeneration",
    "Gemma4ForSequenceClassification": "Gemma4ForConditionalGeneration",
    "NemotronOmniForSequenceClassification": "NemotronH_Nano_VL_V2",
}


def register():
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP

    for arch, base in BASES.items():
        ModelRegistry.register_model(arch, f"classification.serve.models:{arch}")
        if base in MODELS_CONFIG_MAP:
            MODELS_CONFIG_MAP[arch] = MODELS_CONFIG_MAP[base]
