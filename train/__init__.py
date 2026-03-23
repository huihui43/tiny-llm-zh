# Train module init file
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from .configuration_tinyllm import TinyllmConfig
from .modeling_tinyllm import TinyllmForCausalLM, TinyllmModel

# Register the custom model with transformers
AutoConfig.register("tinyllm", TinyllmConfig)
AutoModel.register(TinyllmConfig, TinyllmModel)
AutoModelForCausalLM.register(TinyllmConfig, TinyllmForCausalLM)

__all__ = ['TinyllmConfig', 'TinyllmForCausalLM', 'TinyllmModel']
