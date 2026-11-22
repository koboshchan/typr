"""Load Qwen tokenizers without the Transformers 4.57.6 Mistral false positive."""
import json
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer

def load_tokenizer(source, **kwargs):
    # 4.57.6 flags *any* local config saved by 4.57.3-4.x as Mistral.
    # Qwen3's official pre-tokenizer is correct and must NOT be replaced by
    # the unrelated Mistral regex. Preserve its exact vocab, merges and regex.
    config = AutoConfig.from_pretrained(source, trust_remote_code=False,
        **{k:v for k,v in kwargs.items() if k in {"revision", "local_files_only"}})
    if config.model_type == "qwen3":
        kwargs["fix_mistral_regex"] = False
    return AutoTokenizer.from_pretrained(source, trust_remote_code=False, **kwargs)
