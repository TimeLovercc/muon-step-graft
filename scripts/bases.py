"""Frozen base-model table for muon-step-graft (prereg/stage1_prereg.md section 3 fixes the order in which they are tried).
key -> (Hugging Face repo, pinned revision). Every entry must be AdamW-pretrained by its own public report."""
BASES = {
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "olmo2-1b": ("allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"),
    "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B-Base", "d78a42f79198603e614095753484a04c10c2b940"),
}
