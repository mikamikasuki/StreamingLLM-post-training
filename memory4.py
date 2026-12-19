"""Rematerialize long attention blocks without changing any loss reduction or data grouping."""
import train4,sys
from pathlib import Path
original=train4.init
def init(seed):
    p=original(seed)
    p.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    p.lm.enable_input_require_grads()
    return p
