import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.vocab import LOWEST_PITCH

# MLflow experiment that training, comparison and export share
EXPERIMENT_NAME = "BachGen"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(model, optimizer, epoch, val_loss, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
    }
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, filepath)


def build_export_data(checkpoint: dict) -> dict:
    """Turn a training checkpoint into the format the API loads.

    Vocabulary size and sequence length come from the weights, so they always match the model.
    """
    state_dict = checkpoint['model_state_dict']
    return {
        'model_state_dict': state_dict,
        'config': {
            'attention_hidden_size': checkpoint['attention_hidden_size'],
            'feedforward_hidden_dim': checkpoint['feedforward_hidden_dim'],
            'num_decoder_layers': checkpoint['num_decoder_layers'],
            'num_attention_heads': checkpoint['num_attention_heads'],
            'musical_position': checkpoint.get('musical_position', False),
            'vocabulary': checkpoint.get('vocabulary', 1),
            'lowest_pitch': checkpoint.get('lowest_pitch', LOWEST_PITCH),
            'embed_dropout': 0.0,
            'ffn_dropout': 0.0,
            'attn_dropout': 0.0,
            'attn_proj_dropout': 0.0,
            'vocab_size': state_dict['embedding.embedding_matrix'].shape[0],
            'seq_len': state_dict['decoders.0.self_attention.relative_positions_embeddings'].shape[1],
        }
    }


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config




