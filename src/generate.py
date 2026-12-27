import argparse
import json
import os
import random
from datetime import datetime
from os.path import abspath, dirname
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow.tracking import MlflowClient

from rendering.midi import sequences_to_midi
from src.data.dataset import BachDataset
from src.data.vocab import END, FIRST_PITCH, START_FORMS, decode_chorale, encode_pitch, impossible_tokens, start_token
from src.models.transformer import MusicTransformer

DEFAULT_MODEL_URI = "models:/TransformerBachDataset/latest"  # the name src.train registers

# improvement: start pitches with 4 values (SATB) and the average present in the training set

def get_min_pitch_from_model(model):
    if hasattr(model, 'config') and model.config is not None and 'min_pitch' in model.config:
        return model.config['min_pitch']
    if hasattr(model, 'min_pitch'):
        return model.min_pitch
    print("WARNING: min_pitch not found in model config, using default value of 36")
    return 36


def get_start_pitch_range(model):
    """Lowest and highest MIDI pitch the model has a token for (tokens 0 and 1 are pad and rest)."""
    if model.vocabulary == 2:
        return model.lowest_pitch, model.lowest_pitch + model.vocab_size - FIRST_PITCH - 1
    lowest = get_min_pitch_from_model(model) - 6
    return lowest, lowest + model.vocab_size - 3


def generate_sequences(model: MusicTransformer, length: int, start_midi_pitch=60, temperature=1.0, top_k=0, top_p=0.9, num_sequences: int = 1, seed: int = None,
                       return_starts: bool = False, bar: tuple[int, int] = START_FORMS[0], allow_end: bool = True):
    """
    Generates music sequences using the model: tensors of [time steps, 4 voices], with -1 for rests.
    seed: optional random seed for reproducibility
    return_starts: also return which voices start a note at each time step, or None for models that can't tell

    Only for models with vocabulary 2:
    start_midi_pitch: can be None, to let the model choose
    bar: length of the bar and place of the first note in it, in 16th notes. The default is 4/4 with an upbeat of one beat
    allow_end: False to always reach the full length
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    lowest, highest = get_start_pitch_range(model)
    if not (start_midi_pitch is None and model.vocabulary == 2) and not lowest <= start_midi_pitch <= highest:
        raise ValueError(f"start_midi_pitch must be between {lowest} and {highest}, got {start_midi_pitch}")
    if model.vocabulary == 2:
        prompt = [start_token(*bar)]
        if start_midi_pitch is not None:
            prompt.append(FIRST_PITCH + start_midi_pitch - lowest)
        total = 1 + length // 4 * 4
    else:
        prompt = [encode_pitch(start_midi_pitch, lowest)]
        total = length

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    sequences, starts = [], []
    for i in range(num_sequences):
        model.eval()
        sequence = list(prompt)

        with torch.no_grad():
            while len(sequence) < total:
                input_tensor = torch.tensor([sequence], device=device)
                logits = model(input_tensor)[:, -1, :]
                logits = logits / temperature
                if model.vocabulary == 2:
                    logits[:, impossible_tokens(sequence, allow_end)] = float('-inf')


                if top_k > 0:
                    top_k_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    min_val = top_k_vals[:, -1]
                    logits[logits < min_val.unsqueeze(1)] = float('-inf')

                if top_p > 0.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                    sorted_indices_to_remove = cumulative_probs > top_p

                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = float('-inf')

                probs = torch.nn.functional.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
                sequence.append(next_token)
                if model.vocabulary == 2 and next_token == END:
                    break

        if model.vocabulary == 2:
            pitches, note_starts = decode_chorale(sequence, lowest)
            sequences.append(torch.tensor(pitches))
            starts.append(torch.tensor(note_starts))
            continue

        rest_token = 1
        pad_token = 0
        decoded_sequence = []
        for p in sequence:
            if p == rest_token or p == pad_token:
                decoded_sequence.append(-1)
            else:
                decoded_sequence.append(int(p - 2 + lowest))

        sequence = torch.tensor(decoded_sequence)
        if len(sequence) % 4 != 0:
            sequence = sequence[:-(len(sequence) % 4)]
        sequence = sequence.reshape(-1, 4)
        sequences.append(sequence)
        starts.append(None)
    return (sequences, starts) if return_starts else sequences


def save_config(config: dict, output_path: Path, timestamp: str) -> None:
    config_path = Path(output_path / "configs" / f"{timestamp}.json")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config, f)

    print(f"Sample saved to {config_path}")


def save_sequences(sequences: list, output_path: Path, timestamp: str) -> None:
    sequences_path = Path(output_path / "sequences")
    sequences_path.mkdir(parents=True, exist_ok=True)
    for i, seq in enumerate(sequences):
        print(seq.dtype)
        torch.save(seq, os.path.join(sequences_path, f"{timestamp}_sample{i + 1}.pt"))

    print(f"Sequences saved to {sequences_path}")


def generate_music(num_sequences: int, sequence_length: int, temperature: float, top_k: int, top_p: float, seed: int, start_midi_pitch: int = 60, return_sequences: bool = False, model_uri: str = DEFAULT_MODEL_URI, mlflow_uri: str = "sqlite:///mlflow.db"):
    project_path = Path(dirname(dirname(abspath(__file__))))
    print(f"project_path: {project_path}")


    print(f"Sequence length: {sequence_length}")
    mlflow.set_tracking_uri(mlflow_uri)

    client = MlflowClient()
    for m in client.search_registered_models():
        print("Registered model:", m.name)
        versions = client.search_model_versions(f"name='{m.name}'")
        for v in versions:
            print(f"Version: {v.version}, Stage: {v.current_stage}, Run ID: {v.run_id}")

    model = mlflow.pytorch.load_model(model_uri)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outputs_dir = Path(project_path / "outputs")

    sequences, starts = generate_sequences(model, length=sequence_length, return_starts=True, start_midi_pitch=start_midi_pitch, temperature=temperature, top_k=top_k, top_p=top_p, num_sequences=num_sequences)

    sequences_to_midi(sequences, outputs_dir, timestamp, starts=starts)

    config = {'num_sequences': num_sequences,
              'sequence_length': sequence_length,
              'temperature': temperature,
              'top_k': top_k,
              'top_p': top_p,
              'seed': seed,
              'start_midi_pitch': start_midi_pitch,
              'model_uri': model_uri}

    save_config(config, outputs_dir, timestamp)
    save_sequences(sequences, outputs_dir, timestamp)


def main():

    try:
        raw_training_set = BachDataset(split='train')
        default_seq_len = raw_training_set.get_avg_seq_len()
    except FileNotFoundError:
        print("WARNING: Could not load BachDataset, using default sequence length 256")
        default_seq_len = 256

    parser = argparse.ArgumentParser(description="Generate music with trained MusicTransformer")
    parser.add_argument("--num_sequences", type=int, default=1)
    parser.add_argument("--sequence_length", type=int, default=default_seq_len)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0, help="Top-k sampling (0 to disable)")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p (nucleus) sampling (0.0 to disable)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start_pitch", type=int, default=60, help="MIDI pitch to start generation (default: 60 Middle C)")
    parser.add_argument("--model-uri", type=str, default=DEFAULT_MODEL_URI, help=f"MLflow model to load (default: {DEFAULT_MODEL_URI})")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///mlflow.db", help="MLflow tracking URI (default: the one src.train uses)")
    args = parser.parse_args()

    generate_music(args.num_sequences, args.sequence_length, args.temperature, args.top_k, args.top_p, args.seed, start_midi_pitch=args.start_pitch, model_uri=args.model_uri, mlflow_uri=args.mlflow_uri)


if __name__ == "__main__":
    main()
