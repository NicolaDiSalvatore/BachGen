"""
Summary:

1. Input Preparation:
   - Receive input tensor of token IDs (shape: batch_size x seq_len).
   - Convert tokens to embeddings of size model_dim.
   - Scale embeddings by sqrt(model_dim) to normalize variance.

2. Inject Positional Information:
   - Generate fixed sinusoidal positional encodings.
   - Add positional encodings to scaled embeddings.
   - Apply dropout for regularization.

3. Create Causal Mask:
   - Generate square mask to prevent attention to future tokens.
   - Ensures autoregressive property: token at position i attends only to tokens ≤ i.

4. Transformer Encoding:
   - Pass embeddings + positional encodings through multi-layer Transformer encoder.
   - Each encoder layer applies:
     a) Multi-head self-attention with causal masking.
     b) Feedforward neural network with activation.
     c) Residual connections and layer normalization.
   - Captures contextual dependencies across sequence positions.

5. Output Projection:
   - Apply linear layer to encoder output (shape: batch_size x seq_len x model_dim).
   - Project to output_dim (vocabulary size) logits for token prediction.

6. Output:
   - Return logits tensor with shape (batch_size, seq_len, output_dim).
   - Use for next-token prediction during training or autoregressive sampling.

"""

import torch
from torch import Tensor
from torch.nn import Dropout, Module

from src.data.vocab import FIRST_PITCH, FIRST_START, HOLD, LOWEST_PITCH, PAD, START_FORMS
from src.layers.embedding import Embedding
from src.layers.feed_forward import FeedForward
from src.layers.linear import Linear
from src.layers.self_attention import SelfAttention
from src.layers.softmax import Softmax

# class Encoder(Module):
#     def __init__(self, input_dim, hidden_dim, output_dim) -> None:
#         super().__init__()
#         self.input_dim = input_dim
#         self.hidden_dim = hidden_dim
#         self.output_dim = output_dim
#         self.self_attention = SelfAttention(input_dim = self.input_dim, normalization = True, output_dim = self.hidden_dim)
#         self.feed_forward = SelfAttention(input_dim = self.hidden_dim, normalization = True, output_dim = self.output_dim)
#
#     def forward(self, x: torch.Tensor) -> Tensor:
#         x = self.self_attention(x)
#         x = self.feed_forward(x)
#         return x


class Decoder(Module):
    def __init__(self, seq_len, attention_hidden_dim: int, feedforward_hidden_dim: int, num_attention_heads: int, ffn_dropout: float, attn_dropout: float, attn_proj_dropout: float) -> None:
        super().__init__()
        self.attention_hidden_dim = attention_hidden_dim
        self.seq_len = seq_len
        self.num_attention_heads = num_attention_heads
        self.self_attention = SelfAttention(input_dim=self.attention_hidden_dim, seq_len=self.seq_len, num_attention_heads=self.num_attention_heads, attn_dropout=attn_dropout, proj_dropout=attn_proj_dropout)
        self.feed_forward = FeedForward(input_dim=self.attention_hidden_dim, output_dim=self.attention_hidden_dim, hidden_dim=feedforward_hidden_dim)
        self.layer_norm1 = torch.nn.LayerNorm(attention_hidden_dim)
        self.layer_norm2 = torch.nn.LayerNorm(attention_hidden_dim)
        # self.attn_dropout = Dropout(0.1)
        self.ffn_dropout = Dropout(ffn_dropout)

    def forward(self, x: Tensor) -> Tensor:
        # print(f"Shape After Self-Attention: {y.shape}")
        x = self.layer_norm1(x + self.self_attention(x))
        # print(f"Shape After Self-Attention Normalization: {x.shape}")
        # print(f"Shape After FeedForward: {y.shape}")
        x = self.layer_norm2(x + self.ffn_dropout(self.feed_forward(x)))
        # print(f"Shape After FeedForward Normalization: {x.shape}")
        # x = self.self_attention(x)
        # x = self.feed_forward(x)
        return x


class MusicTransformer(Module):
    vocabulary = 1  # on the class, because the deployed model skips __init__

    def __init__(self, vocab_size, seq_len, attention_hidden_dim, feedforward_hidden_dim, num_decoder_layers, num_attention_heads, embed_dropout=0.05, ffn_dropout: float = 0.1, attn_dropout: float = 0.1, attn_proj_dropout: float = 0.1) -> None:
        super().__init__()
        self.num_decoder_layers = num_decoder_layers
        self.attention_hidden_dim = attention_hidden_dim
        self.seq_len = seq_len
        self.num_attention_heads = num_attention_heads
        self.vocab_size = vocab_size
        self.feedforward_hidden_dim = feedforward_hidden_dim
        self.embedding = Embedding(vocab_size=self.vocab_size, d_model=self.attention_hidden_dim)
        self.linear = Linear(input_dim=self.attention_hidden_dim, output_dim=self.attention_hidden_dim)
        self.embed_dropout = Dropout(embed_dropout)

        # self.encoder = Encoder(input_dim=self.d_model, output_dim=self.d_model)
        self.output_proj = Linear(input_dim=attention_hidden_dim, output_dim=vocab_size)

        self.decoders = torch.nn.ModuleList([
            Decoder(
                attention_hidden_dim=self.attention_hidden_dim,
                seq_len=self.seq_len,
                feedforward_hidden_dim=feedforward_hidden_dim,
                num_attention_heads=self.num_attention_heads,
                ffn_dropout=ffn_dropout,
                attn_dropout=attn_dropout,
                attn_proj_dropout=attn_proj_dropout
            )
            for _ in range(num_decoder_layers)
        ])
        self.softmax = Softmax()


    def embed(self, x: Tensor) -> Tensor:
        return self.embedding(x)

    def forward(self, x: Tensor) -> Tensor:
        # x.shape: (batch, seq_len)
        assert x.dtype == torch.long
        assert x.min().item() >= 0, f"min token = {x.min()}"
        assert x.max().item() < self.vocab_size, f"max token = {x.max()}, vocab={self.vocab_size}"
        # print(f"Input shape: {x.shape}")
        x = self.embed(x) # (batch, seq_len, input_dim)

        x = self.embed_dropout(x)
        # print(f"Shape after embedding: {x.shape}")
        assert not torch.isnan(x).any(), "NaNs after embedding"
        for i, decoder in enumerate(self.decoders):
            x = decoder(x)  # (batch, seq_len, input_dim)
            assert not torch.isnan(x).any(), f"NaNs after decoder in layer {i}"
        # print(f"Shape after decoders: {x.shape}")
        # x = self.linear(x)
        # x = self.softmax(x)
        x = self.output_proj(x)  # (batch, seq_len, vocab_size)
        assert not torch.isnan(x).any(), "NaNs after output projection"
        # print(f"Model output Shape: {x.shape}")
        return x


class PositionalMusicTransformer(MusicTransformer):
    """MusicTransformer that is also told the voice and the place in the beat of every token.

    Sequences must start at the soprano of the first 16th note of a beat, as the chorales do.
    """
    NUM_VOICES = 4
    STEPS_PER_BEAT = 4

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.voice_embedding = Embedding(vocab_size=self.NUM_VOICES, d_model=self.attention_hidden_dim)
        self.beat_embedding = Embedding(vocab_size=self.STEPS_PER_BEAT, d_model=self.attention_hidden_dim)

    def embed(self, x: Tensor) -> Tensor:
        index = torch.arange(x.size(1), device=x.device)
        voice = index % self.NUM_VOICES
        place_in_beat = (index // self.NUM_VOICES) % self.STEPS_PER_BEAT
        return self.embedding(x) + self.voice_embedding(voice) + self.beat_embedding(place_in_beat)


class BarMusicTransformer(MusicTransformer):
    """MusicTransformer for vocabulary 2. It's also told each token's voice, its place in the bar, and the note that HOLD holds.

    The first token gives the metre and the place in the bar where the piece starts.
    """
    vocabulary = 2
    NUM_VOICES = 4
    STEPS_PER_BEAT = 4
    BAR_LENGTHS = sorted({length for length, _ in START_FORMS})

    def __init__(self, *args, lowest_pitch: int = LOWEST_PITCH, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lowest_pitch = lowest_pitch
        self.voice_embedding = Embedding(vocab_size=self.NUM_VOICES, d_model=self.attention_hidden_dim)
        self.step_embedding = Embedding(vocab_size=self.STEPS_PER_BEAT, d_model=self.attention_hidden_dim)
        # One row for each beat of each metre: 3/4, 4/4 and 3/2
        self.bar_embedding = Embedding(vocab_size=sum(self.BAR_LENGTHS) // self.STEPS_PER_BEAT, d_model=self.attention_hidden_dim)
        first_rows = [sum(other for other in self.BAR_LENGTHS if other < length) // self.STEPS_PER_BEAT for length, _ in START_FORMS]
        self.register_buffer("forms", torch.tensor([[*form, row] for form, row in zip(START_FORMS, first_rows)]), persistent=False)

    def sounding_tokens(self, notes: Tensor) -> Tensor:
        """Replace every HOLD with the token of the note it holds."""
        batch, length = notes.shape
        grid = torch.nn.functional.pad(notes, (0, -length % self.NUM_VOICES), value=PAD).reshape(batch, -1, self.NUM_VOICES)
        steps = torch.arange(grid.size(1), device=notes.device).reshape(1, -1, 1)
        last_change = torch.where(grid == HOLD, 0, steps).cummax(dim=1).values
        return grid.gather(1, last_change).reshape(batch, -1)[:, :length]

    def embed(self, x: Tensor) -> Tensor:
        start, notes = x[:, 0], x[:, 1:]
        if ((start < FIRST_START) | (start >= FIRST_PITCH)).any():
            raise ValueError("Sequences must begin with a start token")
        embedded = self.embedding(x[:, :1])
        if notes.size(1) == 0:
            return embedded

        index = torch.arange(notes.size(1), device=x.device)
        step = index // self.NUM_VOICES
        bar_length, first_place, first_row = self.forms[start - FIRST_START].unsqueeze(-1).unbind(dim=1)
        place = (first_place + step) % bar_length
        music = (self.embedding(self.sounding_tokens(notes))
                 + (notes == HOLD).unsqueeze(-1) * self.embedding(torch.full_like(notes[:1, :1], HOLD))
                 + self.voice_embedding(index % self.NUM_VOICES)
                 + self.step_embedding(place % self.STEPS_PER_BEAT)
                 + self.bar_embedding(first_row + place // self.STEPS_PER_BEAT))
        return torch.cat([embedded, music], dim=1)


def create_model(musical_position: bool = False, vocabulary: int = 1, lowest_pitch: int = LOWEST_PITCH, **kwargs) -> MusicTransformer:
    """Vocabulary 2 always includes the musical position."""
    if vocabulary == 2:
        return BarMusicTransformer(lowest_pitch=lowest_pitch, **kwargs)
    if vocabulary != 1:
        raise ValueError(f"Unknown vocabulary: {vocabulary}")
    return (PositionalMusicTransformer if musical_position else MusicTransformer)(**kwargs)
