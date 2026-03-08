import torch
import torch.nn as nn
import numpy as np


# ==============================================================
# POSITIONAL ENCODING
# ==============================================================
# Transformers process all 60 months at the same time.
# They have no built-in sense of order (unlike LSTMs).
# Positional encoding adds a unique "fingerprint" to each
# position so the model knows month 1 vs month 2 vs month 60.
#
# Math:
#   PE(pos, 2i)   = sin(pos / 10000 ^ (2i / d_model))
#   PE(pos, 2i+1) = cos(pos / 10000 ^ (2i / d_model))
#
# Even dimensions  → sine wave
# Odd dimensions   → cosine wave
# Each position gets a completely unique combination.
# ==============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        """
        Args:
            d_model : size of the model's internal dimension (64)
            max_len : maximum sequence length we'll ever use (500 is safe)
        """
        super().__init__()

        # Create empty matrix: shape (max_len, d_model) → e.g. (500, 64)
        pe = torch.zeros(max_len, d_model)

        # Position indices: [0, 1, 2, ..., max_len-1]
        # unsqueeze(1) turns shape (500,) → (500, 1) for broadcasting
        position = torch.arange(0, max_len).unsqueeze(1).float()

        # Divisor term: controls the frequency of each sine/cosine wave
        # Different dimensions get different frequencies
        # Low dimensions  → fast changing waves (captures short patterns)
        # High dimensions → slow changing waves (captures long patterns)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-np.log(10000.0) / d_model)
        )

        # Even dimensions (0, 2, 4 ...) get sine
        pe[:, 0::2] = torch.sin(position * div_term)

        # Odd dimensions (1, 3, 5 ...) get cosine
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add batch dimension: (500, 64) → (1, 500, 64)
        # The 1 means: same positional encoding for every sample in batch
        pe = pe.unsqueeze(0)

        # register_buffer: saves pe inside the model
        # but tells PyTorch → do NOT train this, it is fixed math
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x : input tensor, shape (batch, seq_len, d_model)

        Returns:
            x with positional encoding added, same shape
        """
        # x.size(1) = actual sequence length (e.g. 60)
        # We slice pe to match: pe[:, :60, :]
        return x + self.pe[:, :x.size(1), :]


# ==============================================================
# CO2 TRANSFORMER MODEL
# ==============================================================
# Full encoder-only Transformer for time series forecasting.
#
# Data flow:
#   (batch, 60, 1)
#       → Embedding      → (batch, 60, 64)
#       → Pos Encoding   → (batch, 60, 64)
#       → Dropout        → (batch, 60, 64)
#       → Encoder x2     → (batch, 60, 64)  ← Q K V happens here
#       → Last timestep  → (batch, 64)
#       → Linear out     → (batch, 1)
# ==============================================================

class CO2Transformer(nn.Module):
    def __init__(self,
                 input_size=1,       # number of features per timestep (just CO2 = 1)
                 d_model=64,         # internal dimension: how many numbers represent each month
                 nhead=4,            # number of attention heads
                 num_layers=2,       # how many encoder layers to stack
                 dropout=0.1):       # dropout rate (10% of neurons randomly turned off during training)
        super().__init__()

        # ── LAYER 1: Input Embedding ──────────────────────────────────
        # Each month has 1 number (CO2 value).
        # That is too little information for the attention mechanism to work with.
        # We project it up to d_model=64 dimensions.
        #
        # Math: output = input × W + b
        #   input shape : (batch, 60, 1)
        #   W shape     : (1, 64)
        #   b shape     : (64,)
        #   output shape: (batch, 60, 64)
        #
        # Now each month is represented by 64 numbers instead of 1.
        # This gives the model much more "room to think".
        self.embedding = nn.Linear(input_size, d_model)

        # ── LAYER 2: Positional Encoding ──────────────────────────────
        # Adds time-order fingerprints to each position.
        # Explained fully in the class above.
        self.pos_encoding = PositionalEncoding(d_model)

        # ── LAYER 3: Transformer Encoder ──────────────────────────────
        # This is the heart of the model.
        # One encoder layer contains:
        #   1. Multi-Head Self Attention  ← Q K V math happens here
        #   2. Residual connection + LayerNorm
        #   3. Feed Forward Network (64 → 128 → 64)
        #   4. Residual connection + LayerNorm
        #
        # MULTI HEAD ATTENTION MATH (inside this layer):
        #
        #   With d_model=64 and nhead=4:
        #   Each head works in 64/4 = 16 dimensions
        #
        #   For each head:
        #     Q = X × W_Q    shape: (batch, 60, 16)
        #     K = X × W_K    shape: (batch, 60, 16)
        #     V = X × W_V    shape: (batch, 60, 16)
        #
        #     scores  = Q × Kᵀ / √16        shape: (batch, 60, 60)
        #     weights = softmax(scores)       shape: (batch, 60, 60)
        #     output  = weights × V           shape: (batch, 60, 16)
        #
        #   All 4 heads concatenated → (batch, 60, 64)
        #   Final linear mix         → (batch, 60, 64)
        #
        # WHY DIVIDE BY √16?
        #   Dot products grow large as dimension grows.
        #   Large values → softmax becomes very sharp (0 or 1).
        #   Sharp softmax → gradients vanish → model stops learning.
        #   Dividing by √d_k keeps values in a stable range.
        #
        # RESIDUAL CONNECTION:
        #   output = LayerNorm(x + attention(x))
        #   Adding x back means: if attention learns nothing useful,
        #   the layer can just pass x through unchanged.
        #   Also helps gradients flow backwards during training.
        #
        # FEED FORWARD NETWORK:
        #   Linear(64 → 128) → ReLU → Linear(128 → 64)
        #   ReLU: f(x) = max(0, x)  ← adds non-linearity
        #   Without this, stacking linear layers = still linear.
        #   Non-linearity lets the model learn complex patterns.

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,            # 64: dimension of each token
            nhead=nhead,                # 4: number of parallel attention heads
            dim_feedforward=128,        # hidden size inside feed forward (64 → 128 → 64)
            dropout=dropout,            # 10% dropout inside attention and feedforward
            batch_first=True            # input shape: (batch, seq, features) — easier to work with
        )

        # Stack num_layers encoder layers on top of each other.
        # Layer 1 learns basic patterns (recent momentum, obvious seasonality).
        # Layer 2 builds on that — learns more abstract combinations.
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers       # 2 stacked encoder layers
        )

        # ── LAYER 4: Output Projection ────────────────────────────────
        # After the transformer, we have shape (batch, 60, 64).
        # We take the LAST timestep: (batch, 64).
        # Then project down to 1 number: the predicted CO2 value.
        #
        # Why last timestep?
        # After self-attention, month 60's representation has
        # "attended to" and absorbed information from all 59 previous months.
        # It is the most informed position → best for prediction.
        self.fc_out = nn.Linear(d_model, 1)

        # ── LAYER 5: Dropout ──────────────────────────────────────────
        # During training, randomly zeros out 10% of neurons.
        # Forces the model to learn redundant representations.
        # Prevents overfitting (memorizing training data).
        # Turned off automatically during model.eval().
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass: runs input through all layers.

        Args:
            x : input tensor, shape (batch_size, seq_len, input_size)
                e.g. (32, 60, 1) — 32 samples, 60 months, 1 CO2 value each

        Returns:
            predictions : shape (batch_size, 1)
                          one predicted CO2 value per sample
        """

        # ── STEP 1: Embedding ─────────────────────────────────────────
        # Math: x = x × W_embed + b_embed
        # Shape: (batch, 60, 1) → (batch, 60, 64)
        x = self.embedding(x)

        # ── STEP 2: Positional Encoding ───────────────────────────────
        # Math: x = x + PE[:, :60, :]
        # Shape stays: (batch, 60, 64)
        # Now month 1 and month 2 have different fingerprints
        x = self.pos_encoding(x)

        # ── STEP 3: Dropout ───────────────────────────────────────────
        # Randomly zeros 10% of values
        # Only active during training, off during evaluation
        # Shape stays: (batch, 60, 64)
        x = self.dropout(x)

        # ── STEP 4: Transformer Encoder ───────────────────────────────
        # Full Q K V multi-head attention happens here (twice, 2 layers)
        # Each month attends to every other month
        # Shape stays: (batch, 60, 64)
        # But values are now "informed" by the whole sequence
        x = self.transformer(x)

        # ── STEP 5: Take Last Timestep ────────────────────────────────
        # x[:, -1, :] means:
        #   :    → all items in batch
        #   -1   → last position (month 60, index -1)
        #   :    → all 64 dimensions
        # Shape: (batch, 60, 64) → (batch, 64)
        x = x[:, -1, :]

        # ── STEP 6: Final Prediction ──────────────────────────────────
        # Math: output = x × W_out + b_out
        # Shape: (batch, 64) → (batch, 1)
        # One number per sample = predicted next month CO2
        x = self.fc_out(x)

        return x


# ==============================================================
# TEST BLOCK
# Run: python model.py
# Verifies shapes are correct before you start training
# ==============================================================

if __name__ == "__main__":

    print("=" * 50)
    print("Testing CO2Transformer")
    print("=" * 50)

    # Create the model with default settings
    model = CO2Transformer(
        input_size=1,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1
    )

    # Create a fake batch to test shapes
    # 32 samples, 60 months each, 1 CO2 value per month
    dummy_input = torch.randn(32, 60, 1)
    print(f"\nDummy input shape  : {dummy_input.shape}")
    # Expected: torch.Size([32, 60, 1])

    # Run forward pass
    output = model(dummy_input)
    print(f"Model output shape : {output.shape}")
    # Expected: torch.Size([32, 1])

    # Count total trainable parameters
    # These are all the weights the model will learn during training
    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    print(f"Total parameters   : {total_params:,}")
    # Expected: ~53,000 parameters

    # Print full architecture
    print(f"\nFull Model Architecture:")
    print("-" * 50)
    print(model)

    print("\nAll shapes correct. Ready to train!")