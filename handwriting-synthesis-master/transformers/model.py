"""
Transformer-based Handwriting Synthesis Model with Gaussian Attention Masks and MDN Output.

Architecture:
    Text → One-hot → TransformerEncoder → Character Embeddings
    Stroke (dx, dy, eos) → InputProjection → TransformerDecoder (with Gaussian cross-attention) → MDN Head
    MDN Head → π, μ, σ, ρ, e → Sample from bivariate GMM + Bernoulli

Based on the ideas from:
    - "Generating Sequences with Recurrent Neural Networks" (Graves, 2013)
    - "Attention Is All You Need" (Vaswani et al., 2017)
"""

from __future__ import print_function
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────── Alphabet (same as original project) ───────────────────

alphabet = [
    '\x00', ' ', '!', '"', '#', "'", '(', ')', ',', '-', '.',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'Y',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x',
    'y', 'z'
]
VOCAB_SIZE = len(alphabet)


# ─────────────────── Positional Encoding ───────────────────

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for transformer inputs."""

    def __init__(self, d_model, max_len=2000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────── Gaussian Attention Window ───────────────────

class GaussianAttention(nn.Module):
    """
    Location-sensitive Gaussian mixture attention mechanism.

    Instead of standard softmax cross-attention, computes attention weights using
    Gaussian windows that monotonically advance through the character sequence:

        φ(t, u) = Σ_k α_k * exp(-β_k * (κ_k - u)²)

    where:
        α_k: mixture weights (importance of each window)
        β_k: window widths (sharpness of each Gaussian)
        κ_k: window positions (monotonically increasing via cumulative sum)
    """

    def __init__(self, d_model, num_components=10):
        super().__init__()
        self.num_components = num_components
        # Project decoder hidden state to 3K parameters (α, β, κ)
        self.param_proj = nn.Linear(d_model, 3 * num_components)

    def forward(self, decoder_state, char_embeddings, char_lengths, prev_kappa):
        """
        Args:
            decoder_state: (batch, d_model) — current decoder hidden state
            char_embeddings: (batch, max_char_len, d_char) — encoded character sequence
            char_lengths: (batch,) — true lengths of character sequences
            prev_kappa: (batch, num_components) — previous window positions

        Returns:
            window: (batch, d_char) — weighted sum of character embeddings
            phi: (batch, max_char_len) — attention weights over characters
            new_kappa: (batch, num_components) — updated window positions
            alpha: (batch, num_components) — mixture weights
            beta: (batch, num_components) — window widths
        """
        batch_size = decoder_state.size(0)
        max_char_len = char_embeddings.size(1)

        # Compute α, β, κ from decoder state
        params = self.param_proj(decoder_state)  # (batch, 3K)
        params = torch.exp(params)  # all positive via softplus-like exp

        alpha, beta, delta_kappa = torch.split(params, self.num_components, dim=-1)

        # κ is monotonically increasing (accumulated)
        beta = torch.clamp(beta, min=0.01)
        new_kappa = prev_kappa + delta_kappa / 25.0  # slow advance like original

        # Compute Gaussian attention: φ(t,u) = Σ_k α_k exp(-β_k (κ_k - u)²)
        # u: character positions (0, 1, 2, ..., max_char_len-1)
        u = torch.arange(max_char_len, dtype=torch.float32, device=decoder_state.device)
        u = u.unsqueeze(0).unsqueeze(0)  # (1, 1, max_char_len)

        kappa_expanded = new_kappa.unsqueeze(2)  # (batch, K, 1)
        alpha_expanded = alpha.unsqueeze(2)       # (batch, K, 1)
        beta_expanded = beta.unsqueeze(2)         # (batch, K, 1)

        # φ_k(t,u) = α_k * exp(-β_k * (κ_k - u)²)
        phi_components = alpha_expanded * torch.exp(
            -beta_expanded * (kappa_expanded - u).pow(2)
        )  # (batch, K, max_char_len)

        phi = phi_components.sum(dim=1)  # (batch, max_char_len)

        # Mask padding positions
        mask = torch.arange(max_char_len, device=decoder_state.device).unsqueeze(0)
        mask = mask < char_lengths.unsqueeze(1)  # (batch, max_char_len)
        phi = phi * mask.float()

        # Weighted sum of character embeddings
        window = torch.bmm(phi.unsqueeze(1), char_embeddings).squeeze(1)  # (batch, d_char)

        return window, phi, new_kappa, alpha, beta


# ─────────────────── Transformer Decoder Layer with Gaussian Attention ───────────────────

class GaussianTransformerDecoderLayer(nn.Module):
    """
    Transformer decoder layer that uses:
        1. Causal self-attention (standard)
        2. Gaussian mixture cross-attention (replaces softmax cross-attention)
        3. Feed-forward network
    """

    def __init__(self, d_model, n_heads, d_ff, n_gaussian_components=10, dropout=0.1):
        super().__init__()

        # Causal self-attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.self_attn_norm = nn.LayerNorm(d_model)

        # Gaussian cross-attention
        self.gaussian_attn = GaussianAttention(d_model, n_gaussian_components)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        # Project window output to d_model (window has d_char dimensions)
        self.window_proj = None  # Lazily initialized based on d_char

        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ff_norm = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def _init_window_proj(self, d_char, d_model, device):
        """Lazily initialize window projection once we know d_char."""
        if self.window_proj is None:
            self.window_proj = nn.Linear(d_char, d_model).to(device)

    def forward(self, x, char_embeddings, char_lengths, prev_kappa, causal_mask=None, key_padding_mask=None):
        """
        Args:
            x: (batch, seq_len, d_model) — decoder input
            char_embeddings: (batch, max_char_len, d_char)
            char_lengths: (batch,)
            prev_kappa: (batch, num_components) — previous attention positions
            causal_mask: (seq_len, seq_len) — causal attention mask
            key_padding_mask: (batch, seq_len) — padding mask for self-attention

        Returns:
            x: (batch, seq_len, d_model) — decoder output
            all_phi: (batch, seq_len, max_char_len) — attention weights at each step
            last_kappa: (batch, num_components) — final kappa positions
        """
        batch_size, seq_len, d_model = x.shape
        device = x.device
        d_char = char_embeddings.size(2)
        self._init_window_proj(d_char, d_model, device)

        # 1. Causal self-attention
        residual = x
        x_norm = self.self_attn_norm(x)
        x_attn, _ = self.self_attn(
            x_norm, x_norm, x_norm,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask
        )
        x = residual + self.dropout(x_attn)

        # 2. Gaussian cross-attention (step by step for monotonic κ tracking)
        residual = x
        x_norm = self.cross_attn_norm(x)

        all_phi = []
        all_windows = []
        kappa = prev_kappa

        for t in range(seq_len):
            state_t = x_norm[:, t, :]  # (batch, d_model)
            window_t, phi_t, kappa, _, _ = self.gaussian_attn(
                state_t, char_embeddings, char_lengths, kappa
            )
            all_phi.append(phi_t)
            all_windows.append(window_t)

        all_phi = torch.stack(all_phi, dim=1)       # (batch, seq_len, max_char_len)
        all_windows = torch.stack(all_windows, dim=1)  # (batch, seq_len, d_char)

        # Project windows to d_model and add as residual
        window_proj = self.window_proj(all_windows)  # (batch, seq_len, d_model)
        x = residual + self.dropout(window_proj)

        # 3. Feed-forward
        residual = x
        x = residual + self.ff(self.ff_norm(x))

        return x, all_phi, kappa


# ─────────────────── Mixture Density Network Head ───────────────────

class MDNHead(nn.Module):
    """
    Mixture Density Network output head.

    Produces parameters for a Gaussian Mixture Model over 2D stroke offsets (dx, dy)
    plus a Bernoulli probability for end-of-stroke (eos).

    Per mixture component: π (weight), μ₁, μ₂ (means), σ₁, σ₂ (std devs), ρ (correlation)
    Total output per timestep: 6K + 1 (K = num mixture components)
    """

    def __init__(self, d_model, num_components=20):
        super().__init__()
        self.num_components = num_components
        self.output_units = 6 * num_components + 1
        self.proj = nn.Linear(d_model, self.output_units)

    def forward(self, x, bias=0.0):
        """
        Args:
            x: (batch, seq_len, d_model) or (batch, d_model)
            bias: sampling bias (higher = neater handwriting)

        Returns:
            pis: mixture weights — (batch, [seq_len,] K)
            mus: means — (batch, [seq_len,] 2K)
            sigmas: std devs — (batch, [seq_len,] 2K)
            rhos: correlations — (batch, [seq_len,] K)
            es: end-of-stroke prob — (batch, [seq_len,] 1)
        """
        K = self.num_components
        params = self.proj(x)  # (..., 6K+1)

        # Split into components
        pis = params[..., :K]
        sigmas = params[..., K:3*K]
        rhos = params[..., 3*K:4*K]
        mus = params[..., 4*K:6*K]
        es = params[..., 6*K:]

        # Apply bias for sampling control
        pis = pis * (1 + bias)
        sigmas = sigmas - bias

        # Activations
        pis = F.softmax(pis, dim=-1)
        sigmas = torch.exp(sigmas).clamp(min=1e-4)
        rhos = torch.tanh(rhos).clamp(min=-0.999, max=0.999)
        es = torch.sigmoid(es).clamp(min=1e-8, max=1.0 - 1e-8)

        return pis, mus, sigmas, rhos, es


# ─────────────────── Full Handwriting Transformer Model ───────────────────

class HandwritingTransformer(nn.Module):
    """
    Full transformer-based handwriting synthesis model.

    Text conditioning uses Gaussian attention masks (monotonic, location-sensitive).
    Output uses MDN (bivariate Gaussian mixture + Bernoulli).
    """

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        d_model=256,
        n_heads=4,
        n_decoder_layers=4,
        n_encoder_layers=2,
        d_ff=512,
        n_gaussian_components=10,
        n_mixture_components=20,
        dropout=0.1,
        max_stroke_len=1200,
        max_char_len=80,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_gaussian_components = n_gaussian_components
        self.n_decoder_layers = n_decoder_layers
        self.vocab_size = vocab_size

        # ── Text encoder ──
        self.char_embedding = nn.Embedding(vocab_size, d_model)
        self.char_pos_encoding = PositionalEncoding(d_model, max_len=max_char_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.text_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_encoder_layers)

        # ── Stroke input projection ──
        self.input_proj = nn.Linear(3, d_model)  # (dx, dy, eos) → d_model
        self.stroke_pos_encoding = PositionalEncoding(d_model, max_len=max_stroke_len, dropout=dropout)

        # ── Transformer decoder layers with Gaussian attention ──
        self.decoder_layers = nn.ModuleList([
            GaussianTransformerDecoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                n_gaussian_components=n_gaussian_components,
                dropout=dropout,
            )
            for _ in range(n_decoder_layers)
        ])

        # ── MDN output head ──
        self.mdn = MDNHead(d_model, n_mixture_components)

    def _generate_causal_mask(self, seq_len, device):
        """Generate upper-triangular causal mask for self-attention."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def encode_text(self, c, c_len):
        """
        Encode character sequence.

        Args:
            c: (batch, max_char_len) — integer character indices
            c_len: (batch,) — true character lengths

        Returns:
            char_embeddings: (batch, max_char_len, d_model)
        """
        # Create padding mask for encoder (True = ignore)
        max_len = c.size(1)
        padding_mask = torch.arange(max_len, device=c.device).unsqueeze(0) >= c_len.unsqueeze(1)

        x = self.char_embedding(c)  # (batch, max_char_len, d_model)
        x = self.char_pos_encoding(x)
        x = self.text_encoder(x, src_key_padding_mask=padding_mask)
        return x

    def forward(self, strokes, c, c_len, stroke_lengths=None):
        """
        Forward pass for training (teacher forcing).

        Args:
            strokes: (batch, max_stroke_len, 3) — input strokes (dx, dy, eos)
            c: (batch, max_char_len) — character indices
            c_len: (batch,) — character lengths
            stroke_lengths: (batch,) — true stroke lengths (for padding mask)

        Returns:
            pis, mus, sigmas, rhos, es: MDN parameters at each timestep
            phi_list: list of attention weight tensors (one per layer)
        """
        batch_size, seq_len, _ = strokes.shape
        device = strokes.device

        # Encode text
        char_embeddings = self.encode_text(c, c_len)  # (batch, max_char_len, d_model)

        # Project stroke inputs
        x = self.input_proj(strokes)  # (batch, seq_len, d_model)
        x = self.stroke_pos_encoding(x)

        # Causal mask for self-attention
        causal_mask = self._generate_causal_mask(seq_len, device)

        # Padding mask for self-attention (True = ignore)
        key_padding_mask = None
        if stroke_lengths is not None:
            key_padding_mask = torch.arange(seq_len, device=device).unsqueeze(0) >= stroke_lengths.unsqueeze(1)

        # Initialize κ for each layer
        kappas = [
            torch.zeros(batch_size, self.n_gaussian_components, device=device)
            for _ in range(self.n_decoder_layers)
        ]

        # Run through decoder layers
        phi_list = []
        for i, layer in enumerate(self.decoder_layers):
            x, phi, kappas[i] = layer(
                x, char_embeddings, c_len, kappas[i],
                causal_mask=causal_mask,
                key_padding_mask=key_padding_mask
            )
            phi_list.append(phi)

        # MDN output
        pis, mus, sigmas, rhos, es = self.mdn(x, bias=0.0)

        return pis, mus, sigmas, rhos, es, phi_list

    def init_state(self, batch_size, device):
        """Initialize autoregressive generation state (kappa per layer)."""
        return [
            torch.zeros(batch_size, self.n_gaussian_components, device=device)
            for _ in range(self.n_decoder_layers)
        ]


# ─────────────────── Loss Functions ───────────────────

def compute_nll_loss(y, lengths, pis, mus, sigmas, rhos, es, eps=1e-8):
    """
    Compute negative log-likelihood for the MDN output.

    Args:
        y: (batch, seq_len, 3) — target strokes (dx, dy, eos)
        lengths: (batch,) — true sequence lengths
        pis: (batch, seq_len, K) — mixture weights
        mus: (batch, seq_len, 2K) — means
        sigmas: (batch, seq_len, 2K) — std devs
        rhos: (batch, seq_len, K) — correlations
        es: (batch, seq_len, 1) — end-of-stroke probabilities

    Returns:
        loss: scalar — mean negative log-likelihood
    """
    K = pis.size(-1)

    y1 = y[:, :, 0:1]  # (batch, seq_len, 1)
    y2 = y[:, :, 1:2]
    y3 = y[:, :, 2:3]  # eos target

    mu1 = mus[:, :, :K]      # (batch, seq_len, K)
    mu2 = mus[:, :, K:2*K]
    sigma1 = sigmas[:, :, :K]
    sigma2 = sigmas[:, :, K:2*K]

    # Bivariate Gaussian likelihood
    rho_sq = rhos.pow(2)
    norm = 1.0 / (2 * math.pi * sigma1 * sigma2 * torch.sqrt(1 - rho_sq + eps))

    Z = ((y1 - mu1) / sigma1).pow(2) + \
        ((y2 - mu2) / sigma2).pow(2) - \
        2 * rhos * (y1 - mu1) * (y2 - mu2) / (sigma1 * sigma2)

    exp_term = -Z / (2 * (1 - rho_sq + eps))
    gaussian_likelihoods = torch.exp(exp_term) * norm  # (batch, seq_len, K)

    # GMM likelihood: weighted sum over components
    gmm_likelihood = (pis * gaussian_likelihoods).sum(dim=-1)  # (batch, seq_len)
    gmm_likelihood = gmm_likelihood.clamp(min=eps)

    # Bernoulli likelihood for end-of-stroke
    bernoulli_likelihood = torch.where(
        y3.squeeze(-1) == 1.0, es.squeeze(-1), 1.0 - es.squeeze(-1)
    )  # (batch, seq_len)

    # NLL
    nll = -(torch.log(gmm_likelihood) + torch.log(bernoulli_likelihood + eps))

    # Mask out padding
    seq_len = nll.size(1)
    mask = torch.arange(seq_len, device=nll.device).unsqueeze(0) < lengths.unsqueeze(1)

    # Also mask NaNs
    valid_mask = mask & ~torch.isnan(nll)
    nll = torch.where(valid_mask, nll, torch.zeros_like(nll))

    num_valid = valid_mask.float().sum(dim=1).clamp(min=1.0)
    loss = (nll.sum(dim=1) / num_valid).mean()

    return loss


# ─────────────────── Sampling Utilities ───────────────────

def sample_from_mdn(pis, mus, sigmas, rhos, es, bias=0.0):
    """
    Draw a single sample from the MDN output distribution.

    Args:
        pis: (batch, K) — mixture weights
        mus: (batch, 2K) — means
        sigmas: (batch, 2K) — std devs
        rhos: (batch, K) — correlations
        es: (batch, 1) — end-of-stroke probability
        bias: float — bias for sampling (0 = unbiased)

    Returns:
        sample: (batch, 3) — sampled (dx, dy, eos)
    """
    batch_size = pis.size(0)
    K = pis.size(1)
    device = pis.device

    # Select mixture component
    component_idx = torch.multinomial(pis, 1).squeeze(1)  # (batch,)

    # Gather parameters for selected component
    idx = component_idx.unsqueeze(1)  # (batch, 1)
    mu1 = mus[:, :K].gather(1, idx).squeeze(1)       # (batch,)
    mu2 = mus[:, K:].gather(1, idx).squeeze(1)
    sigma1 = sigmas[:, :K].gather(1, idx).squeeze(1)
    sigma2 = sigmas[:, K:].gather(1, idx).squeeze(1)
    rho = rhos.gather(1, idx).squeeze(1)

    # Sample from bivariate Gaussian
    z1 = torch.randn(batch_size, device=device)
    z2 = torch.randn(batch_size, device=device)

    x1 = mu1 + sigma1 * z1
    x2 = mu2 + sigma2 * (rho * z1 + torch.sqrt(1 - rho.pow(2).clamp(max=0.999)) * z2)

    # Sample end-of-stroke from Bernoulli
    eos = torch.bernoulli(es.squeeze(1))

    return torch.stack([x1, x2, eos], dim=1)  # (batch, 3)


# ─────────────────── Autoregressive Generation ───────────────────

@torch.no_grad()
def generate_sequence(model, c, c_len, max_steps=1200, bias=0.0, prime_strokes=None, prime_len=None):
    """
    Autoregressively generate a handwriting sequence.

    Args:
        model: HandwritingTransformer
        c: (batch, max_char_len) — character indices
        c_len: (batch,) — character lengths
        max_steps: int — maximum generation steps
        bias: float — sampling bias
        prime_strokes: optional (batch, prime_len, 3) — priming strokes
        prime_len: optional (batch,) — priming lengths

    Returns:
        samples: (batch, T, 3) — generated stroke sequences
    """
    model.eval()
    device = next(model.parameters()).device
    batch_size = c.size(0)

    # Encode text
    char_embeddings = model.encode_text(c, c_len)

    # Initialize kappas
    kappas = model.init_state(batch_size, device)

    # Initialize with start token: (0, 0, 1)
    current_input = torch.tensor([[0.0, 0.0, 1.0]], device=device).expand(batch_size, 1, 3)

    # If priming, run through prime strokes first
    if prime_strokes is not None:
        # Prepend start token
        primed_input = torch.cat([current_input, prime_strokes], dim=1)  # (batch, 1+prime_len, 3)
        x = model.input_proj(primed_input)
        x = model.stroke_pos_encoding(x)

        seq_len = x.size(1)
        causal_mask = model._generate_causal_mask(seq_len, device)

        for i, layer in enumerate(model.decoder_layers):
            x, _, kappas[i] = layer(x, char_embeddings, c_len, kappas[i], causal_mask=causal_mask)

        # Get output for last primed timestep
        last_output = x[:, -1:, :]
        pis, mus, sigmas, rhos, es = model.mdn(last_output, bias=bias)
        sample = sample_from_mdn(
            pis.squeeze(1), mus.squeeze(1), sigmas.squeeze(1), rhos.squeeze(1), es.squeeze(1), bias
        )
        all_samples = [sample]
        current_input = sample.unsqueeze(1)
        start_pos = seq_len
    else:
        # Generate first sample from start token
        x = model.input_proj(current_input)
        x = model.stroke_pos_encoding(x)

        for i, layer in enumerate(model.decoder_layers):
            x, _, kappas[i] = layer(x, char_embeddings, c_len, kappas[i])

        pis, mus, sigmas, rhos, es = model.mdn(x, bias=bias)
        sample = sample_from_mdn(
            pis.squeeze(1), mus.squeeze(1), sigmas.squeeze(1), rhos.squeeze(1), es.squeeze(1), bias
        )
        all_samples = [sample]
        current_input = sample.unsqueeze(1)
        start_pos = 1

    # Auto-regressive generation loop
    # For efficiency, we process one step at a time, maintaining running kappa state
    for step in range(max_steps - 1):
        x = model.input_proj(current_input)  # (batch, 1, d_model)

        # Add positional encoding for current position
        pos = start_pos + step
        if pos < model.stroke_pos_encoding.pe.size(1):
            x = x + model.stroke_pos_encoding.pe[:, pos:pos+1, :]

        # Run through decoder layers (single step, using accumulated kappa)
        for i, layer in enumerate(model.decoder_layers):
            # Single-step: no causal mask needed (just one token)
            residual = x
            x_norm = layer.self_attn_norm(x)
            # Self-attention with just current token (could cache KV for efficiency)
            x_attn, _ = layer.self_attn(x_norm, x_norm, x_norm)
            x = residual + layer.dropout(x_attn)

            # Gaussian cross-attention
            residual = x
            x_norm = layer.cross_attn_norm(x)
            state_t = x_norm.squeeze(1)
            window_t, phi_t, kappas[i], _, _ = layer.gaussian_attn(
                state_t, char_embeddings, c_len, kappas[i]
            )
            layer._init_window_proj(char_embeddings.size(2), model.d_model, device)
            window_proj = layer.window_proj(window_t.unsqueeze(1))
            x = residual + layer.dropout(window_proj)

            # Feed-forward
            residual = x
            x = residual + layer.ff(layer.ff_norm(x))

        # MDN output
        pis, mus, sigmas, rhos, es = model.mdn(x, bias=bias)
        sample = sample_from_mdn(
            pis.squeeze(1), mus.squeeze(1), sigmas.squeeze(1), rhos.squeeze(1), es.squeeze(1), bias
        )
        all_samples.append(sample)
        current_input = sample.unsqueeze(1)

        # Check termination: all sequences have ended
        # Check if attention has passed the end of text
        for layer_kappa in kappas:
            max_kappa = layer_kappa.max(dim=1)[0]
            past_end = (max_kappa >= c_len.float() - 1)
            eos_signal = sample[:, 2] > 0.5
            finished = past_end & eos_signal
            if finished.all():
                break

    samples = torch.stack(all_samples, dim=1)  # (batch, T, 3)
    return samples


# ─────────────────── Model Factory ───────────────────

def create_model(
    d_model=256,
    n_heads=4,
    n_decoder_layers=4,
    n_encoder_layers=2,
    d_ff=512,
    n_gaussian_components=10,
    n_mixture_components=20,
    dropout=0.1,
    device='cpu',
):
    """Create and return a HandwritingTransformer model."""
    model = HandwritingTransformer(
        vocab_size=VOCAB_SIZE,
        d_model=d_model,
        n_heads=n_heads,
        n_decoder_layers=n_decoder_layers,
        n_encoder_layers=n_encoder_layers,
        d_ff=d_ff,
        n_gaussian_components=n_gaussian_components,
        n_mixture_components=n_mixture_components,
        dropout=dropout,
    )
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created with {num_params:,} trainable parameters")

    return model
