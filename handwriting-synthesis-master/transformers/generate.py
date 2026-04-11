"""
Handwriting generation script for the Transformer model.

Usage:
    python generate.py --text "Hello World"
    python generate.py --text "Hello World" --bias 0.75 --output hello.svg
    python generate.py --text "Line 1" --text "Line 2" --style-prime
"""

from __future__ import print_function
import argparse
import os
import sys
import numpy as np
import torch
import svgwrite

# Add parent directory to path for drawing utilities
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import drawing

from model import HandwritingTransformer, generate_sequence, VOCAB_SIZE


def get_args():
    parser = argparse.ArgumentParser(description='Generate handwriting with Transformer model')

    parser.add_argument('--text', type=str, nargs='+', required=True,
                        help='Text lines to generate (each --text is a new line)')
    parser.add_argument('--output', type=str, default='output.svg',
                        help='Output SVG filename')
    parser.add_argument('--checkpoint', type=str, default='checkpoints_transformer/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--bias', type=float, default=0.75,
                        help='Sampling bias (higher = neater, 0 = unbiased)')
    parser.add_argument('--max-steps', type=int, default=1200,
                        help='Maximum generation steps per line')
    parser.add_argument('--device', type=str, default='auto',
                        help="Device: 'cpu', 'cuda', or 'auto'")

    # Style priming
    parser.add_argument('--style-prime', action='store_true',
                        help='Use style priming from styles directory')
    parser.add_argument('--style-path', type=str, default=None,
                        help='Path to style strokes .npy file')
    parser.add_argument('--style-chars-path', type=str, default=None,
                        help='Path to style chars .npy file')

    return parser.parse_args()


def encode_text(text):
    """Encode a text string to integer array using the project alphabet."""
    return drawing.encode_ascii(text)


def load_model(checkpoint_path, device):
    """Load a trained HandwritingTransformer from checkpoint."""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Get model args from checkpoint
    args = checkpoint.get('args', None)
    if args is not None:
        model = HandwritingTransformer(
            vocab_size=VOCAB_SIZE,
            d_model=getattr(args, 'd_model', 256),
            n_heads=getattr(args, 'n_heads', 4),
            n_decoder_layers=getattr(args, 'n_decoder_layers', 4),
            n_encoder_layers=getattr(args, 'n_encoder_layers', 2),
            d_ff=getattr(args, 'd_ff', 512),
            n_gaussian_components=getattr(args, 'n_gaussian', 10),
            n_mixture_components=getattr(args, 'n_mixture', 20),
            dropout=0.0,  # No dropout at inference
        )
    else:
        model = HandwritingTransformer(dropout=0.0)

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Model loaded (epoch {checkpoint.get('epoch', '?')})")
    return model


def generate_handwriting(model, lines, device, bias=0.75, max_steps=1200,
                         style_strokes=None, style_chars=None):
    """
    Generate handwriting strokes for each line of text.

    Args:
        model: Trained HandwritingTransformer
        lines: List of text strings
        device: torch device
        bias: Sampling bias
        max_steps: Max generation steps per line
        style_strokes: Optional numpy array of priming strokes
        style_chars: Optional numpy array of priming characters

    Returns:
        List of numpy arrays, each (T, 3) stroke offsets
    """
    all_strokes = []

    for line in lines:
        if not line.strip():
            all_strokes.append(np.zeros((1, 3)))
            continue

        # Encode text
        c_encoded = encode_text(line)
        c_encoded = c_encoded[:drawing.MAX_CHAR_LEN]

        # Prepare tensors
        c = torch.from_numpy(c_encoded).unsqueeze(0).long().to(device)
        c_len = torch.tensor([len(c_encoded)], dtype=torch.long, device=device)

        # Priming
        prime_strokes = None
        prime_len = None
        if style_strokes is not None:
            prime_strokes = torch.from_numpy(style_strokes).unsqueeze(0).float().to(device)
            prime_len = torch.tensor([len(style_strokes)], dtype=torch.long, device=device)

        # Generate
        max_tsteps = min(max_steps, 40 * len(line))
        samples = generate_sequence(
            model, c, c_len,
            max_steps=max_tsteps,
            bias=bias,
            prime_strokes=prime_strokes,
            prime_len=prime_len,
        )

        # Convert to numpy
        strokes = samples[0].cpu().numpy()

        # Remove zero-padding
        mask = ~np.all(strokes == 0.0, axis=1)
        strokes = strokes[mask]

        all_strokes.append(strokes)

    return all_strokes


def draw_svg(strokes, lines, filename, line_height=60, view_width=1000):
    """
    Render strokes as SVG, matching the original project's drawing style.

    Args:
        strokes: List of (T, 3) numpy arrays
        lines: List of text strings
        filename: Output SVG path
        line_height: Vertical spacing between lines
        view_width: SVG viewport width
    """
    view_height = line_height * (len(strokes) + 1)

    dwg = svgwrite.Drawing(filename=filename)
    dwg.viewbox(width=view_width, height=view_height)
    dwg.add(dwg.rect(insert=(0, 0), size=(view_width, view_height), fill='white'))

    initial_coord = np.array([0, -(3 * line_height / 4)])

    for offsets, line in zip(strokes, lines):
        if not line.strip():
            initial_coord[1] -= line_height
            continue

        offsets[:, :2] *= 1.5

        # Convert offsets to coordinates
        coords = drawing.offsets_to_coords(offsets)

        # Denoise
        try:
            coords = drawing.denoise(coords)
        except Exception:
            pass  # Skip denoising if too short

        # Align
        try:
            coords[:, :2] = drawing.align(coords[:, :2])
        except Exception:
            pass  # Skip alignment if singular

        coords[:, 1] *= -1
        coords[:, :2] -= coords[:, :2].min(axis=0) + initial_coord
        coords[:, 0] += (view_width - coords[:, 0].max()) / 2

        # Build SVG path
        prev_eos = 1.0
        path_string = "M0,0 "

        for x, y, eos in coords:
            command = 'M' if prev_eos == 1.0 else 'L'
            path_string += f"{command}{x:.2f},{y:.2f} "
            prev_eos = eos

        path = svgwrite.path.Path(path_string)
        path = path.stroke(color="black", width=2, linecap='round').fill("none")
        dwg.add(path)

        initial_coord[1] -= line_height

    dwg.save()
    print(f"SVG saved to: {filename}")


def main():
    args = get_args()

    # Device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Validate input
    valid_chars = set(drawing.alphabet)
    for i, line in enumerate(args.text):
        if len(line) > 75:
            print(f"WARNING: Line {i} exceeds 75 characters, truncating.")
            args.text[i] = line[:75]
        for char in line:
            if char not in valid_chars:
                print(f"WARNING: Invalid character '{char}' in line {i}")

    # Load model
    model = load_model(args.checkpoint, device)

    # Load style priming if requested
    style_strokes = None
    style_chars = None
    if args.style_prime:
        style_dir = os.path.join(os.path.dirname(__file__), '..', 'styles')
        strokes_path = args.style_path or os.path.join(style_dir, 'harsh_writing-strokes.npy')
        chars_path = args.style_chars_path or os.path.join(style_dir, 'harsh_writing-chars.npy')

        if os.path.exists(strokes_path):
            style_strokes = np.load(strokes_path)
            print(f"Loaded style priming strokes: {strokes_path}")
        if os.path.exists(chars_path):
            style_chars = np.load(chars_path)
            print(f"Loaded style priming chars: {chars_path}")

    # Generate
    print(f"\nGenerating handwriting for {len(args.text)} line(s)...")
    strokes = generate_handwriting(
        model, args.text, device,
        bias=args.bias,
        max_steps=args.max_steps,
        style_strokes=style_strokes,
        style_chars=style_chars,
    )

    # Draw SVG
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    draw_svg(strokes, args.text, args.output)

    print("Done!")


if __name__ == '__main__':
    main()
