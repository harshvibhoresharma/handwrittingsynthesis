import os
import logging
import numpy as np
import svgwrite

import drawing
from rnn import rnn


class Hand(object):

    def __init__(self):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

        self.nn = rnn(
            log_dir='logs',
            checkpoint_dir='checkpoints',
            prediction_dir='predictions',
            learning_rates=[.0001, .00005, .00002],
            batch_sizes=[32, 64, 64],
            patiences=[1500, 1000, 500],
            beta1_decays=[.9, .9, .9],
            validation_batch_size=32,
            optimizer='rms',
            num_training_steps=100000,
            warm_start_init_step=17900,
            regularization_constant=0.0,
            keep_prob=1.0,
            enable_parameter_averaging=False,
            min_steps_to_checkpoint=2000,
            log_interval=20,
            logging_level=logging.CRITICAL,
            grad_clip=10,
            lstm_size=400,
            output_mixture_components=20,
            attention_mixture_components=10
        )

        self.nn.restore()

    def write(self, filename, lines, biases=None):

        valid_char_set = set(drawing.alphabet)

        for line_num, line in enumerate(lines):
            if len(line) > 75:
                raise ValueError(f"Line {line_num} exceeds 75 characters.")

            for char in line:
                if char not in valid_char_set:
                    raise ValueError(f"Invalid character '{char}' in line {line_num}")

        strokes = self._sample(lines, biases=biases)
        self._draw(strokes, lines, filename)

    def _sample(self, lines, biases=None):

        num_samples = len(lines)
        max_tsteps = 40 * max([len(i) for i in lines])
        biases = biases if biases is not None else [0.5] * num_samples

        x_prime = np.zeros([num_samples, 1200, 3])
        x_prime_len = np.zeros([num_samples])
        chars = np.zeros([num_samples, 120])
        chars_len = np.zeros([num_samples])

        # 🔥 LOAD YOUR CUSTOM STYLE ONCE
        x_p = np.load('styles/harsh_writing-strokes.npy')
        c_p = np.load('styles/harsh_writing-chars.npy')

        # Decode numeric chars → string
        c_style_text = ''.join(
            [chr(drawing.num_to_alpha[int(i)]) for i in c_p if i != 0]
        )

        for i, line in enumerate(lines):

            # Prime with your style text + requested line
            c_full = c_style_text + " " + line
            c_encoded = drawing.encode_ascii(c_full)

            # Prevent overflow
            c_encoded = c_encoded[:drawing.MAX_CHAR_LEN]

            x_prime[i, :len(x_p), :] = x_p
            x_prime_len[i] = len(x_p)

            chars[i, :len(c_encoded)] = c_encoded
            chars_len[i] = len(c_encoded)

        [samples] = self.nn.session.run(
            [self.nn.sampled_sequence],
            feed_dict={
                self.nn.prime: True,
                self.nn.x_prime: x_prime,
                self.nn.x_prime_len: x_prime_len,
                self.nn.num_samples: num_samples,
                self.nn.sample_tsteps: max_tsteps,
                self.nn.c: chars,
                self.nn.c_len: chars_len,
                self.nn.bias: biases
            }
        )

        samples = [sample[~np.all(sample == 0.0, axis=1)] for sample in samples]
        return samples

    def _draw(self, strokes, lines, filename):

        line_height = 60
        view_width = 1000
        view_height = line_height * (len(strokes) + 1)

        dwg = svgwrite.Drawing(filename=filename)
        dwg.viewbox(width=view_width, height=view_height)
        dwg.add(dwg.rect(insert=(0, 0), size=(view_width, view_height), fill='white'))

        initial_coord = np.array([0, -(3 * line_height / 4)])

        for offsets, line in zip(strokes, lines):

            if not line:
                initial_coord[1] -= line_height
                continue

            offsets[:, :2] *= 1.5
            coords = drawing.offsets_to_coords(offsets)
            coords = drawing.denoise(coords)
            coords[:, :2] = drawing.align(coords[:, :2])

            coords[:, 1] *= -1
            coords[:, :2] -= coords[:, :2].min() + initial_coord
            coords[:, 0] += (view_width - coords[:, 0].max()) / 2

            prev_eos = 1.0
            path_string = "M0,0 "

            for x, y, eos in coords:
                command = 'M' if prev_eos == 1.0 else 'L'
                path_string += f"{command}{x},{y} "
                prev_eos = eos

            path = svgwrite.path.Path(path_string)
            path = path.stroke(color="black", width=2, linecap='round').fill("none")
            dwg.add(path)

            initial_coord[1] -= line_height

        dwg.save()


# ==============================
# RUN YOUR CUSTOM STYLE
# ==============================

if __name__ == '__main__':

    hand = Hand()

    lines = [
        "this is for my pbl presentation",
        "Harsh Vibhore Sharma"
    ]

    biases = [.75 for _ in lines]

    hand.write(
        filename='img/harsh_custom.svg',
        lines=lines,
        biases=biases
    )

    print("Custom handwriting generated → img/harsh_custom.svg")
