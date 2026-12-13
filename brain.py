"""Batched feed-forward network: 8 -> HIDDEN (tanh) -> 2 (tanh). No project imports except config sizes."""
import numpy as np

from config import GENOME_SIZE, HIDDEN, INIT_STD, N_INPUTS, N_OUTPUTS


def random_genomes(n, rng):
    return rng.normal(0, INIT_STD, (n, GENOME_SIZE))


def unpack(genomes):
    P, i = genomes.shape[0], 0
    W1 = genomes[:, i:i + N_INPUTS * HIDDEN].reshape(P, N_INPUTS, HIDDEN); i += N_INPUTS * HIDDEN
    b1 = genomes[:, i:i + HIDDEN]; i += HIDDEN
    W2 = genomes[:, i:i + HIDDEN * N_OUTPUTS].reshape(P, HIDDEN, N_OUTPUTS); i += HIDDEN * N_OUTPUTS
    b2 = genomes[:, i:i + N_OUTPUTS]
    return W1, b1, W2, b2


def forward(genomes, X):
    """genomes (P, GENOME_SIZE), X (P, N_INPUTS) -> (P, 2) = [steer, accel] in -1..1."""
    W1, b1, W2, b2 = unpack(genomes)
    h = np.tanh(np.einsum("pi,pih->ph", X, W1) + b1)
    return np.tanh(np.einsum("ph,pho->po", h, W2) + b2)
