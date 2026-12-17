"""Overlap-matched null control, zero-based number labels."""
def relabel(port, rng):
    return rng.permutation(45)[port]
