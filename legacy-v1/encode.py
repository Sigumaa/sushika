"""Serialize the 4-layer quantized CNN as a small standalone PyTorch expression."""
import numpy as np

def pack(w):
    # A permutation of hidden channels can avoid escape sequences in a bytes literal.
    levels = np.rint(w * 5).astype(int) + 4
    assert levels.min() >= 0 and levels.max() <= 8
    rng = np.random.default_rng(77)
    layers = np.split(levels, [3, 9, 15], axis=1)
    for attempt in range(20000):
        prev = np.arange(3)
        reordered = []
        for layer in layers:
            perm = rng.permutation(6) if attempt else np.arange(6)
            reordered.append(layer[perm][:, prev])
            prev = perm
        values = np.concatenate(reordered, 1).ravel()
        codes = 9 * values[::2] + values[1::2]
        # Add 81 without changing either base-9 digit.
        codes = np.where((codes < 33) | (codes == 34), codes + 81, codes)
        if 92 not in codes:
            return bytes(codes.astype(np.uint8)).decode('ascii')
    raise ValueError('Could not avoid backslash')

def encode(w, threshold):
    token = pack(w)
    threshold = f'{threshold:.3f}'.lstrip('0')
    return f'''from torch import*
X=stack([X,X.mT])
X-=.75*X.mean((2,3),True)
for k in tensor([c//i%9/5-.8 for c in b"{token}"for i in(9,1)]).view(6,21,1,3).split((3,6,6,6),1):X=max_pool2d(conv2d(X,k),2).tanh().mT
p=X.mean()>{threshold}'''.encode('ascii')
