"""Triads with a common anchor. Only observed, masked arrays leave this layer."""

from dataclasses import dataclass
from hashlib import sha256
import numpy as np

from .plan import DrawKey


def array_digest(*arrays):
    """Shape, type and little-endian bytes, including a canonical missing mask."""
    h = sha256()
    for array in arrays:
        a = np.asarray(array)
        if a.dtype.hasobject:
            raise ValueError("object arrays have no portable byte fingerprint")
        a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
        h.update(f"{a.dtype.str}:{a.shape}:".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def stream_ids(rng, key):
    """No bridge from worker, method, mask, study, or iteration order to randomness."""
    prefix = (rng["stage_codes"][key.stage], rng["design_codes"][key.design], key.n, key.rep)
    return {label: (*prefix, code) for label, code in rng["component_codes"].items()}


def _stream(rng, key, component):
    seed = np.random.SeedSequence(
        rng["master_seeds"][key.stage], spawn_key=stream_ids(rng, key)[component]
    )
    return np.random.Generator(np.random.PCG64(seed))


def design_inputs(protocol, key, signs):
    """Pure transform, also checked against all the deterministic G0 histories."""
    model = protocol.document["model"]
    design = protocol.document["designs"][key.design]
    z, marker = np.tile(model["center_types"], (key.n // 4, 1)).T
    signs = np.asarray(signs, dtype=float)
    if signs.shape != (key.n, 4) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("invalid anchor signs")
    v, u = signs[:, 0], signs[:, 1:]
    anchor = 2 * (v[:, None] > 0) + (u > 0)
    h = model["exp_gamma"] ** np.array(model["X"])
    mean = model["spacing"] * model["beta"] * np.array(model["W"]) + h * (
        model["baseline"] + design["delta"] * z[:, None] + v[:, None] * model["l"] + design["a"] * u
    )
    p = np.array([num / den for num, den in model["p_by_V"]])[(v > 0).astype(int)]
    return anchor, marker, mean, p


def singleton_probabilities(model, mask, p, u, marker):
    t = u.mean(axis=1)
    if mask == "C":
        t = marker * t
    eps = 0 if mask == "B" else model["epsilon"]
    base = p * (1 - p) ** 2
    return (base[:, None] + eps * t[:, None] * model["w"]) / (3 * base[:, None])


def couple(model, masks, p, u, marker, size, identity):
    """Given M, use one uniform per center, including for the absent member at M=2."""
    if (
        not np.isin(size, [0, 1, 2, 3]).all()
        or not np.all((identity >= 0) & (identity < 1))
        or size.shape != p.shape
        or identity.shape != p.shape
    ):
        raise ValueError("invalid attendance inputs")
    slots = np.arange(3)
    shared = (size[:, None] == 3) | (
        (size[:, None] == 2) & (slots != np.floor(3 * identity)[:, None])
    )
    single = size == 1
    result = {}
    for mask in masks:
        probs = singleton_probabilities(model, mask, p, u, marker)
        if not np.all(probs > 0) or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-14):
            raise ValueError("invalid singleton probabilities")
        cdf = np.cumsum(probs[single], axis=1)[:, :2]
        chosen = (identity[single, None] >= cdf).sum(axis=1)
        visit = shared.copy()
        visit[single] = slots == chosen[:, None]
        result[mask] = visit
    return result


@dataclass(frozen=True)
class Observed:
    key: DrawKey
    anchor: np.ndarray
    marker: np.ndarray
    masked: dict[str, np.ndarray]
    generation_sha256: str

    def inputs(self, request):
        if request.design != self.key.design:
            raise ValueError("cross-design observation request")
        d = self.masked[request.mask]
        if request.method in ("P", "J"):
            d = np.where(np.isfinite(d).sum(axis=1, keepdims=True) >= 2, d, np.nan)
            d.setflags(write=False)
        return self.anchor, d, self.marker if request.needs_marker else None


def observe(key, anchor, marker, increments, masks):
    fingerprint = array_digest(anchor, marker, increments)
    masked = {key: np.where(present, increments, np.nan) for key, present in masks.items()}
    for a in (anchor, marker, *masked.values()):
        a.setflags(write=False)
    return Observed(key, anchor, marker, masked, fingerprint)


def draw(protocol, rng, job):
    """One complete draw per generation key, independent of the requested analyses."""
    key = job.key
    signs = 2 * _stream(rng, key, "signs").integers(0, 2, size=(key.n, 4)) - 1
    anchor, marker, mean, p = design_inputs(protocol, key, signs)
    increments = _stream(rng, key, "increments").poisson(mean)
    size = _stream(rng, key, "attendance_size").binomial(3, p)
    identity = _stream(rng, key, "attendance_identity").random(key.n)
    masks = couple(protocol.document["model"], job.masks, p, signs[:, 1:], marker, size, identity)
    return observe(key, anchor, marker, increments, masks)
