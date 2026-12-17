"""PyTorch-free serving engine: the same saved files, networks and SHAP method in NumPy.

Why it exists. The web app is deployed as a Vercel Python Function, and a function bundle
can hold at most 500 MB. PyTorch alone takes about 1.2 GB once installed, and scikit-learn
with SciPy takes another 160 MB. This module needs only NumPy. It reads the SAME files that
src/inference.py checks against saved_models/weights_manifest.json:

    saved_models/**/*.pt          PyTorch checkpoints, read with a restricted unpickler that
                                  accepts only tensors, dicts, lists and numbers (no code)
    preprocessors/preprocessor.pkl the fitted ColumnTransformer, read with a restricted unpickler;
                                  its StandardScaler and OneHotEncoder parameters are applied
                                  with the same float64 arithmetic scikit-learn uses

The five networks are re-written for evaluation mode (Dropout off, BatchNorm with its running
statistics). A small reverse-mode autodiff (`Tape`) gives the input gradients that Expected
Gradients needs, and `expected_gradients` mirrors src/explainability.py step by step.

src/inference.py uses this module when PyTorch is not installed, or when
EDUGUARD_BACKEND=numpy. tests/test_numpy_runtime.py checks it against PyTorch on every
test-split student: the same class for all 664 x 5 predictions, probabilities within 1e-5,
SHAP values within 1e-5, and the same encoded bytes from the preprocessor.
"""

import ast
import io
import math
import pickle
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
F32 = np.float32

__all__ = [
    "BASELINES", "GROUP_SHORT_NAMES", "SEMANTIC_GROUPS", "NumpyPreprocessor", "Tape", "aggregate_to_raw",
    "attention_rollout", "build_model", "encoded_feature_owners", "expected_gradients",
    "expected_probabilities", "load_baseline_checkpoint", "load_preprocessor", "load_proposed_checkpoint",
    "read_checkpoint",
]


# ======================================================== constants of the model code
def _module_constants(path, names):
    """Literal constants of a source file, read with ast so the file is not imported.

    src/proposed_model.py needs PyTorch to import, but its group definitions are plain
    literals. Reading them here keeps that file the single source of truth.
    """
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(found)
    if missing:
        raise ValueError(f"{path} does not define {sorted(missing)} as literals.")
    return found


_CONSTANTS = _module_constants(ROOT / "src" / "proposed_model.py", ("SEMANTIC_GROUPS", "GROUP_SHORT_NAMES"))
SEMANTIC_GROUPS = _CONSTANTS["SEMANTIC_GROUPS"]
GROUP_SHORT_NAMES = _CONSTANTS["GROUP_SHORT_NAMES"]
ARCHITECTURE = "EduGuard SG-FusionNet"


def encoded_feature_owners(schema):
    """Return the raw feature that produced each encoded column (same rule as src/proposed_model.py)."""
    owners = []
    for name in schema["encoded_features"]:
        kind, _, rest = name.partition("__")
        if kind == "numeric":
            owner = rest
        elif kind == "nominal":
            matches = [raw for raw in schema["nominal_features"] if rest.startswith(raw + "_")]
            if len(matches) != 1:
                raise ValueError(f"Cannot map encoded column {name!r} to one raw feature.")
            owner = matches[0]
        else:
            raise ValueError(f"Unexpected encoded column {name!r}.")
        if owner not in schema["raw_features"]:
            raise ValueError(f"Encoded column {name!r} has no raw source.")
        owners.append(owner)
    return owners


def owner_matrix(owners, raw_features):
    """0/1 matrix that sums encoded-column SHAP values into raw-feature values."""
    index = {name: position for position, name in enumerate(raw_features)}
    matrix = np.zeros((len(owners), len(raw_features)))
    for column, owner in enumerate(owners):
        matrix[column, index[owner]] = 1.0
    return matrix


def aggregate_to_raw(values, owners, raw_features):
    """[rows, encoded, classes] -> [rows, raw_features, classes]."""
    return np.einsum("nec,er->nrc", values, owner_matrix(owners, raw_features))


# ============================================================ checkpoint reader
_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.name, self.dtype = name, np.dtype(_STORAGE_DTYPES[name])


class _Storage:
    def __init__(self, key, array):
        self.key, self.array = key, array


class _TensorRef:
    """A tensor as stored: values plus the storage it came from (shared weights share storage)."""

    def __init__(self, array, storage_key, offset):
        self.array, self.storage_key, self.offset = array, storage_key, offset


def _rebuild_tensor(storage, storage_offset, size, stride, requires_grad=False, backward_hooks=None,
                    metadata=None):
    source = storage.array
    itemsize = source.dtype.itemsize
    if len(size):
        last = storage_offset + sum((extent - 1) * step for extent, step in zip(size, stride))
        if last >= len(source):
            raise pickle.UnpicklingError("A tensor reaches past the end of its storage.")
    view = np.lib.stride_tricks.as_strided(
        source[storage_offset:], shape=tuple(size), strides=tuple(step * itemsize for step in stride))
    return _TensorRef(np.array(view, copy=True), storage.key, storage_offset)


class _CheckpointUnpickler(pickle.Unpickler):
    """Reads torch.save() files. Only the few globals a weights-only checkpoint needs are allowed."""

    def __init__(self, handle, archive, prefix):
        super().__init__(handle)
        self.archive, self.prefix, self.storages = archive, prefix, {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor
        if module == "torch" and name in _STORAGE_DTYPES:
            return _StorageType(name)
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a weights-only checkpoint.")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"Unexpected persistent id {pid!r}.")
        _, storage_type, key, _location, numel = pid
        if not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError("Unknown storage type.")
        if key not in self.storages:
            array = np.frombuffer(self.archive.read(f"{self.prefix}/data/{key}"), dtype=storage_type.dtype)
            if array.size != numel:
                raise pickle.UnpicklingError(f"Storage {key} holds {array.size} values, expected {numel}.")
            self.storages[key] = _Storage(key, array)
        return self.storages[key]


def _plain_checkpoint(value, storage_of, path=""):
    """Replace _TensorRef objects with arrays and remember which storage each tensor used."""
    if isinstance(value, _TensorRef):
        storage_of[path] = (value.storage_key, value.offset)
        return value.array
    if isinstance(value, dict):
        kind = OrderedDict if isinstance(value, OrderedDict) else dict
        return kind((key, _plain_checkpoint(item, storage_of, key if path == "state_dict" else f"{path}.{key}"))
                    for key, item in value.items())
    if isinstance(value, list):
        return [_plain_checkpoint(item, storage_of, path) for item in value]
    if isinstance(value, tuple):
        return tuple(_plain_checkpoint(item, storage_of, path) for item in value)
    return value


def read_checkpoint(path):
    """Load a torch.save() checkpoint without PyTorch.

    Returns (checkpoint, storage_of): tensors become NumPy arrays; storage_of maps each
    state_dict key to (storage, offset) so weights shared between modules can be recognised.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        pickles = [name for name in names if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise ValueError(f"{path} is not a PyTorch zip checkpoint.")
        prefix = pickles[0][: -len("/data.pkl")]
        if f"{prefix}/byteorder" in names and archive.read(f"{prefix}/byteorder").strip() != b"little":
            raise ValueError(f"{path} was saved with big-endian byte order.")
        unpickler = _CheckpointUnpickler(io.BytesIO(archive.read(pickles[0])), archive, prefix)
        loaded = unpickler.load()
    storage_of = {}
    checkpoint = {}
    for key, value in loaded.items():
        checkpoint[key] = _plain_checkpoint(value, storage_of, "state_dict" if key == "state_dict" else key)
    return checkpoint, storage_of


# ============================================================== preprocessor
class _FittedStandIn:
    """Holds the fitted attributes of a scikit-learn object; it has none of its methods."""


class _RemainderColumns(list):
    """Stand-in for scikit-learn's _RemainderColsList (a list with a few attributes)."""


def _preprocessor_unpickler_class():
    from joblib.numpy_pickle import NumpyUnpickler

    allowed = {
        ("builtins", "slice"): slice,
        ("numpy", "dtype"): np.dtype,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "float64"): np.float64,
        ("numpy", "int64"): np.int64,
    }
    scalar_modules = ("numpy._core.multiarray", "numpy.core.multiarray")
    stand_ins = {}

    class PreprocessorUnpickler(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return allowed[(module, name)]
            if module in scalar_modules and name in ("scalar", "_reconstruct"):
                return super().find_class(module, name)
            if (module, name) == ("joblib.numpy_pickle", "NumpyArrayWrapper"):
                return super().find_class(module, name)
            if module.startswith("sklearn."):
                if (module, name) not in stand_ins:
                    base = _RemainderColumns if name == "_RemainderColsList" else _FittedStandIn
                    stand_ins[(module, name)] = type(name, (base,), {"__module__": module})
                return stand_ins[(module, name)]
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in the preprocessor file.")

    return PreprocessorUnpickler


class NumpyPreprocessor:
    """The fitted ColumnTransformer of preprocessor.pkl, applied without scikit-learn.

    numeric  StandardScaler: (x - mean_) / scale_ in float64, the same two operations as
             StandardScaler.transform, so the output bytes are identical
    nominal  OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10): one column
             per frequent code in categories_ order, then one "infrequent" column when the field
             has rare codes; rare and unseen codes both go to that column
    """

    def __init__(self, fitted):
        if type(fitted).__name__ != "ColumnTransformer":
            raise ValueError("preprocessor.pkl does not hold a ColumnTransformer.")
        steps = {name: (estimator, list(columns)) for name, estimator, columns in fitted.transformers_
                 if name != "remainder"}
        if set(steps) != {"numeric", "nominal"} or fitted.sparse_output_:
            raise ValueError("Unexpected ColumnTransformer layout in preprocessor.pkl.")
        remainder = [entry for entry in fitted.transformers_ if entry[0] == "remainder"]
        if remainder and (remainder[0][1] != "drop" or len(remainder[0][2])):
            raise ValueError("preprocessor.pkl passes extra columns through; this reader does not.")
        scaler, numeric = steps["numeric"]
        encoder, nominal = steps["nominal"]
        if type(scaler).__name__ != "StandardScaler" or not (scaler.with_mean and scaler.with_std):
            raise ValueError("The numeric step is not a centring and scaling StandardScaler.")
        if (type(encoder).__name__ != "OneHotEncoder" or encoder.drop is not None
                or encoder.handle_unknown != "infrequent_if_exist" or encoder.sparse_output):
            raise ValueError("The nominal step is not the expected OneHotEncoder.")
        self.feature_names_in_ = np.asarray(fitted.feature_names_in_, dtype=object)
        self.numeric_columns, self.nominal_columns = numeric, nominal
        self.mean = np.asarray(scaler.mean_, dtype=np.float64)
        self.scale = np.asarray(scaler.scale_, dtype=np.float64)
        self.columns, self.width = [], []
        infrequent_categories = []
        for categories, rare_index, width in zip(encoder.categories_, encoder._infrequent_indices,
                                                 encoder._n_features_outs):
            rare = set() if rare_index is None else {int(i) for i in rare_index}
            frequent = [int(code) for i, code in enumerate(categories) if i not in rare]
            mapping = {code: position for position, code in enumerate(frequent)}
            fallback = len(frequent) if rare else None          # rare and unseen codes
            for i in rare:
                mapping[int(categories[i])] = fallback
            if len(frequent) + bool(rare) != width:
                raise ValueError("One-hot widths in preprocessor.pkl do not add up.")
            self.columns.append((mapping, fallback))
            self.width.append(width)
            infrequent_categories.append(None if rare_index is None else np.asarray(categories)[rare_index])
        self.n_features_out = len(numeric) + sum(self.width)
        if fitted.output_indices_["nominal"].stop != self.n_features_out:
            raise ValueError("Encoded width in preprocessor.pkl does not match its transformers.")
        self.named_transformers_ = {
            "numeric": SimpleNamespace(feature_names_in_=np.asarray(numeric, dtype=object),
                                       mean_=self.mean, scale_=self.scale),
            "nominal": SimpleNamespace(feature_names_in_=np.asarray(nominal, dtype=object),
                                       categories_=list(encoder.categories_),
                                       infrequent_categories_=infrequent_categories),
        }

    def transform(self, frame):
        missing = [name for name in self.feature_names_in_ if name not in frame.columns]
        if missing:
            raise ValueError(f"columns are missing: {set(missing)}")
        numeric = frame[self.numeric_columns].to_numpy(dtype=np.float64, copy=True)
        numeric -= self.mean
        numeric /= self.scale
        blocks = [numeric]
        for name, (mapping, fallback), width in zip(self.nominal_columns, self.columns, self.width):
            block = np.zeros((len(frame), width), dtype=np.float64)
            for row, value in enumerate(frame[name].to_numpy()):
                column = mapping.get(int(value), fallback)
                if column is not None:
                    block[row, column] = 1.0
            blocks.append(block)
        return np.hstack(blocks)


def load_preprocessor(path):
    """Read preprocessor.pkl (a joblib file, zlib-compressed) without scikit-learn."""
    raw = Path(path).read_bytes()
    if raw[:1] == b"x":                     # joblib's zlib container is a plain zlib stream
        raw = zlib.decompress(raw)
    unpickler = _preprocessor_unpickler_class()(str(path), io.BytesIO(raw), True)
    return NumpyPreprocessor(unpickler.load())


# ================================================================== autodiff
def _fit_erfc(degree=12, nodes=200, t_min=1.0 / 6.0):
    """Chebyshev fit of log(erfc(z) / t) + z^2 with t = 1 / (1 + z / 2), for 0 <= z <= 10.

    This is the form of the classic Numerical Recipes erfc approximation, refitted here from
    Python's math.erfc: the error of erf is below 2e-10, far under float32 resolution (6e-8).
    GELU needs erf and NumPy has none; the fit is computed once when the module is imported.
    """
    u = np.cos(np.pi * (np.arange(nodes) + 0.5) / nodes)
    t = t_min + (1.0 - t_min) * (u + 1.0) / 2.0
    z = 2.0 / t - 2.0
    target = np.array([math.log(math.erfc(value)) for value in z]) + z * z - np.log(t)
    coefficients = np.polynomial.chebyshev.chebfit(u, target, degree)
    return np.polynomial.chebyshev.cheb2poly(coefficients)[::-1].copy(), t_min   # Horner order


_ERFC_POLY, _ERFC_T_MIN = _fit_erfc()


def _erfc_nonnegative(a):
    """erfc(a) for a >= 0 in float64 (absolute error < 2e-10; beyond 10 it is below 1e-44)."""
    a = np.minimum(a, 10.0)
    t = 1.0 / (1.0 + 0.5 * a)
    u = (t - _ERFC_T_MIN) * (2.0 / (1.0 - _ERFC_T_MIN)) - 1.0
    series = np.full_like(u, _ERFC_POLY[0])
    for coefficient in _ERFC_POLY[1:]:                                 # Horner, in place
        series *= u
        series += coefficient
    series -= a * a
    return t * np.exp(series, out=series)


def _erf(x):
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * (1.0 - _erfc_nonnegative(np.abs(x)))


def _gelu_parts(x):
    """Exact GELU x * Phi(x) (PyTorch's default, not the tanh form) and its derivative."""
    x64 = x.astype(np.float64)
    tail = 0.5 * _erfc_nonnegative(np.abs(x64) / math.sqrt(2.0))      # P(N > |x|)
    cdf = np.where(x64 >= 0, 1.0 - tail, tail)
    pdf = np.exp(-0.5 * x64 * x64) / math.sqrt(2.0 * math.pi)
    return (x64 * cdf).astype(x.dtype), (cdf + x64 * pdf).astype(x.dtype)


def _sigmoid(x):
    return (0.5 * (1.0 + np.tanh(0.5 * x))).astype(x.dtype)


def _softmax(x, axis):
    shifted = np.exp(x - x.max(axis=axis, keepdims=True))
    return shifted / shifted.sum(axis=axis, keepdims=True)


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, extent in enumerate(shape):
        if extent == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _sparsemax_parts(scores):
    """Forward pass of src/baselines/tabnet.py:sparsemax plus what its backward pass needs."""
    winner = scores.argmax(axis=1)
    centered = scores - scores.max(axis=1, keepdims=True)
    order = np.argsort(-centered, axis=1, kind="stable")
    sorted_scores = np.take_along_axis(centered, order, axis=1)
    ranks = np.arange(1, centered.shape[1] + 1, dtype=scores.dtype)
    cumulative = sorted_scores.cumsum(axis=1) - 1
    support = (ranks * sorted_scores > cumulative).sum(axis=1, keepdims=True)
    threshold = np.take_along_axis(cumulative, support - 1, axis=1) / support.astype(scores.dtype)
    shifted = centered - threshold
    top = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(top, order, np.arange(centered.shape[1])[None, :] < support, axis=1)
    return np.maximum(shifted, 0), (shifted >= 0, top, support, winner)


class Eager:
    """Plain NumPy evaluation of the network operations (no gradient bookkeeping)."""

    @staticmethod
    def value(x):
        return x

    def linear(self, x, weight, bias=None):
        y = _matmul_last(x, weight.T)
        return y if bias is None else y + bias

    def affine(self, x, scale, shift):
        return x * scale + shift

    def batch_norm(self, x, state, prefix, eps=1e-5, channel_axis=1):
        scale = (state[f"{prefix}.weight"] / np.sqrt(state[f"{prefix}.running_var"] + F32(eps))).astype(F32)
        shift = (state[f"{prefix}.bias"] - state[f"{prefix}.running_mean"] * scale).astype(F32)
        shape = [1] * np.ndim(self.value(x))
        shape[channel_axis] = -1
        return self.affine(x, scale.reshape(shape), shift.reshape(shape))

    def relu(self, x):
        return np.maximum(x, 0)

    def gelu(self, x):
        return _gelu_parts(x)[0]

    def sigmoid(self, x):
        return _sigmoid(x)

    def softmax(self, x, axis=-1):
        return _softmax(x, axis)

    def layer_norm(self, x, weight, bias, eps=1e-5):
        centered = x - x.mean(axis=-1, keepdims=True)
        rstd = 1.0 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + F32(eps))
        return centered * rstd * weight + bias

    def add(self, a, b):
        return a + b

    def mul(self, a, b):
        return a * b

    def div_const(self, x, c):
        return x / F32(c)

    def ratio(self, a, b):
        """a / max(b, 1), used by the study-progress step."""
        return a / np.maximum(b, F32(1))

    def matmul(self, a, b):
        return a @ b

    def reshape(self, x, shape):
        return x.reshape(shape)

    def transpose(self, x, axes):
        return x.transpose(axes)

    def getitem(self, x, key):
        return x[key]

    def concat(self, items, axis):
        return np.concatenate(items, axis=axis)

    def stack(self, items, axis):
        return np.stack(items, axis=axis)

    def prepend_token(self, tokens, token):
        batch = tokens.shape[0]
        return np.concatenate([np.broadcast_to(token, (batch, 1, token.shape[-1])), tokens], axis=1)

    def mean(self, x, axis):
        return x.mean(axis=axis)

    def amax(self, x, axis):
        return x.max(axis=axis)

    def conv1d(self, x, weight, bias):
        """Conv1d (stride 1, zero padding kernel // 2) on channels-last input [N, L, C] -> [N, L, O]."""
        return _matmul_last(_im2col(x, weight.shape[2]), weight.reshape(weight.shape[0], -1).T) + bias

    def max_pool2(self, x):
        """MaxPool1d(2) on [N, L, C]; an odd last position is dropped, as in PyTorch."""
        half = x.shape[1] // 2
        return x[:, :2 * half].reshape(x.shape[0], half, 2, x.shape[2]).max(axis=2)

    def glu(self, x):
        half = x.shape[1] // 2
        return x[:, :half] * _sigmoid(x[:, half:])

    def sparsemax(self, x):
        return _sparsemax_parts(x)[0]


def _matmul_last(x, matrix):
    """x[..., k] @ matrix[k, m] as one 2-D product (NumPy loops over leading axes otherwise)."""
    if x.ndim == 2:
        return x @ matrix
    return (x.reshape(-1, x.shape[-1]) @ matrix).reshape(*x.shape[:-1], matrix.shape[1])


def _im2col(x, kernel):
    """[N, L, C] with zero padding (kernel // 2) -> [N, L, C * kernel], matching PyTorch's [O, C, K] weights."""
    pad = kernel // 2
    padded = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    length = x.shape[1]
    cols = np.stack([padded[:, k:k + length] for k in range(kernel)], axis=-1)      # [N, L, C, K]
    return cols.reshape(x.shape[0], length, -1)


class Var:
    """A value recorded on a Tape. Weights and other constants stay plain arrays."""

    __slots__ = ("value", "edges", "grad")

    def __init__(self, value, edges):
        self.value, self.edges, self.grad = value, edges, None

    @property
    def shape(self):
        return self.value.shape


class Tape(Eager):
    """Reverse-mode autodiff over the operations above, enough for d P(class) / d input."""

    def __init__(self):
        self.nodes = []

    @staticmethod
    def value(x):
        return x.value if isinstance(x, Var) else x

    def _record(self, value, *edges):
        node = Var(value, [(parent, rule) for parent, rule in edges if isinstance(parent, Var)])
        self.nodes.append(node)
        return node

    def watch(self, array):
        return self._record(array)

    def backward(self, output, seed):
        for node in self.nodes:
            node.grad = None
        output.grad = seed
        for node in reversed(self.nodes):
            if node.grad is None:
                continue
            for parent, rule in node.edges:
                grad = rule(node.grad)
                parent.grad = grad if parent.grad is None else parent.grad + grad

    # ------------------------------------------------------------ operations
    def linear(self, x, weight, bias=None):
        return self._record(Eager.linear(self, x.value, weight, bias), (x, lambda g: _matmul_last(g, weight)))

    def affine(self, x, scale, shift):
        xv = self.value(x)
        return self._record(xv * scale + shift, (x, lambda g: _unbroadcast(g * scale, xv.shape)))

    def relu(self, x):
        mask = x.value > 0
        return self._record(np.maximum(x.value, 0), (x, lambda g: g * mask))

    def gelu(self, x):
        out, slope = _gelu_parts(x.value)
        return self._record(out, (x, lambda g: g * slope))

    def sigmoid(self, x):
        out = _sigmoid(x.value)
        return self._record(out, (x, lambda g: g * out * (1 - out)))

    def softmax(self, x, axis=-1):
        out = _softmax(x.value, axis)
        return self._record(out, (x, lambda g: out * (g - (g * out).sum(axis=axis, keepdims=True))))

    def layer_norm(self, x, weight, bias, eps=1e-5):
        centered = x.value - x.value.mean(axis=-1, keepdims=True)
        rstd = 1.0 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + F32(eps))
        normed = centered * rstd

        def rule(g):
            gn = g * weight
            return rstd * (gn - gn.mean(axis=-1, keepdims=True)
                           - normed * (gn * normed).mean(axis=-1, keepdims=True))

        return self._record(normed * weight + bias, (x, rule))

    def add(self, a, b):
        av, bv = self.value(a), self.value(b)
        return self._record(av + bv, (a, lambda g: _unbroadcast(g, av.shape)),
                            (b, lambda g: _unbroadcast(g, bv.shape)))

    def mul(self, a, b):
        av, bv = self.value(a), self.value(b)
        return self._record(av * bv, (a, lambda g: _unbroadcast(g * bv, av.shape)),
                            (b, lambda g: _unbroadcast(g * av, bv.shape)))

    def div_const(self, x, c):
        c = F32(c)
        return self._record(x.value / c, (x, lambda g: g / c))

    def ratio(self, a, b):
        av, bv = self.value(a), np.maximum(self.value(b), F32(1))
        inside = self.value(b) >= 1                                # clamp passes no gradient below 1
        return self._record(av / bv, (a, lambda g: g / bv), (b, lambda g: -g * inside * av / (bv * bv)))

    def matmul(self, a, b):
        av, bv = self.value(a), self.value(b)
        return self._record(av @ bv, (a, lambda g: g @ np.swapaxes(bv, -1, -2)),
                            (b, lambda g: np.swapaxes(av, -1, -2) @ g))

    def reshape(self, x, shape):
        original = x.value.shape
        return self._record(x.value.reshape(shape), (x, lambda g: g.reshape(original)))

    def transpose(self, x, axes):
        inverse = np.argsort(axes)
        return self._record(x.value.transpose(axes), (x, lambda g: g.transpose(inverse)))

    def getitem(self, x, key):
        """x[key]; every key used here (ints, slices, distinct column lists) picks each element once."""
        shape, dtype = x.value.shape, x.value.dtype

        def rule(g):
            grad = np.zeros(shape, dtype=dtype)
            grad[key] = g
            return grad

        return self._record(x.value[key], (x, rule))

    def concat(self, items, axis):
        values = [self.value(item) for item in items]
        bounds = np.cumsum([0] + [value.shape[axis] for value in values])
        edges = []
        for item, start, stop in zip(items, bounds[:-1], bounds[1:]):
            index = [slice(None)] * values[0].ndim
            index[axis] = slice(start, stop)
            edges.append((item, lambda g, index=tuple(index): g[index]))
        return self._record(np.concatenate(values, axis=axis), *edges)

    def stack(self, items, axis):
        values = [self.value(item) for item in items]
        return self._record(np.stack(values, axis=axis),
                            *[(item, lambda g, i=i: np.take(g, i, axis=axis)) for i, item in enumerate(items)])

    def prepend_token(self, tokens, token):
        return self._record(Eager.prepend_token(self, tokens.value, token), (tokens, lambda g: g[:, 1:]))

    def mean(self, x, axis):
        shape = x.value.shape
        return self._record(x.value.mean(axis=axis),
                            (x, lambda g: np.broadcast_to(np.expand_dims(g, axis), shape) / F32(shape[axis])))

    def amax(self, x, axis):
        out = x.value.max(axis=axis)
        winners = x.value == np.expand_dims(out, axis)            # ties share the gradient, as in PyTorch
        share = winners / winners.sum(axis=axis, keepdims=True).astype(x.value.dtype)
        return self._record(out, (x, lambda g: np.expand_dims(g, axis) * share))

    def conv1d(self, x, weight, bias):
        n, length, channels = x.value.shape
        kernel, pad = weight.shape[2], weight.shape[2] // 2
        matrix = weight.reshape(weight.shape[0], -1)

        def rule(g):
            cols = _matmul_last(g, matrix).reshape(n, length, channels, kernel)
            padded = np.zeros((n, length + 2 * pad, channels), dtype=g.dtype)
            for k in range(kernel):
                padded[:, k:k + length] += cols[..., k]
            return padded[:, pad:pad + length]

        return self._record(Eager.conv1d(self, x.value, weight, bias), (x, rule))

    def max_pool2(self, x):
        n, length, channels = x.value.shape
        half = length // 2
        pairs = x.value[:, :2 * half].reshape(n, half, 2, channels)
        first = pairs[:, :, 0] >= pairs[:, :, 1]                 # the first of two equal values wins

        def rule(g):
            grad = np.zeros((n, length, channels), dtype=g.dtype)
            grad[:, :2 * half] = np.stack([g * first, g * ~first], axis=2).reshape(n, 2 * half, channels)
            return grad

        return self._record(pairs.max(axis=2), (x, rule))

    def glu(self, x):
        half = x.value.shape[1] // 2
        first, gate = x.value[:, :half], _sigmoid(x.value[:, half:])
        return self._record(first * gate, (x, lambda g: np.concatenate(
            [g * gate, g * first * gate * (1 - gate)], axis=1)))

    def sparsemax(self, x):
        out, (passes, top, support, winner) = _sparsemax_parts(x.value)
        count = support.astype(x.value.dtype)

        def rule(g):
            through = g * passes
            centered = through - top * (through.sum(axis=1, keepdims=True) / count)
            grad = centered.copy()
            np.put_along_axis(grad, winner[:, None],
                              np.take_along_axis(grad, winner[:, None], axis=1)
                              - centered.sum(axis=1, keepdims=True), axis=1)
            return grad

        return self._record(out, (x, rule))


EAGER = Eager()


# ================================================================= networks
class _Network:
    """Shared loading code: strict key and shape check, like torch's load_state_dict(strict=True)."""

    def expected_state(self):
        raise NotImplementedError

    shared = ()       # groups of state_dict keys that are one shared parameter

    def load_state_dict(self, state, strict=True, storage_of=None):
        expected = self.expected_state()
        if strict:
            missing = sorted(set(expected) - set(state))
            unexpected = sorted(set(state) - set(expected))
            if missing or unexpected:
                raise ValueError(f"State dict mismatch. Missing: {missing[:4]}; unexpected: {unexpected[:4]}.")
        for key, shape in expected.items():
            if tuple(np.shape(state[key])) != tuple(shape):
                raise ValueError(f"{key}: shape {np.shape(state[key])} in the file, {shape} in the model.")
        for group in self.shared:
            first = state[group[0]]
            for key in group[1:]:
                same_storage = storage_of is None or storage_of.get(key) == storage_of.get(group[0])
                if not (same_storage and np.array_equal(state[key], first)):
                    raise ValueError(f"{key} should be the same tensor as {group[0]}.")
        self.state = {key: np.asarray(value, dtype=F32) if np.asarray(value).dtype.kind == "f"
                      else np.asarray(value) for key, value in state.items()}
        return self

    def eval(self):
        return self

    def parameter_count(self):
        """Trainable parameters, counting each shared tensor once (as torch's parameters() does)."""
        aliases = {key for group in self.shared for key in group[1:]}
        return int(sum(int(np.prod(shape)) for key, shape in self.expected_state().items()
                       if key not in aliases and not key.endswith(("running_mean", "running_var",
                                                                    "num_batches_tracked"))))

    def probabilities(self, x):
        return _softmax(self.logits(np.ascontiguousarray(x, dtype=F32), EAGER), axis=1)


def _bn_keys(prefix, width):
    return {f"{prefix}.weight": (width,), f"{prefix}.bias": (width,), f"{prefix}.running_mean": (width,),
            f"{prefix}.running_var": (width,), f"{prefix}.num_batches_tracked": ()}


def _linear_keys(prefix, inputs, outputs, bias=True):
    keys = {f"{prefix}.weight": (outputs, inputs)}
    if bias:
        keys[f"{prefix}.bias"] = (outputs,)
    return keys


def _ln_keys(prefix, width):
    return {f"{prefix}.weight": (width,), f"{prefix}.bias": (width,)}


class SGFusionNet(_Network):
    """src/proposed_model.py:SGFusionNet in evaluation mode (all ablation switches supported)."""

    def __init__(self, config):
        self.config = config
        self.groups = [np.asarray(group, dtype=np.int64) for group in config["groups"]]
        self.dim, self.heads, self.layers = config["token_dim"], config["heads"], config["layers"]
        self.use_attention, self.use_dense = config["use_attention"], config["use_dense_branch"]
        self.progress = config.get("progress")
        if self.progress:
            p = self.progress
            spread = np.asarray(p["spread"])
            self.progress_constants = [np.asarray(v, dtype=F32) for v in (
                p["scale"], p["mean"], 1.0 / spread, -np.asarray(p["center"]) / spread)]

    def with_progress(self, ops, x):
        """src/proposed_model.py:StudyProgress: append ten ratios and differences to the columns."""
        p = self.progress
        scale, mean, gain, shift = self.progress_constants
        real = ops.affine(ops.getitem(x, (slice(None), np.asarray(p["columns"]))), scale, mean)
        field = [ops.getitem(real, (slice(None), i)) for i in range(len(p["columns"]))]
        values = [ops.ratio(field[a], field[b]) if kind == "ratio"
                  else ops.add(field[a], ops.affine(field[b], F32(-1), F32(0)))
                  for kind, a, b in zip(p["kinds"], p["left"], p["right"])]
        return ops.concat([x, ops.affine(ops.stack(values, axis=1), gain, shift)], axis=1)

    def expected_state(self):
        d, c = self.dim, self.config
        width = c["input_dim"] + (len(self.progress["names"]) if self.progress else 0)
        keys = {}
        if self.use_attention:
            keys["cls_token"] = (1, 1, d)
        else:
            keys.update(_linear_keys("static_mixer", len(self.groups) * d, d))
        for i, group in enumerate(self.groups):
            keys.update(_linear_keys(f"tokenizer.projections.{i}", len(group), d))
        for b in range(self.layers):
            if self.use_attention:
                keys.update(_ln_keys(f"blocks.{b}.attention_norm", d))
                keys.update(_linear_keys(f"blocks.{b}.attention.qkv", d, 3 * d))
                keys.update(_linear_keys(f"blocks.{b}.attention.out", d, d))
            keys.update(_ln_keys(f"blocks.{b}.ffn_norm", d))
            keys.update(_linear_keys(f"blocks.{b}.ffn.0", d, c["ffn_multiplier"] * d))
            keys.update(_linear_keys(f"blocks.{b}.ffn.3", c["ffn_multiplier"] * d, d))
        keys.update(_ln_keys("token_norm", d))
        if self.use_dense:
            w = c["dense_width"]
            keys.update(_linear_keys("dense_branch.stem", width, w))
            keys.update(_ln_keys("dense_branch.block.0", w))
            keys.update(_linear_keys("dense_branch.block.1", w, 2 * w))
            keys.update(_linear_keys("dense_branch.block.4", 2 * w, w))
            keys.update(_ln_keys("dense_branch.project.0", w))
            keys.update(_linear_keys("dense_branch.project.1", w, d))
            keys.update(_linear_keys("fusion.gate", 2 * d, d))
        keys.update(_ln_keys("head.0", d))
        keys.update(_linear_keys("head.1", d, d))
        keys.update(_linear_keys("head.4", d, c["outputs"]))
        return keys

    def _ln(self, ops, x, prefix):
        return ops.layer_norm(x, self.state[f"{prefix}.weight"], self.state[f"{prefix}.bias"])

    def _lin(self, ops, x, prefix):
        return ops.linear(x, self.state[f"{prefix}.weight"], self.state.get(f"{prefix}.bias"))

    def logits(self, x, ops, details=None):
        s = self.state
        batch = ops.value(x).shape[0]
        if self.progress:
            x = self.with_progress(ops, x)                                                # [B, 139]
        tokens = ops.stack([self._lin(ops, ops.getitem(x, (slice(None), group)), f"tokenizer.projections.{i}")
                            for i, group in enumerate(self.groups)], axis=1)               # [B, G, d]
        if self.use_attention:
            tokens = ops.prepend_token(tokens, s["cls_token"])                            # [B, G + 1, d]
        length, head_dim = ops.value(tokens).shape[1], self.dim // self.heads
        scale = F32(head_dim ** -0.5)
        for b in range(self.layers):
            if self.use_attention:
                normed = self._ln(ops, tokens, f"blocks.{b}.attention_norm")
                qkv = ops.reshape(self._lin(ops, normed, f"blocks.{b}.attention.qkv"),
                                  (batch, length, 3, self.heads, head_dim))
                qkv = ops.transpose(qkv, (2, 0, 3, 1, 4))                                 # [3, B, H, L, hd]
                query, key, value = (ops.getitem(qkv, i) for i in range(3))
                scores = ops.affine(ops.matmul(query, ops.transpose(key, (0, 1, 3, 2))), scale, F32(0))
                weights = ops.softmax(scores, axis=-1)                                    # [B, H, L, L]
                if details is not None:
                    details["attention"].append(ops.value(weights))
                mixed = ops.reshape(ops.transpose(ops.matmul(weights, value), (0, 2, 1, 3)),
                                    (batch, length, self.dim))
                tokens = ops.add(tokens, self._lin(ops, mixed, f"blocks.{b}.attention.out"))
            hidden = ops.gelu(self._lin(ops, self._ln(ops, tokens, f"blocks.{b}.ffn_norm"), f"blocks.{b}.ffn.0"))
            tokens = ops.add(tokens, self._lin(ops, hidden, f"blocks.{b}.ffn.3"))
        tokens = self._ln(ops, tokens, "token_norm")
        if self.use_attention:
            group_view = ops.getitem(tokens, (slice(None), 0))                            # CLS readout
        else:
            group_view = self._lin(ops, ops.reshape(tokens, (batch, -1)), "static_mixer")
        if self.use_dense:
            hidden = self._lin(ops, x, "dense_branch.stem")
            inner = ops.gelu(self._lin(ops, self._ln(ops, hidden, "dense_branch.block.0"), "dense_branch.block.1"))
            hidden = ops.add(hidden, self._lin(ops, inner, "dense_branch.block.4"))
            dense_view = self._lin(ops, self._ln(ops, hidden, "dense_branch.project.0"), "dense_branch.project.1")
            gate = ops.sigmoid(self._lin(ops, ops.concat([group_view, dense_view], axis=1), "fusion.gate"))
            if details is not None:
                details["gate"] = ops.value(gate)
            fused = ops.add(ops.mul(gate, group_view), ops.mul(ops.affine(gate, F32(-1), F32(1)), dense_view))
        else:
            fused = group_view
        hidden = ops.gelu(self._lin(ops, self._ln(ops, fused, "head.0"), "head.1"))
        return self._lin(ops, hidden, "head.4")

    def details(self, x):
        details = {"attention": [], "gate": None}
        self.logits(np.ascontiguousarray(x, dtype=F32), EAGER, details)
        return details


class MLP(_Network):
    widths = (256, 128, 64)

    def __init__(self, input_dim, outputs):
        self.input_dim, self.outputs = input_dim, outputs

    def expected_state(self):
        keys, width_in = {}, self.input_dim
        for i, width in enumerate(self.widths):
            keys.update(_linear_keys(str(4 * i), width_in, width))
            keys.update(_bn_keys(str(4 * i + 1), width))
            width_in = width
        keys.update(_linear_keys(str(4 * len(self.widths)), width_in, self.outputs))
        return keys

    def logits(self, x, ops):
        s = self.state
        for i in range(len(self.widths)):
            x = ops.linear(x, s[f"{4 * i}.weight"], s[f"{4 * i}.bias"])
            x = ops.relu(ops.batch_norm(x, s, str(4 * i + 1)))
        last = 4 * len(self.widths)
        return ops.linear(x, s[f"{last}.weight"], s[f"{last}.bias"])


class ResidualMLP(_Network):
    width, blocks = 128, 3

    def __init__(self, input_dim, outputs):
        self.input_dim, self.outputs = input_dim, outputs

    def expected_state(self):
        w = self.width
        keys = _linear_keys("0", self.input_dim, w)
        for b in range(1, self.blocks + 1):
            keys.update(_bn_keys(f"{b}.block.0", w))
            keys.update(_linear_keys(f"{b}.block.1", w, 2 * w))
            keys.update(_linear_keys(f"{b}.block.4", 2 * w, w))
        keys.update(_bn_keys(str(self.blocks + 1), w))
        keys.update(_linear_keys(str(self.blocks + 3), w, self.outputs))
        return keys

    def logits(self, x, ops):
        s = self.state
        x = ops.linear(x, s["0.weight"], s["0.bias"])
        for b in range(1, self.blocks + 1):
            inner = ops.relu(ops.linear(ops.batch_norm(x, s, f"{b}.block.0"),
                                        s[f"{b}.block.1.weight"], s[f"{b}.block.1.bias"]))
            x = ops.add(x, ops.linear(inner, s[f"{b}.block.4.weight"], s[f"{b}.block.4.bias"]))
        x = ops.relu(ops.batch_norm(x, s, str(self.blocks + 1)))
        last = self.blocks + 3
        return ops.linear(x, s[f"{last}.weight"], s[f"{last}.bias"])


class CNN1D(_Network):
    widths = (32, 64, 128)

    def __init__(self, input_dim, outputs):
        self.input_dim, self.outputs = input_dim, outputs

    def expected_state(self):
        keys, channels = {}, 1
        for i, width in enumerate(self.widths):
            keys[f"filters.{4 * i}.weight"] = (width, channels, 3)
            keys[f"filters.{4 * i}.bias"] = (width,)
            keys.update(_bn_keys(f"filters.{4 * i + 1}", width))
            channels = width
        keys.update(_linear_keys("head.0", 2 * channels, 64))
        keys.update(_linear_keys("head.3", 64, self.outputs))
        return keys

    def logits(self, x, ops):
        """Same arithmetic as PyTorch, kept channels-last ([N, L, C]) so every product is one 2-D matmul."""
        s = self.state
        x = ops.reshape(x, (ops.value(x).shape[0], -1, 1))                                # [N, 129, 1]
        for i in range(len(self.widths)):
            x = ops.conv1d(x, s[f"filters.{4 * i}.weight"], s[f"filters.{4 * i}.bias"])
            x = ops.max_pool2(ops.relu(ops.batch_norm(x, s, f"filters.{4 * i + 1}", channel_axis=-1)))
        pooled = ops.concat([ops.mean(x, axis=1), ops.amax(x, axis=1)], axis=1)          # [N, 2 * 128]
        hidden = ops.relu(ops.linear(pooled, s["head.0.weight"], s["head.0.bias"]))
        return ops.linear(hidden, s["head.3.weight"], s["head.3.bias"])


class TabNet(_Network):
    """src/baselines/tabnet.py:TabNet in evaluation mode (GhostBatchNorm uses its running statistics)."""

    n_d = n_a = 16
    steps, gamma = 3, 1.3

    def __init__(self, input_dim, outputs):
        self.input_dim, self.outputs = input_dim, outputs
        transformers = ["initial"] + [f"transformers.{k}" for k in range(self.steps)]
        self.shared = (tuple(f"{t}.first.linear.weight" for t in transformers),
                       tuple(f"{t}.rest.0.linear.weight" for t in transformers))

    def expected_state(self):
        width = self.n_d + self.n_a
        keys = _bn_keys("input_norm", self.input_dim)
        for t in ["initial"] + [f"transformers.{k}" for k in range(self.steps)]:
            keys[f"{t}.first.linear.weight"] = (2 * width, self.input_dim)
            keys.update(_bn_keys(f"{t}.first.norm.norm", 2 * width))
            for r in range(3):
                keys[f"{t}.rest.{r}.linear.weight"] = (2 * width, width)
                keys.update(_bn_keys(f"{t}.rest.{r}.norm.norm", 2 * width))
        for k in range(self.steps):
            keys[f"attention.{k}.0.weight"] = (self.input_dim, self.n_a)
            keys.update(_bn_keys(f"attention.{k}.1.norm", self.input_dim))
        keys["head.weight"] = (self.outputs, self.n_d)
        return keys

    def _glu_layer(self, ops, x, prefix):
        return ops.glu(ops.batch_norm(ops.linear(x, self.state[f"{prefix}.linear.weight"]), self.state,
                                      f"{prefix}.norm.norm"))

    def _transform(self, ops, x, prefix):
        values = self._glu_layer(ops, x, f"{prefix}.first")
        for r in range(3):
            values = ops.div_const(ops.add(values, self._glu_layer(ops, values, f"{prefix}.rest.{r}")),
                                   math.sqrt(2))
        return values

    def logits(self, x, ops):
        s = self.state
        features = ops.batch_norm(x, s, "input_norm")
        attention_state = ops.getitem(self._transform(ops, features, "initial"), (slice(None), slice(self.n_d, None)))
        prior = np.ones(ops.value(features).shape, dtype=F32)
        decision = None
        for k in range(self.steps):
            scores = ops.batch_norm(ops.linear(attention_state, s[f"attention.{k}.0.weight"]), s,
                                    f"attention.{k}.1.norm")
            mask = ops.sparsemax(ops.mul(scores, prior))
            prior = ops.mul(prior, ops.affine(mask, F32(-1), F32(self.gamma)))
            transformed = self._transform(ops, ops.mul(mask, features), f"transformers.{k}")
            step = ops.relu(ops.getitem(transformed, (slice(None), slice(None, self.n_d))))
            decision = step if decision is None else ops.add(decision, step)
            attention_state = ops.getitem(transformed, (slice(None), slice(self.n_d, None)))
        return ops.linear(decision, s["head.weight"])


BASELINES = {
    "mlp": ("MLP", "baseline_1_mlp_best.pt", MLP),
    "resmlp": ("Residual MLP", "baseline_2_resmlp_best.pt", ResidualMLP),
    "cnn1d": ("1D-CNN", "baseline_3_cnn1d_best.pt", CNN1D),
    "tabnet": ("TabNet", "baseline_4_tabnet_best.pt", TabNet),
}


def build_model(key, input_dim, outputs=3):
    return BASELINES[key][2](input_dim, outputs)


def load_proposed_checkpoint(path):
    """Rebuild a saved SG-FusionNet from its .pt file only (NumPy version of the PyTorch loader)."""
    data, storage_of = read_checkpoint(path)
    if data.get("config", {}).get("architecture") != ARCHITECTURE:
        raise ValueError(f"{path} is not an {ARCHITECTURE} checkpoint.")
    model = SGFusionNet(data["config"]).load_state_dict(data["state_dict"], strict=True, storage_of=storage_of)
    return model, data


def load_baseline_checkpoint(key, path):
    data, storage_of = read_checkpoint(path)
    model = build_model(key, data["input_dim"], len(data["classes"]))
    model.load_state_dict(data["state_dict"], strict=True, storage_of=storage_of)
    return model, data


# ============================================================ explanations
def attention_rollout(attention_maps):
    """Attention rollout (Abnar & Zuidema, 2020) on NumPy maps [B, H, T, T]: CLS relevance per group."""
    if not attention_maps:
        raise ValueError("This variant has no attention layers.")
    rollout = None
    for weights in attention_maps:
        averaged = weights.mean(axis=1)
        averaged = F32(0.5) * averaged + F32(0.5) * np.eye(averaged.shape[-1], dtype=averaged.dtype)
        averaged = averaged / averaged.sum(axis=-1, keepdims=True)
        rollout = averaged if rollout is None else averaged @ rollout
    relevance = rollout[:, 0, 1:]
    return relevance / relevance.sum(axis=-1, keepdims=True)


def expected_probabilities(model, background):
    """Mean predicted probability over the background: the SHAP base value."""
    return model.probabilities(background).mean(axis=0)


def expected_gradients(model, inputs, background, steps=16, max_points=8192):
    """Expected Gradients on a fixed alpha grid; the same algorithm as src/explainability.py.

    phi = E[(x - x') * grad P(class)(x' + a (x - x'))] over the background rows x' and the
    `steps` midpoints a of [0, 1]. Returns [rows, encoded_columns, classes].
    """
    base = np.ascontiguousarray(background, dtype=F32)
    rows, dim = base.shape
    alphas = (np.arange(steps, dtype=F32) + F32(0.5)) / F32(steps)
    per_chunk = max(1, max_points // rows)
    results = []
    for features in np.ascontiguousarray(inputs, dtype=F32):
        diff = features - base                                                  # [rows, dim]
        gradient_sum = None
        for start in range(0, steps, per_chunk):
            chunk = alphas[start:start + per_chunk]
            points = (base[None] + chunk[:, None, None] * diff[None]).reshape(-1, dim)
            tape = Tape()
            source = tape.watch(points)
            probabilities = tape.softmax(model.logits(source, tape), axis=1)
            grads = []
            for c in range(probabilities.value.shape[1] - 1):
                seed = np.zeros_like(probabilities.value)
                seed[:, c] = 1
                tape.backward(probabilities, seed)
                grads.append(source.grad.reshape(len(chunk), rows, dim).sum(axis=0))
            grads.append(-sum(grads))            # probabilities sum to 1, so their gradients sum to 0
            part = np.stack(grads, axis=-1)                                     # [rows, dim, classes]
            gradient_sum = part if gradient_sum is None else gradient_sum + part
        values = (diff[..., None] * gradient_sum / F32(steps)).mean(axis=0)     # [dim, classes]
        results.append(values.astype(np.float64))
    return np.stack(results)
