"""Shared numerical implementation. No filesystem writes or notebook globals."""
from dataclasses import asdict, dataclass
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler

METRICS = ['Accuracy', 'Balanced Accuracy', 'Malignant Recall', 'Malignant F1']

def development_split(seed=42):
    data = load_breast_cancer()
    development, test = train_test_split(np.arange(len(data.target)), test_size=.2,
                                       stratify=data.target, random_state=seed)
    return data, development, test

def inner_split(X, y, seed=42):
    return train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)

def outer_folds(X, y, seed=42):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))

def preprocessing(n_components=4):
    # Allow transformed values to extrapolate beyond [-pi, pi].
    return Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components)),
                     ('angle_scaler', MinMaxScaler(feature_range=(-np.pi, np.pi)))])

def make_circuit(n_layers=3, n_qubits=4):
    if n_layers < 1 or n_qubits < 2:
        raise ValueError('Positive layer count and at least two qubits required.')
    dev = qml.device('default.qubit', wires=n_qubits, shots=None)
    @qml.qnode(dev, interface='autograd', diff_method='backprop')
    def circuit(x, weights):
        if tuple(weights.shape) != (n_layers, n_qubits, 3):
            raise ValueError('Weights do not match the configured circuit.')
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))
    return circuit


def make_multi_observable_circuit(n_layers=3, n_qubits=4):
    """Use the PCA classifier's state preparation and measure Z on every wire."""
    if n_layers < 1 or n_qubits < 2:
        raise ValueError('Positive layer count and at least two qubits required.')
    device = qml.device('default.qubit', wires=n_qubits, shots=None)

    @qml.qnode(device, interface='autograd', diff_method='backprop')
    def circuit(x, weights):
        if tuple(weights.shape) != (n_layers, n_qubits, 3):
            raise ValueError('Weights do not match the configured circuit.')
        qml.AngleEmbedding(x, wires=range(n_qubits), rotation='Y')
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits))

    return circuit


def make_compact_pca_circuit(n_components, n_qubits=4):
    """Encode 4, 6 or 8 components in two four-qubit rotation/CNOT blocks."""
    if n_components not in (4, 6, 8) or n_qubits != 4:
        raise ValueError('Use 4, 6 or 8 components and four qubits.')
    device = qml.device('default.qubit', wires=n_qubits, shots=None)

    @qml.qnode(device, interface='autograd', diff_method='backprop')
    def circuit(x, weights):
        if len(x) != n_components or tuple(weights.shape) != (2, 4, 3):
            raise ValueError('Input or weight shape does not match the compact circuit.')
        for block in range(2):
            for wire in range(n_qubits):
                feature = block * n_qubits + wire
                if feature < n_components:
                    qml.RY(x[feature], wires=wire)
                qml.Rot(*weights[block, wire], wires=wire)
            for wire in range(n_qubits):
                qml.CNOT(wires=[wire, (wire + 1) % n_qubits])
        return qml.expval(qml.PauliZ(0))
    return circuit


def prepare_compact_cv_fold(X, y, train_indices, evaluation_indices, n_components,
                            split_seed=42, preprocessor=None):
    """Prepare one fold. Indices refer to the supplied development arrays."""
    if n_components not in (4, 6, 8):
        raise ValueError('Supported component counts: 4, 6, 8.')
    fit, val = train_test_split(train_indices, test_size=.2,
                               stratify=y[train_indices], random_state=split_seed)
    if preprocessor is None:
        preprocessor = preprocessing(n_components).fit(X[fit])
    return dict(X_train=preprocessor.transform(X[fit]), X_val=preprocessor.transform(X[val]),
                X_eval=preprocessor.transform(X[evaluation_indices]), y_train=y[fit],
                y_val=y[val], y_eval=y[evaluation_indices], fit_indices=fit,
                validation_indices=val, eval_indices=np.asarray(evaluation_indices),
                preprocessor=preprocessor)

def circuit_outputs(circuit, weights, X):
    return np.asarray([float(circuit(x, weights)) for x in X])

def classify(scores, threshold=0.):
    """Higher scores indicate malignant (class 0). Equality is malignant."""
    return np.where(np.asarray(scores) >= threshold, 0, 1)

def evaluate(y, predictions):
    return dict(zip(METRICS, [accuracy_score(y, predictions),
        balanced_accuracy_score(y, predictions), recall_score(y, predictions, pos_label=0),
        f1_score(y, predictions, pos_label=0, zero_division=0)]))

def select_quantum_threshold(y, scores, grid=None):
    grid = np.linspace(-1, 1, 201) if grid is None else np.asarray(grid)
    values = np.array([balanced_accuracy_score(y, classify(scores, t)) for t in grid])
    idx = int(np.argmax(values))  # Select the first grid maximum.
    return float(grid[idx]), float(values[idx])

def select_classical_threshold(y, scores):
    values = np.unique(scores)
    candidates = np.concatenate([[np.nextafter(values[0], -np.inf)],
        (values[:-1] + values[1:]) / 2, [np.nextafter(values[-1], np.inf)]])
    results = np.array([balanced_accuracy_score(y, classify(scores, t)) for t in candidates])
    tied = np.flatnonzero(np.isclose(results, results.max()))
    idx = min(tied, key=lambda i: abs(candidates[i]))
    return float(candidates[idx]), float(results[idx])

@dataclass(frozen=True)
class TrainingConfig:
    n_layers: int = 3
    n_qubits: int = 4
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = .03
    seed: int = 42

def train_pqc(X_train, y_train, X_val, y_val, config=TrainingConfig(), circuit=None):
    """Train all epochs and retain the first minimum-validation-MSE checkpoint.

    Initialization and minibatch permutations use the same random generator. This is checkpoint selection, not early stopping.
    """
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    if circuit is None:
        circuit = make_circuit(config.n_layers, config.n_qubits)
    rng = np.random.default_rng(config.seed)
    weights = pnp.array(rng.uniform(-.1, .1, (config.n_layers, config.n_qubits, 3)), requires_grad=True)
    optimizer = qml.AdamOptimizer(stepsize=config.learning_rate)
    def cost(w, X, y):
        return pnp.mean((pnp.stack([circuit(x, w) for x in X]) - (1 - 2*y))**2)
    train_loss, val_loss = [], []
    best_loss, best_epoch, best_weights = np.inf, None, weights.copy()
    for epoch in range(config.epochs):
        indices = rng.permutation(len(y_train))
        for start in range(0, len(indices), config.batch_size):
            batch = indices[start:start + config.batch_size]
            weights = optimizer.step(lambda w: cost(w, X_train[batch], y_train[batch]), weights)
        train_loss.append(float(cost(weights, X_train, y_train)))
        val_loss.append(float(cost(weights, X_val, y_val)))
        if val_loss[-1] < best_loss:
            best_loss, best_epoch, best_weights = val_loss[-1], epoch + 1, weights.copy()
    return dict(weights=np.asarray(best_weights), train_loss=np.array(train_loss),
                val_loss=np.array(val_loss), best_epoch=best_epoch, **asdict(config))

def make_reuploading_circuit(n_features=30, n_qubits=4):
    """Sequentially encode classical features using repeated quantum blocks."""
    if n_features < 1 or n_qubits < 2:
        raise ValueError("Invalid feature or qubit count.")

    n_uploads = int(np.ceil(n_features / n_qubits))
    dev = qml.device("default.qubit", wires=n_qubits, shots=None)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        if len(x) != n_features:
            raise ValueError(f"Expected {n_features} features.")

        if tuple(weights.shape) != (n_uploads, n_qubits, 3):
            raise ValueError("Incorrect weight shape.")

        # Pad features to a multiple of the qubit count.
        padded = qml.math.concatenate([
            x,
            qml.math.zeros(n_uploads * n_qubits - n_features)
        ])

        for layer in range(n_uploads):
            start = layer * n_qubits
            features = padded[start:start + n_qubits]

            qml.AngleEmbedding(
                features,
                wires=range(n_qubits),
                rotation="Y"
            )

            qml.StronglyEntanglingLayers(
                weights[layer:layer + 1],
                wires=range(n_qubits)
            )

        return qml.expval(qml.PauliZ(0))

    return circuit

def make_sparse_reuploading_circuit(n_features=30, n_qubits=4, entangle_every=2):
    """Re-upload all features with less frequent entangling operations."""
    if n_features < 1 or n_qubits < 2 or entangle_every < 1:
        raise ValueError("Invalid circuit configuration.")

    n_uploads = int(np.ceil(n_features / n_qubits))
    dev = qml.device("default.qubit", wires=n_qubits, shots=None)

    @qml.qnode(dev, interface="autograd", diff_method="backprop")
    def circuit(x, weights):
        if len(x) != n_features:
            raise ValueError("Incorrect feature count.")
        if tuple(weights.shape) != (n_uploads, n_qubits, 3):
            raise ValueError("Incorrect weight shape.")

        padded = qml.math.concatenate([
            x, qml.math.zeros(n_uploads * n_qubits - n_features)
        ])

        for layer in range(n_uploads):
            features = padded[layer*n_qubits:(layer+1)*n_qubits]
            qml.AngleEmbedding(features, wires=range(n_qubits), rotation="Y")

            for wire in range(n_qubits):
                qml.Rot(*weights[layer, wire], wires=wire)

            if (layer + 1) % entangle_every == 0:
                for wire in range(n_qubits):
                    qml.CNOT(wires=[wire, (wire + 1) % n_qubits])

        return qml.expval(qml.PauliZ(0))

    return circuit


def feature_orders(X_train, y_train):
    """Rank features using fitting samples only, with deterministic tie handling."""
    scores, _ = f_classif(X_train, y_train)
    ranking = np.argsort(-scores, kind='stable')
    return {'original': np.arange(X_train.shape[1]),
            'importance_first': ranking, 'importance_last': ranking[::-1]}, scores


def prepare_reuploading_fold(X, y, train_indices, evaluation_indices, split_seed=42):
    """Prepare one outer fold. Returned indices refer to the supplied dataset."""
    fit, val = train_test_split(np.asarray(train_indices), test_size=.2,
                               stratify=y[train_indices], random_state=split_seed)
    scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_fit = scaler.fit_transform(X[fit])
    orders, scores = feature_orders(X[fit], y[fit])
    return dict(X_fit=X_fit, X_val=scaler.transform(X[val]),
                X_eval=scaler.transform(X[evaluation_indices]),
                y_fit=y[fit], y_val=y[val], y_eval=y[evaluation_indices],
                scaler=scaler, orders=orders, feature_scores=scores,
                fit_indices=fit, validation_indices=val,
                evaluation_indices=np.asarray(evaluation_indices))


def reuploading_variant(name, n_features=30, n_qubits=4):
    """Select the circuit independently of the feature permutation."""
    if name == 'sparse':
        return make_sparse_reuploading_circuit(n_features, n_qubits, entangle_every=2)
    if name not in {'original', 'importance_first', 'importance_last'}:
        raise ValueError(f'Unknown re-uploading variant: {name}')
    return make_reuploading_circuit(n_features, n_qubits)


def circuit_resources(circuit, x, weights):
    """Count every circuit in the same RY/RZ/CNOT basis, without gate cancellation.

    Zero-angle padding rotations are included. Depth is the dependency depth of
    the decomposed logical circuit, not a hardware-transpiled execution time.
    """
    basis = {'RY', 'RZ', 'CNOT'}
    tape = qml.tape.make_qscript(circuit.func)(x, weights)
    (expanded,), _ = qml.transforms.decompose(tape, gate_set=basis, max_expansion=10)
    if any(op.name not in basis for op in expanded.operations):
        raise ValueError('Circuit contains operations outside the counting basis.')
    resources = expanded.specs['resources']
    return {'Qubits': len(circuit.device.wires), 'Parameters': int(weights.size),
            'Gates': resources.num_gates, 'Depth': resources.depth,
            'RY': resources.gate_types.get('RY', 0),
            'RZ': resources.gate_types.get('RZ', 0),
            'CNOT': resources.gate_types.get('CNOT', 0)}
