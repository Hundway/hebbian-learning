import numpy as np

class HopfieldNetwork:
    def __init__(self):
        pass
    
    def fit(self, states: np.ndarray) -> np.ndarray:
        # Check the states shape
        assert states.ndim == 2

        # Initialize the network according to the states shape
        n_neurons = states.shape[1]
        self.neurons = np.zeros(n_neurons)
        self.weights = np.where(np.random.normal(0, 1, (n_neurons, n_neurons)) < 0, -1, 1).astype(float)

        # Compute the weight matrix
        for y in states:
            self.weights += np.outer(y, y)
        self.weights /= len(states)

        # Remove self-connections
        np.fill_diagonal(self.weights, 0)

        return self.weights

    def reconstruc(self, state: np.ndarray) -> np.ndarray:
        return np.where(np.dot(self.weights, state) > 0, 1, -1)
    
class BoltzmannMachine:
    def __init__(self, n_hidden: int, T: float = 0.1) -> None:
        self.n_hidden = n_hidden
        self.T = T

    def _sigmoid(self, x) -> np.ndarray:
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x / self.T))

    def fit(self, states: np.ndarray, learning_rate: float = 0.01, epochs: int = 50, steps: int = 20):
        assert states.ndim == 2

        self.n_visible = states.shape[1]
        total_neurons = self.n_visible + self.n_hidden

        # Initialize weights and biases
        self.weights = np.random.normal(0, 0.01, size=(total_neurons, total_neurons))
        np.fill_diagonal(self.weights, 0)
        self.weights = (self.weights + self.weights.T) / 2
        self.bias = np.zeros(total_neurons)

        for epoch in range(epochs):
            delta_w = np.zeros_like(self.weights)
            delta_b = np.zeros_like(self.bias)

            for sample in states:
                # --- Positive phase ---
                hidden = np.random.choice([0, 1], size=self.n_hidden)

                for _ in range(steps):
                    energy = np.dot(sample, self.weights[:self.n_visible, self.n_visible:]) + self.bias[self.n_visible:]
                    prob = self._sigmoid(energy)
                    hidden = np.random.rand(self.n_hidden) < prob

                neurons = np.concatenate((sample, hidden))
                delta_w += np.outer(neurons, neurons)
                delta_b += neurons

                # --- Negative phase ---
                neurons = np.random.choice([0, 1], size=total_neurons)
                for _ in range(steps):
                    energy = np.dot(self.weights, neurons) + self.bias
                    prob = self._sigmoid(energy)
                    neurons = np.random.rand(total_neurons) < prob

                delta_w -= np.outer(neurons, neurons)
                delta_b -= neurons

            # Update parameters
            self.weights += learning_rate * delta_w / len(states)
            self.bias += learning_rate * delta_b / len(states)

            # Enforce weight symmetry
            np.fill_diagonal(self.weights, 0)
            self.weights = 0.5 * (self.weights + self.weights.T)

            yield epoch, self

        return epoch, self

    def reconstruct(self, state: np.ndarray, steps: int = 20) -> np.ndarray:
        total_neurons = self.n_visible + self.n_hidden
        neurons = np.zeros(total_neurons)
        neurons[:self.n_visible] = state
        neurons[self.n_visible:] = np.random.choice([1, 0], size=self.n_hidden)
        
        for _ in range(steps):
            energy = np.dot(self.weights, neurons)
            prob = self._sigmoid(energy)[self.n_visible:]
            neurons[self.n_visible:] = np.where(np.random.random(self.n_hidden) < prob, 1, 0)

        return np.where(np.dot(self.weights, neurons) > 0, 1, 0)[:self.n_visible]
    
class RBM:
    def __init__(self, n_hidden: int, T: float=0.1) -> None:
        self.T = T
        self.n_hidden = n_hidden

    def _sigmoid(self, x) -> np.ndarray:
        return 1 / (1 + np.exp(-x / self.T))

    def fit(self, states: np.ndarray, learning_rate: float=0.01, epochs: int=50, batch_size: int=16):
        assert states.ndim == 2

        self.n_visible = states.shape[1]
        
        # Initialize weights and biases (small random values)
        self.weights = np.random.normal(0, 0.01, size=(self.n_visible, self.n_hidden))
        self.bias_visible = np.zeros(self.n_visible)
        self.bias_hiddden = np.zeros(self.n_hidden)

        for epoch in range(epochs):
            np.random.shuffle(states)
            
            for i in range(0, len(states), batch_size):
                v0 = states[i:i + batch_size]
                batch_size_actual = len(v0)

                # --- Positive phase ---
                prob_h0 = self._sigmoid(np.dot(v0, self.weights) + self.bias_hiddden)
                h0 = np.where(np.random.random(size=self.n_hidden) < prob_h0, 1, 0)
                positive_grad = np.dot(v0.T, h0)

                # --- Negative phase ---
                prob_v1 = self._sigmoid(np.dot(h0, self.weights.T) + self.bias_visible)
                v1 = np.where(np.random.random(size=prob_v1.shape) < prob_v1, 1, 0)
                prob_h1 = self._sigmoid(np.dot(v1, self.weights) + self.bias_hiddden)
                h1 = np.where(np.random.random(size=prob_h1.shape) < prob_h1, 1, 0)
                negative_grad = np.dot(v1.T, h1)

                # Update weights and biases
                self.weights += learning_rate * (positive_grad - negative_grad) / batch_size_actual
                self.bias_visible += learning_rate * np.mean(v0 - v1)
                self.bias_hiddden += learning_rate * np.mean(h0 - h1)

            yield epoch, self

        return self

    def reconstruct(self, state: np.ndarray) -> np.ndarray:
        prob_h = self._sigmoid(np.dot(state, self.weights) + self.bias_hiddden)
        h = np.where(np.random.random(size=prob_h.shape) < prob_h, 1, 0)
    
        prob_v = self._sigmoid(np.dot(h, self.weights.T) + self.bias_visible)
        return np.where(np.random.random(size=prob_v.shape) < prob_v, 1, 0)