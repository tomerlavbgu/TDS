from sklearn.metrics import log_loss
import numpy as np
from scipy.optimize import minimize


def softmax(x):
    """
    Compute softmax values for each sets of scores in x.

    Parameters:
        x (numpy.ndarray): array containing m samples with n-dimensions (m,n)
    Returns:
        x_softmax (numpy.ndarray) softmaxed values for initial (m,n) array
    """
    # Avoid NAN
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            x[i, j] = min(x[i, j], 500)
            x[i, j] = max(x[i, j], -500)
    e_x = np.exp(x)
    return e_x / e_x.sum(axis=1, keepdims=1)

def sigmoid(x):
    """
    Compute Sigmoid values for each sets of scores in x.

    Parameters:
        x (numpy.ndarray): array containing m samples with n-dimensions (m,n)
    Returns:
        x_sigmoid (numpy.ndarray) sigmoid values for initial (m,n) array
    """
    return 1/(1 + np.exp(-x))

class TemperatureScaling:

    def __init__(self, temp=1, maxiter=50, solver="BFGS"):
        """
        Initialize class

        Params:
            temp (float): starting temperature, default 1
            maxiter (int): maximum iterations done by optimizer, however 8 iterations have been maximum.
        """
        self.temp = temp
        self.maxiter = maxiter
        self.solver = solver

    def _loss_fun(self, x, probs, true):
        # Calculates the loss using log-loss (cross-entropy loss)
        scaled_probs = self.predict(probs, x)
        loss = log_loss(y_true=true, y_pred=scaled_probs)
        return loss

    # Find the temperature
    def fit(self, logits, true):
        """
        Trains the model and finds optimal temperature

        Params:
            logits: the output from neural network for each class (shape [samples, classes])
            true: one-hot-encoding of true labels.

        Returns:
            the results of optimizer after minimizing is finished.
        """

        # true = true.flatten()  # Flatten y_val
        opt = minimize(self._loss_fun, x0=1, args=(logits, true), options={'maxiter': self.maxiter}, method=self.solver)
        self.temp = opt.x[0]

        return opt

    def predict(self, logits, temp=None):
        """
        Scales logits based on the temperature and returns calibrated probabilities

        Params:
            logits: logits values of data (output from neural network) for each class (shape [samples, classes])
            temp: if not set use temperatures find by model or previously set.

        Returns:
            calibrated probabilities (nd.array with shape [samples, classes])
        """

        activation = softmax
        if len(logits.shape) <= 1 or logits.shape[1] <= 1:
            activation = sigmoid

        if not temp:
            return activation(logits/self.temp)
        else:
            return activation(logits/temp)

    def predict_proba(self, logits, temp=None):
        return np.column_stack((np.zeros(len(logits)), self.predict(logits, temp)))

    def transform(self, logits, temp=None):
        return self.predict(logits, temp)
