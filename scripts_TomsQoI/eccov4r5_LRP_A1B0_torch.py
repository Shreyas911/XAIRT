"""
ECCOv4r5 classification and LRP with the PyTorch backend (Captum), the counterpart of
eccov4r5_LRP_A1B0_keras.py, which is converted from
notebooks_TomsQoI/eccov4r5_classification-LRP-A1B0-IB-B-newAnomalies-shuffleVal-reweight.ipynb

    python scripts_TomsQoI/eccov4r5_LRP_A1B0_torch.py --out-dir LRP_output_torch
    python scripts_TomsQoI/eccov4r5_LRP_A1B0_torch.py --epochs 2 --lags 0    # quick test

The data, the experiment and the analysis are in eccov4r5_common.py and are shared with the
Keras script, so the two backends run the identical experiment.
"""

import copy
import sys
from os.path import join
from pathlib import Path

import numpy as np
import tensorflow as tf
# XAIRT imports TensorFlow too. Keep it off the GPU, which is for PyTorch.
tf.config.set_visible_devices([], 'GPU')
import tensorflow.keras as keras
import torch

# Append the src directory of the repository to sys.path, then import XAIRT
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from XAIRT import TrainTorchFullyConnectedNN, XAITorch, keras_to_torch, metricF1, model_wo_softmax_torch

import eccov4r5_common as common

# The methods of the Keras script, with innvestigate's rules: LRP-A1B0-B of the notebook (XAITorch's BoundedRule in the
# first layer) and LRP-A1B0 with sign_split, innvestigate's A1B0 for the signed inputs of the first layer.
METHODS = [dict(name='lrp.alpha_1_beta_0_IB', title = 'LRP-A1B0-B', optParams = {'input_layer_rule':'Bounded'}),
           dict(name='lrp.alpha_1_beta_0'   , title = 'LRP-A1B0'  , optParams = {'sign_split': True})]

def make_train_fn(args):

    task = getattr(args, "task", "classify")
    regress = task == 'regress'
    lr_scale = getattr(args, "lr_scale", None)
    lr_scale = (0.1 if regress else 1.0) if lr_scale is None else lr_scale
    clip = getattr(args, "clip_grad", None)
    clip = (1.0 if regress else None) if clip is None else (clip if clip > 0 else None)
    decay = common.step_decay if lr_scale == 1.0 else (lambda epoch: lr_scale * common.step_decay(epoch))
    print(f"training: lr scale {lr_scale}, gradient clipping {clip}")

    def train(x_t, y_t, x_v, y_v, lag, layers, class_weight, models_dir):

        T = TrainTorchFullyConnectedNN(x_t, y_t,
                                       layers = layers,
                                       losses = common.losses(task),
                                       clip_grad_norm = clip,
                                       optimizer = 'sgd',    # nesterov, momentum 0.9
                                       learning_rate = 0.01,
                                       metrics = [],         # ignored, accuracy and F1 are computed afterwards
                                       batch_size = common.BATCH_SIZE, epochs = args.epochs,
                                       filename = f'model{lag}_noL1', dirname = models_dir,
                                       validation_data = (x_v, y_v),
                                       random_nn_seed = args.seed, class_weight = class_weight,
                                       verbose = 1)

        best_model = T.quickTrain(decay)

        # Captum LRP does not support the final Softmax, the layers are shared with best_model
        return best_model, model_wo_softmax_torch(best_model)

    return train

def make_get_model(args):
    """
    get_model(lag, ctx) of the OI and analyze scripts: with --source saved-keras the saved Keras model of the lag, its weights
    copied into a PyTorch model (keras_to_torch), with --source saved-torch a model saved by this script (model{lag}_noL1.pt
    in --saved-models-dir, e.g. the models/ of an LRP_torch run), or, with --source train, a model trained with PyTorch.
    """

    train = make_train_fn(args)

    def get_model(lag, ctx):
        if args.source == 'saved-keras':
            keras_model = keras.models.load_model(join(args.saved_models_dir, f'model{lag}_noL1.h5'),
                                                  custom_objects = {'metricF1': metricF1})
            return keras_to_torch(keras_model)
        if args.source == 'saved-torch':
            return TrainTorchFullyConnectedNN.load_saved_model(join(args.saved_models_dir, f'model{lag}_noL1.pt'), ctx.layers)
        return common.train_on_lag(ctx, lag, train)

    return get_model

def predict(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X).float()).numpy()

def explain(model_wo_softmax, method, samples):
    Xplain = XAITorch(model_wo_softmax, method, 'classic', samples, common.NORMALIZE)
    a, _ = Xplain.quick_analyze()
    return a

def negate(model):
    """A copy of a network with its output negated (the last Linear layer's weights and bias times -1), for --task regress:
    the samples predicted negative are explained through minus the output."""
    neg = copy.deepcopy(model)
    last = [m for m in neg.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.mul_(-1)
        if last.bias is not None:
            last.bias.mul_(-1)
    return neg

if __name__ == "__main__":

    args = common.parse_args("torch")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("Running on GPU" if torch.cuda.is_available() else "Running on CPU")

    common.run_experiment("torch", args, make_train_fn(args), predict, explain, METHODS, negate_fn = negate)
