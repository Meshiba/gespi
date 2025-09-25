import numpy as np
from calibration.utils import get_lambda_hats, constructe_predictions


class CRC:
    def __init__(self, method_name, dataset, X_calib, y_calib, alpha, random_state=2020, **kwargs):
        self.alpha = alpha
        self.lambda_hats = get_lambda_hats(X_calib, y_calib, alpha)

    def predict(self, X):
        preds = constructe_predictions(X, self.alpha, self.lambda_hats)
        return preds


class CRCsynt(CRC):
    def __init__(self, method_name, dataset, X_calib, y_calib, X_synt_calib, y_synt_calib, alpha, random_state=2020, **kwargs):
        super().__init__(method_name=method_name, dataset=dataset, X_calib=X_synt_calib, y_calib=y_synt_calib,
                         alpha=alpha, random_state=random_state,**kwargs)


class GESPI:
    def __init__(self, method_name, dataset, X_calib, y_calib, X_synt_calib, y_synt_calib, alpha, epsilon, random_state=2020, **kwargs):
        self.alpha = alpha
        X_real_synt = X_calib + X_synt_calib
        y_real_synt = y_calib + y_synt_calib
        lambda_hats = get_lambda_hats(X_real_synt, y_real_synt, alpha)
        alpha_epsilon = [alpha_ + epsilon for alpha_ in alpha]
        lambda_hats_lower = get_lambda_hats(X_calib, y_calib, alpha_epsilon)
        lambda_hats_upper = get_lambda_hats(X_calib, y_calib, alpha)
        self.lambda_hats = {}
        for alpha_ in alpha:
            th_1 = lambda_hats[alpha_]
            th_2 = lambda_hats_lower[alpha_ + epsilon]
            th_3 = lambda_hats_upper[alpha_]
            self.lambda_hats[alpha_] = np.min([np.max([th_1, th_2]), th_3])

    def predict(self, X):
        preds = constructe_predictions(X, self.alpha, self.lambda_hats)
        return preds
