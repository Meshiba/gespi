import numpy as np


def compute_average_of_averages(X, y, threshold):
    scores = []
    for x_row, y_row in zip(X, y):
        selected = [r for x, r in zip(x_row, y_row) if x >= threshold]
        if selected:
            scores.append(sum(selected) / len(x_row))
    if scores:
        return sum(scores) / len(X)
    else:
        return 0
    

def get_lambda_hat_w_max_value(X_calib, y_calib, alpha, max_value):
    x_values = sorted({x for row in X_calib for x in row})
    n = len(X_calib)
    for t in x_values:
        avg = compute_average_of_averages(X_calib, y_calib, t)
        if (n / (n+1)) * avg + max_value / (n +  1) <= alpha:
            return t
    return np.inf


def get_lambda_hats(X_calib, y_calib, alpha_list, max_value=0.5):
    lambda_hats = {}
    for alpha in alpha_list:
        lambda_ = get_lambda_hat_w_max_value(X_calib, y_calib, alpha, max_value)
        lambda_hats[alpha] = lambda_
    return lambda_hats


def constructe_predictions(X, alpha_list, lambda_hats):
    presictions = {}
    for alpha in alpha_list:
        curr_lambda_hat = lambda_hats[alpha]
        presictions[alpha] = [[val >= curr_lambda_hat for val in sublist] for sublist in X]
    return presictions

