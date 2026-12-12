"""Prediction backends shared by the public workflows."""


def predict(method, case_cube, probe_indices, observed_probe_values, *, case_ids=None, **options):
    from ..response_predictors import GeneralizedSVD, predict_generalized_tabpfn
    from ..schema import METRICS

    kinds = ("continuous",) + ("binary",) * (len(METRICS) - 1)
    if method == "svd":
        prediction = GeneralizedSVD(case_cube, kinds, **options).fit(
            probe_indices, observed_probe_values
        )
        return prediction, [{"metric": name, "estimator": "revision1_svd"} for name in METRICS]
    if method == "tabpfn":
        if case_ids is None:
            case_ids = [f"case-{i:06d}" for i in range(len(case_cube))]
        prediction, details = predict_generalized_tabpfn(
            case_cube, probe_indices, observed_probe_values, kinds, case_ids=case_ids, **options
        )
        return prediction, [dict(row, metric=name) for row, name in zip(details, METRICS)]
    raise ValueError(f"Unknown method {method!r}; choose svd or tabpfn")
