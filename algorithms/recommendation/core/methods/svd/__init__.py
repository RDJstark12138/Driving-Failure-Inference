"""SVD prediction using the shared response estimator."""


def predict_from_probes(case_cube, probe_indices, observed_probe_values, **options):
    from .. import predict

    return predict("svd", case_cube, probe_indices, observed_probe_values, **options)


__all__ = ["predict_from_probes"]
