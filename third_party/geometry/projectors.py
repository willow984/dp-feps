"""Fixed public two-axis projection, without training-environment side effects.

The optimizer owns the coordinates A. This class is only the linear map and
its adjoint; it never normalizes, rescales, rotates, refreshes, or clips A.
"""
import torch


class TensorProductProjector:
    def __init__(self, left_basis, right_basis, *, orthonormal_tol=1e-5):
        self.left_basis = self._basis(left_basis, 'left', orthonormal_tol)
        self.right_basis = self._basis(right_basis, 'right', orthonormal_tol)
        self.full_shape = (self.left_basis.shape[0], self.right_basis.shape[0])
        self.carrier_shape = (self.left_basis.shape[1], self.right_basis.shape[1])
        self._materialized = {}

    @staticmethod
    def _basis(value, name, tol):
        value = torch.as_tensor(value).detach().clone().contiguous()
        if value.ndim != 2 or not value.is_floating_point() or min(value.shape) < 1:
            raise ValueError(f'{name} basis must be a nonempty floating matrix')
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} basis has nonfinite values')
        check = value.detach().double().cpu()
        error = (check.T @ check - torch.eye(check.shape[1], dtype=torch.float64)).abs().max()
        if float(error) > tol:
            raise ValueError(f'{name} basis is not orthonormal: {float(error)}')
        return value

    def _on(self, value):
        key = (value.device, value.dtype)
        if key not in self._materialized:
            self._materialized[key] = (
                self.left_basis.to(device=value.device, dtype=value.dtype),
                self.right_basis.to(device=value.device, dtype=value.dtype))
        return self._materialized[key]

    def project(self, gradient, batch=False):
        """Return Q.T @ gradient @ R; optional leading dimensions are batches."""
        if gradient.ndim < 2 or tuple(gradient.shape[-2:]) != self.full_shape:
            raise ValueError(f'Expected last dimensions {self.full_shape}, got {tuple(gradient.shape)}')
        if not batch and gradient.ndim != 2:
            raise ValueError('Set batch=True for leading batch dimensions')
        q, r = self._on(gradient)
        return q.T @ gradient @ r

    def project_back(self, coordinates):
        """Return Q @ coordinates @ R.T, preserving the supplied Adam direction."""
        if coordinates.ndim < 2 or tuple(coordinates.shape[-2:]) != self.carrier_shape:
            raise ValueError(f'Expected last dimensions {self.carrier_shape}, got {tuple(coordinates.shape)}')
        q, r = self._on(coordinates)
        return q @ coordinates @ r.T
