# Random Projector class for DP-GRAPE, based off of galore_torch.galore_projector.py

import hashlib

import torch

class RandProjectorDP:
    def __init__(
        self,
        rank,
        rand_type,
        verbose=False,
        scale=1.0,
        proj_type='std',
        nested=False,
        max_rank=None,
        projection_scale_mode="rank_dependent",
        projection_reference_rank=None,
    ):
        self.rank = rank
        self.nested = bool(nested)
        self.max_rank = int(max_rank if max_rank is not None else rank)
        self.projection_scale_mode = str(projection_scale_mode)
        if self.projection_scale_mode not in ("rank_dependent", "fixed_reference"):
            raise ValueError(
                f"Unsupported projection_scale_mode={self.projection_scale_mode!r}"
            )
        self.projection_reference_rank = int(
            projection_reference_rank
            if projection_reference_rank is not None
            else rank
        )
        if self.projection_reference_rank <= 0:
            raise ValueError("projection_reference_rank must be positive")
        if self.nested and not 0 < int(rank) <= self.max_rank:
            raise ValueError(f"Invalid nested rank={rank}, max_rank={self.max_rank}")
        self.verbose = verbose
        self.scale = scale
        self.proj_matrix = None   
        self.proj_type = proj_type
        self.rand_type = rand_type
        self.seed = None
        self.canonical_prefix_sha256 = None

    def projection_divisor(self, rank):
        return (
            int(rank)
            if self.projection_scale_mode == "rank_dependent"
            else self.projection_reference_rank
        )

    def set_active_rank(self, rank):
        rank = int(rank)
        if not 0 < rank <= self.max_rank:
            raise ValueError(f"Invalid active rank={rank}, max_rank={self.max_rank}")
        if self.proj_matrix is not None:
            raise RuntimeError("Cannot change active rank while a projection matrix is materialized")
        self.rank = rank

    def generate(self, full_rank_grad_shape, grad_dtype, grad_device):
        if self.proj_type == 'std':
            if full_rank_grad_shape[0] >= full_rank_grad_shape[1]:
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='right')
            else:
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='left')
        elif self.proj_type == 'reverse_std':
            if full_rank_grad_shape[0] >= full_rank_grad_shape[1]:
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='left')
            else:
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='right')
        elif self.proj_type == 'right':
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='right')
        elif self.proj_type == 'left':
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='left')
        elif self.proj_type == 'full':
                self.proj_matrix = self.get_projection_matrix(full_rank_grad_shape, grad_dtype, grad_device, self.rank, type='full')


    def project(self, full_rank_grad, batch=True):
        if batch:
            if self.proj_type == 'std':
                if full_rank_grad.shape[1] >= full_rank_grad.shape[2]:
                    low_rank_grad = torch.matmul(full_rank_grad, self.proj_matrix.t())
                else:
                    low_rank_grad = torch.matmul(self.proj_matrix.t(), full_rank_grad)
            elif self.proj_type == 'reverse_std':
                if full_rank_grad.shape[1] >= full_rank_grad.shape[2]:
                    low_rank_grad = torch.matmul(self.proj_matrix.t(),full_rank_grad)
                else:
                    low_rank_grad = torch.matmul(full_rank_grad,self.proj_matrix.t())
            elif self.proj_type == 'right':
                low_rank_grad = torch.matmul(full_rank_grad, self.proj_matrix.t())
            elif self.proj_type == 'left':
                low_rank_grad = torch.matmul(self.proj_matrix.t(), full_rank_grad)
            elif self.proj_type == 'full':
                low_rank_grad = torch.matmul(self.proj_matrix[0].t(), full_rank_grad) @ self.proj_matrix[1].t()
        else:
            if self.proj_type == 'std':
                if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                    low_rank_grad = torch.matmul(full_rank_grad, self.proj_matrix.t())
                else:
                    low_rank_grad = torch.matmul(self.proj_matrix.t(), full_rank_grad)
            elif self.proj_type == 'reverse_std':
                if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                    low_rank_grad = torch.matmul(self.proj_matrix.t(), full_rank_grad)
                else:
                    low_rank_grad = torch.matmul(full_rank_grad,self.proj_matrix.t())
            elif self.proj_type == 'right':
                low_rank_grad = torch.matmul(full_rank_grad, self.proj_matrix.t())
            elif self.proj_type == 'left':
                low_rank_grad = torch.matmul(self.proj_matrix.t(), full_rank_grad)
            elif self.proj_type == 'full':
                low_rank_grad = torch.matmul(self.proj_matrix[0].t(), full_rank_grad) @ self.proj_matrix[1].t()

        return low_rank_grad


    def project_back(self, low_rank_grad):

        if self.proj_type == 'std':
            if low_rank_grad.shape[0] >= low_rank_grad.shape[1]:
                if self.proj_matrix.shape[0] >= self.proj_matrix.shape[1]:
                    full_rank_grad = torch.matmul(low_rank_grad, self.proj_matrix.t())
                else:
                    full_rank_grad = torch.matmul(low_rank_grad, self.proj_matrix)
            else:
                full_rank_grad = torch.matmul(self.proj_matrix, low_rank_grad)
        elif self.proj_type == 'reverse_std':
            if low_rank_grad.shape[0] <= low_rank_grad.shape[1]: # note this is different from std
                full_rank_grad = torch.matmul(self.proj_matrix, low_rank_grad)
            else:
                full_rank_grad = torch.matmul(low_rank_grad, self.proj_matrix)
        elif self.proj_type == 'right':
            full_rank_grad = torch.matmul(low_rank_grad, self.proj_matrix)
        elif self.proj_type == 'left':
            full_rank_grad = torch.matmul(self.proj_matrix, low_rank_grad)
        elif self.proj_type == 'full':
            full_rank_grad = torch.matmul(self.proj_matrix[0], low_rank_grad) @ self.proj_matrix[1]


        return full_rank_grad * self.scale


    # Random projection matrix
    def get_projection_matrix(self, weights_shape, weights_dtype, weights_device, rank, type):

        if weights_dtype != torch.float:
            float_data = False
            original_type = weights_dtype
            original_device = weights_device
        else:
            float_data = True

        # Get seeded generator
        generator = torch.Generator(device=weights_device).manual_seed(self.seed)

        if self.rand_type.lower() == 'gaussian':
            if self.nested:
                if type == 'right':
                    canonical = torch.normal(
                        mean=0,
                        std=1,
                        size=(self.max_rank, weights_shape[1]),
                        generator=generator,
                        device=generator.device,
                        dtype=weights_dtype,
                    )
                    random_mat = canonical[:rank, :] / self.projection_divisor(rank)
                elif type == 'left':
                    canonical = torch.normal(
                        mean=0,
                        std=1,
                        size=(weights_shape[0], self.max_rank),
                        generator=generator,
                        device=generator.device,
                        dtype=weights_dtype,
                    )
                    random_mat = canonical[:, :rank] / self.projection_divisor(rank)
            elif type == 'right':
                random_mat = torch.normal(mean=0, std=1/rank, size=(rank, weights_shape[1]), generator=generator, device=generator.device, dtype=weights_dtype)
            elif type == 'left':
                random_mat = torch.normal(mean=0, std=1/rank, size=(weights_shape[0], rank), generator=generator, device=generator.device, dtype=weights_dtype)
            return random_mat
        elif self.rand_type.lower() == 'orthonormal':  # Not using in experiments
            U, _, Vh = torch.linalg.svd(torch.normal(mean=0, std=1, size=weights_shape, generator=generator, device=generator.device), full_matrices = False)
            if type=='right':
                B = Vh[:rank, :]
                if not float_data:
                    B = B.to(original_device).type(original_type)
                return B
            elif type=='left':
                A = U[:, :rank]
                if not float_data:
                    A = A.to(original_device).type(original_type)
                return A
            elif type=='full':
                A = U[:, :rank]
                B = Vh[:rank, :]
                if not float_data:
                    A = A.to(original_device).type(original_type)
                    B = B.to(original_device).type(original_type)
                return [A, B]
            else:
                raise ValueError('type should be left, right or full')
        else:
            raise ValueError('type should be orthonormal or gaussian')
        
    # Delete projection matrix
    def clear_projection_matrix(self):
        self.proj_matrix = None

    # Update random seed
    def update_seed(self, generator=None):
        self.seed = int(
            torch.randint(low=0, high=2**32, size=(1,), generator=generator, dtype=torch.int64)
        )
        self.canonical_prefix_sha256 = None

    def validate_nested_prefixes(self, weights_shape, weights_dtype, weights_device):
        if not self.nested or self.rand_type.lower() != 'gaussian' or self.max_rank != 24:
            raise RuntimeError("Nested prefix validation requires max-rank-24 Gaussian mode")
        projection_type = (
            'right'
            if (self.proj_type == 'std' and weights_shape[0] >= weights_shape[1])
            else 'left'
            if self.proj_type == 'std'
            else self.proj_type
        )
        if projection_type not in ('left', 'right'):
            raise RuntimeError(f"Unsupported nested projection type: {projection_type}")
        matrices = {
            rank: self.get_projection_matrix(
                weights_shape, weights_dtype, weights_device, rank, projection_type
            )
            for rank in (1, 2, 4, 8, 16, 24)
        }
        if self.projection_scale_mode == "fixed_reference":
            divisor_24 = divisor_16 = divisor_8 = divisor_4 = divisor_2 = divisor_1 = self.projection_reference_rank
        else:
            divisor_24, divisor_16, divisor_8, divisor_4, divisor_2, divisor_1 = 24, 16, 8, 4, 2, 1
        if projection_type == 'right':
            restored_24_16 = divisor_24 * matrices[24][:16, :]
            restored_16 = divisor_16 * matrices[16]
            restored_16_8 = divisor_16 * matrices[16][:8, :]
            restored_8 = divisor_8 * matrices[8]
            restored_8_4 = divisor_8 * matrices[8][:4, :]
            restored_4 = divisor_4 * matrices[4]
            restored_4_2 = divisor_4 * matrices[4][:2, :]
            restored_2 = divisor_2 * matrices[2]
            restored_2_1 = divisor_2 * matrices[2][:1, :]
            restored_1 = divisor_1 * matrices[1]
        else:
            restored_24_16 = divisor_24 * matrices[24][:, :16]
            restored_16 = divisor_16 * matrices[16]
            restored_16_8 = divisor_16 * matrices[16][:, :8]
            restored_8 = divisor_8 * matrices[8]
            restored_8_4 = divisor_8 * matrices[8][:, :4]
            restored_4 = divisor_4 * matrices[4]
            restored_4_2 = divisor_4 * matrices[4][:, :2]
            restored_2 = divisor_2 * matrices[2]
            restored_2_1 = divisor_2 * matrices[2][:, :1]
            restored_1 = divisor_1 * matrices[1]
        error_24_16 = float(torch.max(torch.abs(restored_24_16 - restored_16)).item())
        error_16_8 = float(torch.max(torch.abs(restored_16_8 - restored_8)).item())
        error_8_4 = float(torch.max(torch.abs(restored_8_4 - restored_4)).item())
        error_4_2 = float(torch.max(torch.abs(restored_4_2 - restored_2)).item())
        error_2_1 = float(torch.max(torch.abs(restored_2_1 - restored_1)).item())
        check_24_16 = torch.allclose(
            restored_24_16, restored_16, rtol=0.0, atol=1e-6
        )
        check_16_8 = torch.allclose(
            restored_16_8, restored_8, rtol=0.0, atol=1e-6
        )
        check_8_4 = torch.allclose(
            restored_8_4, restored_4, rtol=0.0, atol=1e-6
        )
        check_4_2 = torch.allclose(
            restored_4_2, restored_2, rtol=0.0, atol=1e-6
        )
        check_2_1 = torch.allclose(
            restored_2_1, restored_1, rtol=0.0, atol=1e-6
        )
        if not check_24_16 or not check_16_8 or not check_8_4 or not check_4_2 or not check_2_1:
            raise RuntimeError("Nested Gaussian normalized-prefix equality failed")
        # Preserve experiment-4's canonical evidence definition exactly: Z/24*24.
        # In fixed-reference mode matrices[24]*reference_rank recovers the same Z.
        canonical = (
            matrices[24] * 24
            if self.projection_scale_mode == "rank_dependent"
            else ((matrices[24] * divisor_24) / 24) * 24
        )
        payload = canonical.detach().float().cpu().contiguous().numpy().tobytes()
        self.canonical_prefix_sha256 = hashlib.sha256(payload).hexdigest()
        return {
            "projection_type": projection_type,
            "shape_r1": list(matrices[1].shape),
            "shape_r2": list(matrices[2].shape),
            "shape_r4": list(matrices[4].shape),
            "shape_r8": list(matrices[8].shape),
            "shape_r16": list(matrices[16].shape),
            "shape_r24": list(matrices[24].shape),
            "prefix_24_to_16_valid": check_24_16,
            "prefix_16_to_8_valid": check_16_8,
            "prefix_8_to_4_valid": check_8_4,
            "prefix_4_to_2_valid": check_4_2,
            "prefix_2_to_1_valid": check_2_1,
            "prefix_24_to_16_max_abs_error": error_24_16,
            "prefix_16_to_8_max_abs_error": error_16_8,
            "prefix_8_to_4_max_abs_error": error_8_4,
            "prefix_4_to_2_max_abs_error": error_4_2,
            "prefix_2_to_1_max_abs_error": error_2_1,
            "canonical_prefix_sha256": self.canonical_prefix_sha256,
            "projection_scale_mode": self.projection_scale_mode,
            "projection_reference_rank": self.projection_reference_rank,
            "projection_divisors": {
                "1": divisor_1,
                "2": divisor_2,
                "4": divisor_4,
                "8": divisor_8,
                "16": divisor_16,
                "24": divisor_24,
            },
        }
