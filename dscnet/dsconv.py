# -*- coding: utf-8 -*-
import torch
from torch import nn
from typing import cast
from monai.networks.layers import get_norm_layer, get_act_layer
import torch.nn.functional as F


def _get_norm_type(norm, num_groups):
    """
    Helper to ensure group norm tuple format.
    """
    if norm == "group":
        return ("group", {"num_groups": num_groups})
    return norm


class Conv(nn.Module):
    """
    Standard 3D Convolutional Block with Normalization and Activation.

    A basic building block consisting of:
        Conv3d -> GroupNorm (or other) -> Activation -> Dropout (optional)

    Args:
        in_ch (int): Number of input channels.
        out_ch (int): Number of output channels.
        act (str, optional): Activation function name (e.g., "relu", "prelu"). Defaults to "relu".
        norm (str | tuple, optional): Normalization type. If "group", it defaults to 8 groups.
        num_groups (int, optional): Number of groups for GroupNorm. Defaults to 8.
        dropout (float, optional): Dropout probability. Defaults to 0.0.
    """

    def __init__(
        self, in_ch, out_ch, act="relu", norm="group", num_groups=8, dropout=0.0
    ):
        super(Conv, self).__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, 3, padding=1)

        # Dynamic Normalization and Activation (MONAI)
        norm_type = _get_norm_type(norm, num_groups)
        self.feature_norm = get_norm_layer(
            name=norm_type, spatial_dims=3, channels=out_ch
        )
        self.act = get_act_layer(name=act)

        self.dropout_layer = None
        if dropout > 0.0:
            self.dropout_layer = nn.Dropout3d(p=dropout)

    def forward(self, x):
        """Forward pass of the block."""
        x = self.conv(x)
        x = self.feature_norm(x)
        x = self.act(x)

        if self.dropout_layer is not None:
            x = self.dropout_layer(x)

        return x


class DCN_Conv(nn.Module):
    """
    Dynamic Snake Convolution (DSConv) Layer.

    This module implements the core mechanism of DSCNet, integrating offset prediction,
    geometric deformation, and feature extraction into a unified trainable block.
    It extends standard deformable convolutions by enforcing a tubular topology
    constraint (snake-like structure) on the receptive field.

    Reference:
        "DSCNet: Dynamic Spatial ConvNet for Tubular Structure Segmentation"

    Workflow:
        1. Offset Learning: A lightweight convolutional layer predicts coordinate offsets.
        2. Deformation (DCN): Features are sampled along the predicted tubular path.
        3. Feature Aggregation: Standard convolution aggregates features from the
           "straightened" tubular path to extract local information.

    Args:
        in_ch (int): Number of input channels.
        out_ch (int): Number of output channels.
        kernel_size (int): Length of the tubular structure (number of points K).
        extend_scope (float): Scaling factor for the predicted offsets.
        morph (int): Morphological axis for deformation (0:X, 1:Y, 2:Z).
        if_offset (bool): If False, behaves like a standard rigid convolution.
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size,
        extend_scope,
        morph,
        if_offset,
        act="relu",
        norm="group",
        num_groups=8,
        dropout=0.0,
    ):
        super(DCN_Conv, self).__init__()

        # Offset learning layer (predicts "where to look").
        # Outputs 3 coordinates (x,y,z) * 2 directions (left/right) * K points.
        self.offset_conv = nn.Conv3d(in_ch, 3 * 2 * kernel_size, 3, padding=1)

        norm_type = _get_norm_type(norm, num_groups)

        self.offset_norm = get_norm_layer(
            name=norm_type, spatial_dims=3, channels=3 * 2 * kernel_size
        )

        if kernel_size % 2 == 0:
            raise ValueError(
                f"kernel_size must be odd for Dynamic Snake Convolution, got {kernel_size}. "
                "A central point is required for the topological constraint."
            )

        self.kernel_size = kernel_size
        self.if_offset = if_offset
        self.morph = morph
        self.extend_scope = extend_scope

        # Feature Aggregation Convolutions
        # Once the input is deformed, the K points of the "snake" are aligned along a specific dimension.
        # These convolutions collapse that K-dimension to extract a single representative value.
        # The kernel size and stride match in one dimension to effectively reduce K points to 1.

        # Morphological Axis X: Kernel operates on the H dimension (where features were stacked).
        # Output: Recovers original spatial dims [D, W, H*K] -> [D, W, H]
        self.dcn_conv_x = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=(1, 1, kernel_size),
            stride=(1, 1, kernel_size),
            padding=0,
        )

        # Morphological Axis Y: Kernel operates on the W dimension.
        self.dcn_conv_y = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=(1, kernel_size, 1),
            stride=(1, kernel_size, 1),
            padding=0,
        )

        # Morphological Axis Z: Kernel operates on the D dimension.
        self.dcn_conv_z = nn.Conv3d(
            in_ch,
            out_ch,
            kernel_size=(kernel_size, 1, 1),
            stride=(kernel_size, 1, 1),
            padding=0,
        )

        # Dynamic Layers (MONAI)
        # norm_type is pre-calculated above
        self.feature_norm = get_norm_layer(
            name=norm_type, spatial_dims=3, channels=out_ch
        )
        self.act = get_act_layer(name=act)

        self.dropout_layer = None
        if dropout > 0.0:
            self.dropout_layer = nn.Dropout3d(p=dropout)

        # Cache for DCN object (geometry engine) to avoid re-instantiation overhead.
        self._cached_dcn = None
        self._cached_shape = None

    def forward(self, f):
        """
        Args:
            f (Tensor): Input feature map [N, C, D, W, H].
        Returns:
            Tensor: Processed feature map [N, Out_C, D, W, H].
        """
        device = f.device

        # Predict the offsets (Offset Map)
        offset = self.offset_conv(f)
        offset = self.offset_norm(offset)

        # Limit the offset [-1, 1] using tanh
        offset = torch.tanh(offset)
        input_shape = f.shape

        # DCN instantiation and deformation
        # Deformation is achieved through trilinear interpolation and reordering.
        # The DCN is reused if the input shape has not changed
        if self._cached_dcn is None or self._cached_shape != input_shape:
            self._cached_dcn = DCN(
                input_shape, self.kernel_size, self.extend_scope, self.morph, device
            )
            self._cached_shape = input_shape
        dcn = self._cached_dcn

        deformed_feature = dcn.deform_conv(f, offset, self.if_offset)

        # Directional aggregation
        if self.morph == 0:
            x = self.dcn_conv_x(deformed_feature)
        elif self.morph == 1:
            x = self.dcn_conv_y(deformed_feature)
        else:
            x = self.dcn_conv_z(deformed_feature)

        x = self.feature_norm(x)
        x = self.act(x)

        if self.dropout_layer is not None:
            x = self.dropout_layer(x)

        return x


class DCN(object):
    """
    Geometric Engine for Dynamic Snake Convolution (DSConv) in 3D.

    This class handles the computation of deformed sampling coordinates (grids)
    based on the offsets learned by the network.

    Unlike standard deformable convolutions where each kernel point moves independently,
    this implementation enforces a topological continuity constraint: offsets are accumulated
    iteratively from the kernel center outwards. This forces the receptive field to satisfy
     a tubular structure, optimized for capturing curvilinear features such as blood vessels
    or nerves in medical volumes.

    It supports three orthogonal morphologies ('morph') to adapt the deformation to
    the principal axes (Sagittal, Coronal, Axial).

    Args:
        input_shape (tuple): Input tensor dimensions [N, C, D, W, H].
        kernel_size (int): Length of the tubular kernel (length of the "snake").
        extend_scope (float): Dilation factor to amplify the deformation range.
        morph (int): Principal axis of deformation (0: X-axis, 1: Y-axis, 2: Z-axis).
        device (str): Computation device ('cuda' or 'cpu').
    """

    def __init__(self, input_shape, kernel_size, extend_scope, morph, device):
        self.num_points = kernel_size
        # VasoSeg passes [N, C, H, W, D].
        # Here 'self.depth' maps to H, 'self.width' to W, 'self.height' to D or equivalent.
        # The math only assumes a consistent axis ordering between the input tensor and these names.
        self.depth = input_shape[2]
        self.width = input_shape[3]
        self.height = input_shape[4]
        self.morph = morph
        self.device = device
        self.extend_scope = extend_scope
        self.num_batch = input_shape[0]
        self.num_channels = input_shape[1]

        # Initialize lazy cache variables significantly to avoid mypy errors
        self._z_center_cached: torch.Tensor | None = None
        self._y_center_cached: torch.Tensor | None = None
        self._x_center_cached: torch.Tensor | None = None
        self._z_grid_cached: torch.Tensor | None = None
        self._y_grid_cached: torch.Tensor | None = None
        self._x_grid_cached: torch.Tensor | None = None

        # Precompute static coordinates (cached, not recreated on every forward pass)
        self._precompute_coordinate_grids()

    def _precompute_coordinate_grids(self):
        """
        Precompute and cache static coordinate grids on CPU.
        Grids are stored on CPU to save GPU memory and transferred on-demand during forward pass.

        OPTIMIZATION: Stored tensors use broadcasting semantics (size 1 on kernel_size dim)
        to save memory (factor of K reduction).
        """
        # Use CPU for storage to save GPU memory
        cpu_device = "cpu"

        # Compute center coordinates using Meshgrid (Optimized)
        # "ij" indexing ensures order is (D, W, H)
        z, y, x = torch.meshgrid(
            torch.arange(self.depth, device=cpu_device),
            torch.arange(self.width, device=cpu_device),
            torch.arange(self.height, device=cpu_device),
            indexing="ij",
        )

        # Store as [1, D, W, H] for broadcasting later
        # We do NOT multiply by K (num_points) here to save memory.
        # Expansion happens on-the-fly during forward pass via broadcasting logic.
        self._z_center = (
            z.reshape(1, self.depth, self.width, self.height).float().contiguous()
        )
        self._y_center = (
            y.reshape(1, self.depth, self.width, self.height).float().contiguous()
        )
        self._x_center = (
            x.reshape(1, self.depth, self.width, self.height).float().contiguous()
        )

        # Compute grid offsets based on morph
        if self.morph == 0:
            z_ax = torch.zeros(self.num_points, device=cpu_device)
            y_ax = torch.zeros(self.num_points, device=cpu_device)
            x_ax = torch.linspace(
                -int(self.num_points // 2),
                int(self.num_points // 2),
                int(self.num_points),
                device=cpu_device,
            )
        elif self.morph == 1:
            z_ax = torch.zeros(self.num_points, device=cpu_device)
            y_ax = torch.linspace(
                -int(self.num_points // 2),
                int(self.num_points // 2),
                int(self.num_points),
                device=cpu_device,
            )
            x_ax = torch.zeros(self.num_points, device=cpu_device)
        else:
            z_ax = torch.linspace(
                -int(self.num_points // 2),
                int(self.num_points // 2),
                int(self.num_points),
                device=cpu_device,
            )
            y_ax = torch.zeros(self.num_points, device=cpu_device)
            x_ax = torch.zeros(self.num_points, device=cpu_device)

        # Create grids [K, 1, 1, 1] for broadcasting
        # We broadcast spatial dims (D,W,H) instead of repeating values
        self._z_grid = z_ax.reshape(self.num_points, 1, 1, 1).float().contiguous()
        self._y_grid = y_ax.reshape(self.num_points, 1, 1, 1).float().contiguous()
        self._x_grid = x_ax.reshape(self.num_points, 1, 1, 1).float().contiguous()

    def _coordinate_map_3D(self, offset, if_offset):
        """
        Computes absolute sampling coordinates (grids) for each kernel point.

        Transforms the learned relative offsets into real spatial coordinates (z, y, x)
        within the feature volume. Applies the "Dynamic Snake" logic,
        accumulating offsets iteratively to maintain continuity.

        Args:
            offset (Tensor): Learned offset tensor [N, 2*3*K, D, W, H].
            if_offset (bool): If True, applies deformation. If False, uses a rigid grid.

        Returns:
            tuple: Three tensors (z_new, y_new, x_new) with sampling coordinates.
                   Each has shape [N, D, W, K*H] (flattened for efficiency).
        """

        # Split offsets for each direction
        offset1, offset2 = torch.split(offset, 3 * self.num_points, dim=1)
        z_offset1, y_offset1, x_offset1 = torch.split(offset1, self.num_points, dim=1)
        z_offset2, y_offset2, x_offset2 = torch.split(offset2, self.num_points, dim=1)

        # Transfer precomputed tensors from CPU to GPU
        # Broadcasting happens here:
        # z_center: [1, D, W, H]
        # z_grid:   [K, 1, 1, 1]
        # Sum:      [K, D, W, H] (implicit via broadcasting)

        # Lazily cache device-resident copies of the coordinate grids so that
        # the CPU→GPU transfer happens only once per device instead of on every
        # forward pass.
        if self._z_center_cached is None or self._z_center_cached.device != self.device:
            self._z_center_cached = self._z_center.to(self.device, non_blocking=True)
            self._y_center_cached = self._y_center.to(self.device, non_blocking=True)
            self._x_center_cached = self._x_center.to(self.device, non_blocking=True)
            self._z_grid_cached = self._z_grid.to(self.device, non_blocking=True)
            self._y_grid_cached = self._y_grid.to(self.device, non_blocking=True)
            self._x_grid_cached = self._x_grid.to(self.device, non_blocking=True)

        z_c = cast(torch.Tensor, self._z_center_cached)  # Pixel position
        y_c = cast(
            torch.Tensor, self._y_center_cached
        )  # Cast to satisfy mypy: guaranteed not None by logic above
        x_c = cast(torch.Tensor, self._x_center_cached)

        z_g = cast(torch.Tensor, self._z_grid_cached)  # Relative kernel position
        y_g = cast(torch.Tensor, self._y_grid_cached)
        x_g = cast(torch.Tensor, self._x_grid_cached)

        # Expand batch dim [N, K, D, W, H]
        # We sum first (broadcast) then expand batch
        z_new = (
            (z_c + z_g).unsqueeze(0).expand(self.num_batch, -1, -1, -1, -1)
        )  # Absolute coordinates
        y_new = (y_c + y_g).unsqueeze(0).expand(self.num_batch, -1, -1, -1, -1)
        x_new = (x_c + x_g).unsqueeze(0).expand(self.num_batch, -1, -1, -1, -1)

        if self.morph == 0:  # X-axis (x_i±c), Z and Y have offset added
            z_offset1_new = torch.zeros_like(z_offset1)
            y_offset1_new = torch.zeros_like(y_offset1)

            if if_offset:
                ## PHASE 1: Snake Logic (Offset Accumulation)
                # Permute dimensions so batch is the first axis
                z_offset1_new = z_offset1_new.permute(1, 0, 2, 3, 4)
                y_offset1_new = y_offset1_new.permute(1, 0, 2, 3, 4)
                z_offset1 = z_offset1.permute(1, 0, 2, 3, 4)
                y_offset1 = y_offset1.permute(1, 0, 2, 3, 4)

                center = int(self.num_points // 2)  # Fix the center
                z_offset1_new[center] = 0
                y_offset1_new[center] = 0

                # Accumulate offsets outwards from center (e.g., y_i+c = y_i + Σ∆y_i)
                for index in range(1, center + 1):
                    z_offset1_new[center + index] = (
                        z_offset1_new[center + index - 1] + z_offset1[center + index]
                    )
                    z_offset1_new[center - index] = (
                        z_offset1_new[center - index + 1] + z_offset1[center - index]
                    )
                    y_offset1_new[center + index] = (
                        y_offset1_new[center + index - 1] + y_offset1[center + index]
                    )
                    y_offset1_new[center - index] = (
                        y_offset1_new[center - index + 1] + y_offset1[center - index]
                    )

                z_offset1_new = z_offset1_new.permute(1, 0, 2, 3, 4)
                y_offset1_new = y_offset1_new.permute(1, 0, 2, 3, 4)

                z_new = z_new.add(
                    z_offset1_new.mul(self.extend_scope)
                )  # Apply accumulated offset
                y_new = y_new.add(y_offset1_new.mul(self.extend_scope))

            ## PHASE 2: Preparation for Interpolation (Flattening)
            # Fuse kernel dimension (num_points) with a spatial dimension (height for Z)
            # to trick PyTorch into thinking the image is K times "taller"
            z_new = z_new.reshape(
                [
                    self.num_batch,
                    1,
                    1,
                    self.num_points,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
            z_new = z_new.reshape(
                [
                    self.num_batch,
                    self.depth,
                    self.width,
                    self.num_points * self.height,
                ]
            )

            y_new = y_new.reshape(
                [
                    self.num_batch,
                    1,
                    1,
                    self.num_points,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
            y_new = y_new.reshape(
                [
                    self.num_batch,
                    self.depth,
                    self.width,
                    self.num_points * self.height,
                ]
            )

            x_new = x_new.reshape(
                [
                    self.num_batch,
                    1,
                    1,
                    self.num_points,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
            x_new = x_new.reshape(
                [
                    self.num_batch,
                    self.depth,
                    self.width,
                    self.num_points * self.height,
                ]
            )
            return z_new, y_new, x_new

        elif self.morph == 1:
            x_offset1_new = torch.zeros_like(x_offset1)
            z_offset2_new = torch.zeros_like(z_offset2)

            if if_offset:
                x_offset1_new = x_offset1_new.permute(1, 0, 2, 3, 4)
                z_offset2_new = z_offset2_new.permute(1, 0, 2, 3, 4)
                x_offset1 = x_offset1.permute(1, 0, 2, 3, 4)
                z_offset2 = z_offset2.permute(1, 0, 2, 3, 4)
                center = int(self.num_points // 2)
                x_offset1_new[center] = 0
                z_offset2_new[center] = 0
                for index in range(1, center + 1):
                    x_offset1_new[center + index] = (
                        x_offset1_new[center + index - 1] + x_offset1[center + index]
                    )
                    x_offset1_new[center - index] = (
                        x_offset1_new[center - index + 1] + x_offset1[center - index]
                    )
                    z_offset2_new[center + index] = (
                        z_offset2_new[center + index - 1] + z_offset2[center + index]
                    )
                    z_offset2_new[center - index] = (
                        z_offset2_new[center - index + 1] + z_offset2[center - index]
                    )
                x_offset1_new = x_offset1_new.permute(1, 0, 2, 3, 4)
                z_offset2_new = z_offset2_new.permute(1, 0, 2, 3, 4)
                z_new = z_new.add(z_offset2_new.mul(self.extend_scope))
                x_new = x_new.add(x_offset1_new.mul(self.extend_scope))

            z_new = z_new.reshape(
                [
                    self.num_batch,
                    1,
                    self.num_points,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
            z_new = z_new.reshape(
                [self.num_batch, self.depth, self.num_points * self.width, self.height]
            )
            y_new = y_new.reshape(
                [
                    self.num_batch,
                    1,
                    self.num_points,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
            y_new = y_new.reshape(
                [self.num_batch, self.depth, self.num_points * self.width, self.height]
            )
            x_new = x_new.reshape(
                [
                    self.num_batch,
                    1,
                    self.num_points,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
            x_new = x_new.reshape(
                [self.num_batch, self.depth, self.num_points * self.width, self.height]
            )
            return z_new, y_new, x_new

        else:
            x_offset2_new = torch.zeros_like(x_offset2)
            y_offset2_new = torch.zeros_like(y_offset2)

            if if_offset:
                x_offset2_new = x_offset2_new.permute(1, 0, 2, 3, 4)
                y_offset2_new = y_offset2_new.permute(1, 0, 2, 3, 4)
                x_offset2 = x_offset2.permute(1, 0, 2, 3, 4)
                y_offset2 = y_offset2.permute(1, 0, 2, 3, 4)
                center = int(self.num_points // 2)
                x_offset2_new[center] = 0
                y_offset2_new[center] = 0
                for index in range(1, center + 1):
                    x_offset2_new[center + index] = (
                        x_offset2_new[center + index - 1] + x_offset2[center + index]
                    )
                    x_offset2_new[center - index] = (
                        x_offset2_new[center - index + 1] + x_offset2[center - index]
                    )
                    y_offset2_new[center + index] = (
                        y_offset2_new[center + index - 1] + y_offset2[center + index]
                    )
                    y_offset2_new[center - index] = (
                        y_offset2_new[center - index + 1] + y_offset2[center - index]
                    )
                x_offset2_new = x_offset2_new.permute(1, 0, 2, 3, 4)
                y_offset2_new = y_offset2_new.permute(1, 0, 2, 3, 4)
                x_new = x_new.add(x_offset2_new.mul(self.extend_scope))
                y_new = y_new.add(y_offset2_new.mul(self.extend_scope))

            z_new = z_new.reshape(
                [
                    self.num_batch,
                    self.num_points,
                    1,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
            z_new = z_new.reshape(
                [self.num_batch, self.num_points * self.depth, self.width, self.height]
            )

            y_new = y_new.reshape(
                [
                    self.num_batch,
                    self.num_points,
                    1,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
            y_new = y_new.reshape(
                [self.num_batch, self.num_points * self.depth, self.width, self.height]
            )

            x_new = x_new.reshape(
                [
                    self.num_batch,
                    self.num_points,
                    1,
                    1,
                    self.depth,
                    self.width,
                    self.height,
                ]
            )
            x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
            x_new = x_new.reshape(
                [self.num_batch, self.num_points * self.depth, self.width, self.height]
            )
            return z_new, y_new, x_new

    def _bilinear_interpolate_3D(self, input_feature, z, y, x):
        """
        OPTIMIZED Implementation using grid_sample. Replaces manual neighbor calculation with CUDA native kernel.

        Performs trilinear interpolation to retrieve pixel values at fractional coordinates.

        Given a feature map and arbitrary (decimal) coordinates, computes the
        interpolated value based on the closest 8 neighbors (reference cube).

        Args:
            input_feature (Tensor): Original feature map [N, C, D, W, H].
            z, y, x (Tensor): Sampling coordinates calculated by _coordinate_map_3D.

        Returns:
            Tensor: Deformed feature map, reordered according to morphology.
                    Typical shape: [N, C, D, W, H] (internally permuted).
        """

        # Coordinates z, y, x come in the shape of the deformed 'grid' with decimal numbers.

        # 1. Normalize coordinates to [-1, 1] range required by grid_sample
        # Formula: 2 * (coord / (size - 1)) - 1

        # Ensure dimensions are float for division
        D, W, H = self.depth, self.width, self.height

        norm_z = 2.0 * z / (D - 1) - 1.0
        norm_y = 2.0 * y / (W - 1) - 1.0
        norm_x = 2.0 * x / (H - 1) - 1.0

        # Stack in the order (x, y, z) expected by grid_sample
        grid = torch.stack((norm_x, norm_y, norm_z), dim=-1)  # Shape: [N, D, W, H*K, 3]

        # Efficient Sampling (Trilinear Interpolation)
        # align_corners=True makes -1 match pixel 0 and +1 match pixel N-1 (exact border).
        output = F.grid_sample(
            input_feature,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        # Output contains intensity/feature values of deformed points.
        # Thanks to the shaping trick in previous step, PyTorch returns the K aligned points ready for processing.
        # grid supports (D,W,H) but not [D,W,H,9], that's why we multiply H by 9 in the previous step
        # grid_sample returns a tensor with the same spatial shape as 'grid'.
        # If grid was [N, D, W, H*K, 3], output will be [N, C, D, W, H*K].

        return output

    def deform_conv(self, input, offset, if_offset):
        """
        Executes the full Deformable Convolution process (Snake Convolution).

        Orchestrates the call to coordinate generation and subsequent interpolation.

        Args:
            input (Tensor): Input tensor [N, C, D, W, H].
            offset (Tensor): Offset tensor [N, 3*K, D, W, H].
            if_offset (bool): Flag to enable/disable deformation.

        Returns:
            Tensor: Deformed features ready for standard convolution.
        """
        z, y, x = self._coordinate_map_3D(offset, if_offset)
        deformed_feature = self._bilinear_interpolate_3D(input, z, y, x)
        return deformed_feature
