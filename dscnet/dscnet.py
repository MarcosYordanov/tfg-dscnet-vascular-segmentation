# -*- coding: utf-8 -*-
from torch import nn, cat
from torch.utils.checkpoint import checkpoint
from .dsconv import Conv, DCN_Conv


class EncoderConv(nn.Module):
    """
    Convolutional block for the DSCNet encoder.
    Wraps the optimized `Conv` class defined in `dsconv.py`.
    """

    def __init__(
        self, in_ch, out_ch, act="relu", norm="group", num_groups=8, dropout=0.0
    ):
        super(EncoderConv, self).__init__()
        self.conv_block = Conv(
            in_ch, out_ch, act=act, norm=norm, num_groups=num_groups, dropout=dropout
        )

    def forward(self, x):
        return self.conv_block(x)


class DecoderConv(nn.Module):
    """
    Convolutional block for the DSCNet decoder.
    Wraps the optimized `Conv` class defined in `dsconv.py`.
    """

    def __init__(
        self, in_ch, out_ch, act="relu", norm="group", num_groups=8, dropout=0.0
    ):
        super(DecoderConv, self).__init__()
        self.conv_block = Conv(
            in_ch, out_ch, act=act, norm=norm, num_groups=num_groups, dropout=dropout
        )

    def forward(self, x):
        return self.conv_block(x)


class DSCNet(nn.Module):
    """
    DSCNet: Dynamic Spatial Convolutional Network for 3D Medical Image Segmentation.

    This architecture is designed to capture tubular structures (like blood vessels)
    by using Dynamic Snake Convolutions (DCN tables). It follows a U-Net-like structure
    with an encoder-decoder path, where standard convolutions are replaced/augmented
    by DCN layers to adaptively focus on curvilinear features.

    Reference:
        "DSCNet: Dynamic Spatial ConvNet for Tubular Structure Segmentation"

    Args:
        input_channels (int): Number of input image channels.
        num_classes (int): Number of output segmentation classes.
        kernel_size (int): Length of the tubular kernel (K) for DCN layers.
        extend_scope (float): Dilation factor for DCN offsets.
        if_offset (bool): Whether to enable deformable offsets (True) or use fixed structure (False).
        number (int): Base number of filters (width of the network).
        act (str): Activation function name.
        norm (str): Normalization type ("group", "batch", etc.).
        num_groups (int): Number of groups for GroupNorm.
        dropout (float): Dropout probability.
        use_checkpointing (bool): Enable gradient checkpointing to save VRAM at the cost of compute.
    """

    def __init__(
        self,
        input_channels,
        num_classes,
        kernel_size=9,
        extend_scope=1.0,
        if_offset=True,
        number=16,
        act="relu",
        norm="group",
        num_groups=8,
        dropout=0.0,
        use_checkpointing=False,
    ):
        super(DSCNet, self).__init__()

        self.kernel_size = kernel_size
        self.extend_scope = extend_scope
        self.if_offset = if_offset
        self.number = number
        self.use_checkpointing = use_checkpointing

        # Store configs to pass to child layers
        k_args = {
            "act": act,
            "norm": norm,
            "num_groups": num_groups,
            "dropout": dropout,
        }
        dcn_args = {
            "kernel_size": kernel_size,
            "extend_scope": extend_scope,
            "if_offset": if_offset,
            **k_args,
        }

        # Block 0
        self.conv00 = EncoderConv(input_channels, self.number, **k_args)
        self.conv0x = DCN_Conv(input_channels, self.number, morph=0, **dcn_args)
        self.conv0y = DCN_Conv(input_channels, self.number, morph=1, **dcn_args)
        self.conv0z = DCN_Conv(input_channels, self.number, morph=2, **dcn_args)
        self.conv1 = EncoderConv(4 * self.number, self.number, **k_args)

        # Block 1 (Encoder)
        self.conv20 = EncoderConv(self.number, 2 * self.number, **k_args)
        self.conv2x = DCN_Conv(self.number, 2 * self.number, morph=0, **dcn_args)
        self.conv2y = DCN_Conv(self.number, 2 * self.number, morph=1, **dcn_args)
        self.conv2z = DCN_Conv(self.number, 2 * self.number, morph=2, **dcn_args)
        self.conv3 = EncoderConv(8 * self.number, 2 * self.number, **k_args)

        # Block 2 (Encoder)
        self.conv40 = EncoderConv(2 * self.number, 4 * self.number, **k_args)
        self.conv4x = DCN_Conv(2 * self.number, 4 * self.number, morph=0, **dcn_args)
        self.conv4y = DCN_Conv(2 * self.number, 4 * self.number, morph=1, **dcn_args)
        self.conv4z = DCN_Conv(2 * self.number, 4 * self.number, morph=2, **dcn_args)
        self.conv5 = EncoderConv(16 * self.number, 4 * self.number, **k_args)

        # Block 3 (Encoder - Bottleneck)
        self.conv60 = EncoderConv(4 * self.number, 8 * self.number, **k_args)
        self.conv6x = DCN_Conv(4 * self.number, 8 * self.number, morph=0, **dcn_args)
        self.conv6y = DCN_Conv(4 * self.number, 8 * self.number, morph=1, **dcn_args)
        self.conv6z = DCN_Conv(4 * self.number, 8 * self.number, morph=2, **dcn_args)
        self.conv7 = EncoderConv(32 * self.number, 8 * self.number, **k_args)

        # Block 4 (Decoder)
        self.conv120 = DecoderConv(
            12 * self.number, 4 * self.number, **k_args
        )  # 12 = 8 (block 3) + 4 (block 2)
        self.conv12x = DCN_Conv(12 * self.number, 4 * self.number, morph=0, **dcn_args)
        self.conv12y = DCN_Conv(12 * self.number, 4 * self.number, morph=1, **dcn_args)
        self.conv12z = DCN_Conv(12 * self.number, 4 * self.number, morph=2, **dcn_args)
        self.conv13 = DecoderConv(16 * self.number, 4 * self.number, **k_args)

        # Block 5 (Decoder)
        self.conv140 = DecoderConv(6 * self.number, 2 * self.number, **k_args)
        self.conv14x = DCN_Conv(6 * self.number, 2 * self.number, morph=0, **dcn_args)
        self.conv14y = DCN_Conv(6 * self.number, 2 * self.number, morph=1, **dcn_args)
        self.conv14z = DCN_Conv(6 * self.number, 2 * self.number, morph=2, **dcn_args)
        self.conv15 = DecoderConv(8 * self.number, 2 * self.number, **k_args)

        # Block 6 (Decoder)
        self.conv160 = DecoderConv(3 * self.number, self.number, **k_args)
        self.conv16x = DCN_Conv(3 * self.number, self.number, morph=0, **dcn_args)
        self.conv16y = DCN_Conv(3 * self.number, self.number, morph=1, **dcn_args)
        self.conv16z = DCN_Conv(3 * self.number, self.number, morph=2, **dcn_args)
        self.conv17 = DecoderConv(4 * self.number, self.number, **k_args)

        self.out_conv = nn.Conv3d(self.number, num_classes, 1)
        self.maxpooling = nn.MaxPool3d(2)
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        # Removed Softmax to return raw logits

    def _run_dcn_block(
        self, conv0, convx, convy, convz, conv_merge, x
    ):  # Only one template is used, not multiple with random drop as indicated in the paper.
        """Helper to execute a complete DCN block (4 branches + merge)."""

        x_0 = conv0(x)
        x_x = convx(x)
        x_y = convy(x)
        x_z = convz(x)
        return conv_merge(cat([x_0, x_x, x_y, x_z], dim=1))

    def _run_dcn_block_skip(self, conv0, convx, convy, convz, conv_merge, x, skip):
        """Helper to execute a DCN block with skip connection."""

        concat_input = cat([x, skip], dim=1)
        x_0 = conv0(concat_input)
        x_x = convx(concat_input)
        x_y = convy(concat_input)
        x_z = convz(concat_input)
        return conv_merge(cat([x_0, x_x, x_y, x_z], dim=1))

    def forward(self, x):
        # Block 0
        # Apply use_checkpointing only in training mode. Reduces memory usage but increases computation time.
        if self.use_checkpointing and self.training:
            x_0_1 = checkpoint(
                self._run_dcn_block,
                self.conv00,
                self.conv0x,
                self.conv0y,
                self.conv0z,
                self.conv1,
                x,
                use_reentrant=False,
            )
        else:
            x_0_1 = self._run_dcn_block(
                self.conv00, self.conv0x, self.conv0y, self.conv0z, self.conv1, x
            )

        # Block 1
        x = self.maxpooling(x_0_1)
        if self.use_checkpointing and self.training:
            x_1_1 = checkpoint(
                self._run_dcn_block,
                self.conv20,
                self.conv2x,
                self.conv2y,
                self.conv2z,
                self.conv3,
                x,
                use_reentrant=False,
            )
        else:
            x_1_1 = self._run_dcn_block(
                self.conv20, self.conv2x, self.conv2y, self.conv2z, self.conv3, x
            )

        # Block 2
        x = self.maxpooling(x_1_1)
        if self.use_checkpointing and self.training:
            x_2_1 = checkpoint(
                self._run_dcn_block,
                self.conv40,
                self.conv4x,
                self.conv4y,
                self.conv4z,
                self.conv5,
                x,
                use_reentrant=False,
            )
        else:
            x_2_1 = self._run_dcn_block(
                self.conv40, self.conv4x, self.conv4y, self.conv4z, self.conv5, x
            )

        # Block 3 (Bottleneck)
        x = self.maxpooling(x_2_1)
        if self.use_checkpointing and self.training:
            x_3_1 = checkpoint(
                self._run_dcn_block,
                self.conv60,
                self.conv6x,
                self.conv6y,
                self.conv6z,
                self.conv7,
                x,
                use_reentrant=False,
            )
        else:
            x_3_1 = self._run_dcn_block(
                self.conv60, self.conv6x, self.conv6y, self.conv6z, self.conv7, x
            )

        # Block 4 (Decoder)
        x = self.up(x_3_1)
        if self.use_checkpointing and self.training:
            x_2_3 = checkpoint(
                self._run_dcn_block_skip,
                self.conv120,
                self.conv12x,
                self.conv12y,
                self.conv12z,
                self.conv13,
                x,
                x_2_1,
                use_reentrant=False,
            )
        else:
            x_2_3 = self._run_dcn_block_skip(
                self.conv120,
                self.conv12x,
                self.conv12y,
                self.conv12z,
                self.conv13,
                x,
                x_2_1,
            )

        # Block 5 (Decoder)
        x = self.up(x_2_3)
        if self.use_checkpointing and self.training:
            x_1_3 = checkpoint(
                self._run_dcn_block_skip,
                self.conv140,
                self.conv14x,
                self.conv14y,
                self.conv14z,
                self.conv15,
                x,
                x_1_1,
                use_reentrant=False,
            )
        else:
            x_1_3 = self._run_dcn_block_skip(
                self.conv140,
                self.conv14x,
                self.conv14y,
                self.conv14z,
                self.conv15,
                x,
                x_1_1,
            )

        # Block 6 (Decoder)
        x = self.up(x_1_3)
        if self.use_checkpointing and self.training:
            x_0_3 = checkpoint(
                self._run_dcn_block_skip,
                self.conv160,
                self.conv16x,
                self.conv16y,
                self.conv16z,
                self.conv17,
                x,
                x_0_1,
                use_reentrant=False,
            )
        else:
            x_0_3 = self._run_dcn_block_skip(
                self.conv160,
                self.conv16x,
                self.conv16y,
                self.conv16z,
                self.conv17,
                x,
                x_0_1,
            )

        out = self.out_conv(x_0_3)
        return out
