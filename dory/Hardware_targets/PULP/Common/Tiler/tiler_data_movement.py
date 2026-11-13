from dory.Hardware_targets.PULP.Common.Tiler.tiler_common import PULPTilerCommon


class Tiler_DataMovement_PULP(PULPTilerCommon):
    """
    L2 -> L1 tiles of ChannelShuffle and Copy (PULP_L2, Common/views.py): whole rows, as many as fit in L1; input
    and output tiles for a shuffle (the permutation reads one, writes the other), input tiles only for a copy (moved
    out as it came in). Double buffered (node.double_buffering = the configured factor, 2) when a row fits that many
    times, single buffered (1) otherwise: slower, still running. Rows are what makes an in-place shuffle safe: a tile's pixels are all in L1 before any
    of them is written back, the rows prefetched are never the ones written back, and a shuffle never moves data to
    another pixel.
    """

    def __init__(self, tiler):
        self.__dict__ = tiler.__dict__

    def get_tiling(self, level: int):
        if level != 2:
            raise ValueError(f"{self.HW_node.name}: L2 -> L1 tiling only (PULP_L2 targets)")
        node = self.HW_node
        channels, (height, width) = node.input_channels, node.input_dimensions
        row = width * self._bytes_for_bits(channels * node.input_activation_bits)
        tiles = 2 if node.name == "ChannelShuffle" else 1      # in (+ out for a shuffle), single buffered
        budget = self._available_l1_memory()
        db = self.double_buffering if budget // (self.double_buffering * tiles * row) > 0 else 1
        node.double_buffering = db
        rows = min(height, budget // (db * tiles * row))
        if rows == 0:
            raise NotImplementedError(f"{node.name}: one row of {row} B ({tiles} tiles) does not fit the "
                                      f"{budget} B of L1")

        return [], [channels, rows, width], [channels, rows, width]
