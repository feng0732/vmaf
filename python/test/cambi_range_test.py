from __future__ import absolute_import

import unittest
from unittest import mock

from vmaf import ExternalProgramCaller

__copyright__ = "Copyright 2016-2026, Netflix, Inc."
__license__ = "BSD+Patent"

COLOR_FULL = {'range': 'full', 'primaries': 'bt709', 'trc': 'bt709', 'matrix': 'bt709'}
COLOR_LIMITED = {'range': 'limited', 'primaries': 'bt709', 'trc': 'bt709', 'matrix': 'bt709'}


class CambiRangeArgsTest(unittest.TestCase):
    """The CAMBI 'range' feature option and the per-input color information
    (color_ref/color_dist -> --color_* CLI flags) must both reach the vmaf
    executable; the C side defines their precedence (explicit range option
    wins, auto follows the input metadata, untagged defaults to limited)."""

    def _build_cmd(self, options=None, color_ref=None, color_dist=None,
                   feature='cambi', yuv_type='yuv420p'):
        with mock.patch('vmaf.run_process') as run_process:
            ExternalProgramCaller.call_vmafexec_single_feature(
                feature, yuv_type, '/ref.yuv', '/dis.yuv', 576, 324,
                '/out.xml', None, options=options,
                color_ref=color_ref, color_dist=color_dist)
        return run_process.call_args[0][0]

    def test_default_command_has_no_range_or_color_flags(self):
        cmd = self._build_cmd(options={'enc_bitdepth': 8})
        self.assertIn('--feature cambi=enc_bitdepth=8', cmd)
        self.assertNotIn('--color_', cmd)
        self.assertNotIn('range=', cmd)

    def test_range_feature_option_is_forwarded(self):
        cmd = self._build_cmd(options={'enc_bitdepth': 8, 'range': 'full'})
        self.assertIn('enc_bitdepth=8', cmd)
        self.assertIn('range=full', cmd)
        # the range policy is a CAMBI feature option, not a CLI color flag
        self.assertNotIn('--color_range', cmd)

    def test_color_dicts_become_per_input_flags(self):
        cmd = self._build_cmd(options={'enc_bitdepth': 10, 'range': 'auto'},
                              color_ref=COLOR_FULL, color_dist=COLOR_LIMITED,
                              yuv_type='yuv420p10le')
        for attribute, value in COLOR_FULL.items():
            self.assertIn('--color_{}_ref {}'.format(attribute, value), cmd)
        for attribute, value in COLOR_LIMITED.items():
            self.assertIn('--color_{}_dist {}'.format(attribute, value), cmd)
        # color information must not leak into the CAMBI feature option string
        feature_str = cmd.split('--feature ', 1)[1].split(' ', 1)[0]
        self.assertNotIn('color_ref', feature_str)
        self.assertNotIn('color_dist', feature_str)
        self.assertIn('range=auto', feature_str)

    def test_only_one_input_color_can_be_specified(self):
        cmd = self._build_cmd(color_ref=COLOR_FULL)
        self.assertIn('--color_range_ref full', cmd)
        self.assertNotIn('--color_range_dist', cmd)

    def test_incomplete_color_dict_is_rejected(self):
        with self.assertRaises(AssertionError):
            self._build_cmd(color_ref={'range': 'full'})


if __name__ == '__main__':
    unittest.main(verbosity=2)
