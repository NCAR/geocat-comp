import math as m
import numpy as np
import xarray as xr

from geocat.comp import (
    fourier_band_block,
    fourier_band_pass,
    fourier_high_pass,
    fourier_low_pass,
)


class Test_Fourier_One_Bands_Pass:
    freq = 1000
    t = np.arange(1000) / freq
    t_data = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
        + np.sin(20 * t * m.tau) / 2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )

    def test_one_low_pass(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
        )
        t_result = fourier_low_pass(self.t_data, self.freq, 15)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_one_high_pass(self) -> None:
        t_expected_result = (
            np.sin(20 * self.t * m.tau) / 2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_high_pass(self.t_data, self.freq, 15)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_one_band_pass(self) -> None:
        t_expected_result = (
            np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
            + np.sin(20 * self.t * m.tau) / 2
        )
        t_result = fourier_band_pass(self.t_data, self.freq, 3, 30)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_one_band_block(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_band_block(self.t_data, self.freq, 3, 30)
        np.testing.assert_almost_equal(t_result, t_expected_result)


class Test_Fourier_Two_Bands_Pass:
    freq = 1000
    t = np.arange(1000) / freq
    t = t[:, None] + t
    t_data = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
        + np.sin(20 * t * m.tau) / 2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )

    def test_two_low_pass(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
        )
        t_result = fourier_low_pass(self.t_data, self.freq, 15, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_two_high_pass(self) -> None:
        t_expected_result = (
            np.sin(20 * self.t * m.tau) / 2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_high_pass(self.t_data, self.freq, 15, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_two_band_pass(self) -> None:
        t_expected_result = (
            np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
            + np.sin(20 * self.t * m.tau) / 2
        )
        t_result = fourier_band_pass(self.t_data, self.freq, 3, 30, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_two_band_block(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_band_block(self.t_data, self.freq, 3, 30, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)


class Test_Fourier_Three_Bands_Pass:
    freq = 200
    t = np.arange(200) / freq
    t = t[:, None] + t
    t = t[:, :, None] + t
    t_data = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
        + np.sin(20 * t * m.tau) / 2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )

    def test_three_low_pass(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
        )
        t_result = fourier_low_pass(self.t_data, self.freq, 15, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_high_pass(self) -> None:
        t_expected_result = (
            np.sin(20 * self.t * m.tau) / 2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_high_pass(self.t_data, self.freq, 15, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_band_pass(self) -> None:
        t_expected_result = (
            np.sin(5 * self.t * m.tau) / 0.5
            + np.sin(10 * self.t * m.tau)
            + np.sin(20 * self.t * m.tau) / 2
        )
        t_result = fourier_band_pass(self.t_data, self.freq, 3, 30, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_band_block(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_result = fourier_band_block(self.t_data, self.freq, 3, 30, time_axis=0)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_band_block_t1(self) -> None:
        t_data_ = np.swapaxes(self.t_data, 1, 0)
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_expected_result = np.swapaxes(t_expected_result, 1, 0)
        t_result = fourier_band_block(t_data_, self.freq, 3, 30, time_axis=1)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_band_block_t2(self) -> None:
        t_data_ = np.swapaxes(self.t_data, 2, 0)
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_expected_result = np.swapaxes(t_expected_result, 2, 0)
        t_result = fourier_band_block(t_data_, self.freq, 3, 30, time_axis=2)
        np.testing.assert_almost_equal(t_result, t_expected_result)

    def test_three_band_block_xr(self) -> None:
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_data_ = xr.DataArray(self.t_data)
        t_expected_result = xr.DataArray(t_expected_result)
        t_result = fourier_band_block(t_data_, self.freq, 3, 30, time_axis=0)
        np.testing.assert_almost_equal(t_result.data, t_expected_result)

    def test_three_band_block_t1_xr(self) -> None:
        t_data_ = np.swapaxes(self.t_data, 1, 0)
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_expected_result = np.swapaxes(t_expected_result, 1, 0)
        t_data_ = xr.DataArray(t_data_)
        t_expected_result = xr.DataArray(t_expected_result)
        t_result = fourier_band_block(t_data_, self.freq, 3, 30, time_axis=1)
        np.testing.assert_almost_equal(t_result.data, t_expected_result)

    def test_three_band_block_t2_xr(self) -> None:
        t_data_ = np.swapaxes(self.t_data, 2, 0)
        t_expected_result = (
            np.sin(self.t * m.tau) / 0.1
            + np.sin(2 * self.t * m.tau) / 0.2
            + np.sin(50 * self.t * m.tau) / 5
            + np.sin(100 * self.t * m.tau) / 10
        )
        t_expected_result = np.swapaxes(t_expected_result, 2, 0)
        t_data_ = xr.DataArray(t_data_)
        t_expected_result = xr.DataArray(t_expected_result)
        t_result = fourier_band_block(t_data_, self.freq, 3, 30, time_axis=2)
        np.testing.assert_almost_equal(t_result.data, t_expected_result)


class Test_Fourier_Non_Square_Time_Axis:
    freq = 200
    t = np.arange(200) / freq
    sig_1d = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
        + np.sin(20 * t * m.tau) / 2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )
    expected_low = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
    )
    expected_high = (
        np.sin(20 * t * m.tau) / 2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )
    expected_band_pass = (
        np.sin(5 * t * m.tau) / 0.5
        + np.sin(10 * t * m.tau)
        + np.sin(20 * t * m.tau) / 2
    )
    expected_band_block = (
        np.sin(t * m.tau) / 0.1
        + np.sin(2 * t * m.tau) / 0.2
        + np.sin(50 * t * m.tau) / 5
        + np.sin(100 * t * m.tau) / 10
    )

    def test_2d_numpy_non_square_time_axis(self) -> None:
        sig_2d = np.broadcast_to(self.sig_1d, (5, 200)).copy()

        for axis in (1, -1):
            np.testing.assert_almost_equal(
                fourier_low_pass(sig_2d, self.freq, 15, time_axis=axis),
                np.broadcast_to(self.expected_low, (5, 200)),
            )
            np.testing.assert_almost_equal(
                fourier_high_pass(sig_2d, self.freq, 15, time_axis=axis),
                np.broadcast_to(self.expected_high, (5, 200)),
            )
            np.testing.assert_almost_equal(
                fourier_band_pass(sig_2d, self.freq, 3, 30, time_axis=axis),
                np.broadcast_to(self.expected_band_pass, (5, 200)),
            )
            np.testing.assert_almost_equal(
                fourier_band_block(sig_2d, self.freq, 3, 30, time_axis=axis),
                np.broadcast_to(self.expected_band_block, (5, 200)),
            )

    def test_3d_numpy_non_square_time_axis(self) -> None:
        sig_t1 = np.broadcast_to(self.sig_1d[:, None], (3, 200, 7)).copy()
        exp_t1 = np.broadcast_to(self.expected_band_block[:, None], (3, 200, 7))
        res_t1 = fourier_band_block(sig_t1, self.freq, 3, 30, time_axis=1)
        np.testing.assert_almost_equal(res_t1, exp_t1)

        sig_t2 = np.broadcast_to(self.sig_1d, (3, 7, 200)).copy()
        exp_t2 = np.broadcast_to(self.expected_band_block, (3, 7, 200))
        res_t2 = fourier_band_block(sig_t2, self.freq, 3, 30, time_axis=2)
        np.testing.assert_almost_equal(res_t2, exp_t2)

    def test_2d_xr_non_square_time_axis(self) -> None:
        sig_2d = np.broadcast_to(self.sig_1d, (5, 200)).copy()
        da = xr.DataArray(
            sig_2d,
            dims=('space', 'time'),
            coords={'space': np.arange(5), 'time': self.t},
            attrs={'units': 'm'},
            name='signal',
        )
        expected = xr.DataArray(
            np.broadcast_to(self.expected_low, (5, 200)).copy(),
            dims=('space', 'time'),
            coords={'space': np.arange(5), 'time': self.t},
            attrs={'units': 'm'},
            name='signal',
        )

        for axis in (1, -1):
            res = fourier_low_pass(da, self.freq, 15, time_axis=axis)
            assert isinstance(res, xr.DataArray)
            assert res.dims == da.dims
            assert res.shape == da.shape
            assert res.attrs == da.attrs
            assert res.name == da.name
            xr.testing.assert_allclose(res, expected)

    def test_3d_xr_non_square_time_axis(self) -> None:
        sig_3d = np.broadcast_to(self.sig_1d, (3, 7, 200)).copy()
        da = xr.DataArray(
            sig_3d,
            dims=('lat', 'lon', 'time'),
            coords={'lat': np.arange(3), 'lon': np.arange(7), 'time': self.t},
        )
        expected = xr.DataArray(
            np.broadcast_to(self.expected_band_pass, (3, 7, 200)).copy(),
            dims=('lat', 'lon', 'time'),
            coords={'lat': np.arange(3), 'lon': np.arange(7), 'time': self.t},
        )

        res = fourier_band_pass(da, self.freq, 3, 30, time_axis=2)
        assert isinstance(res, xr.DataArray)
        assert res.dims == da.dims
        assert res.shape == da.shape
        xr.testing.assert_allclose(res, expected)
