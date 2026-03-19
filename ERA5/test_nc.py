import xarray as xr
import matplotlib.pyplot as plt

ds = xr.open_dataset("era5_unpacked/data_stream-oper_stepType-instant.nc")

point = ds.sel(latitude=62.0, longitude=70.0, method="nearest")

temp = point['t2m'] - 273.15

temp.plot()

plt.show()
