import pandas as pd, numpy as np, rasterio, os

CSV = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepC_blend_beta_calib\validation_compare_betaBest.csv"
BAND = r"C:\Users\wangrong\Desktop\Interpolation\结果\stepB_Z1_multi_calib\band_mask.tif"

df = pd.read_csv(CSV, encoding="utf-8-sig")
xc = "X" if "X" in df.columns else "x"
yc = "Y" if "Y" in df.columns else "y"

with rasterio.open(BAND) as ds:
    band = np.array([v[0] for v in ds.sample(zip(df[xc], df[yc]))], dtype=float)

df["in_band"] = (band > 0.5).astype(int)

def met(z_true, z_pred):
    r = z_pred - z_true
    return float(np.sqrt(np.mean(r*r))), float(np.mean(np.abs(r)))

z_true = df["Z"].to_numpy() if "Z" in df.columns else df["z"].to_numpy()
rmse_all_b, mae_all_b = met(z_true, df["Z_base"].to_numpy())
rmse_all_f, mae_all_f = met(z_true, df["Z_pred_best"].to_numpy())

sub = df[df["in_band"]==1]
rmse_in_b, mae_in_b = met(sub["Z"].to_numpy(), sub["Z_base"].to_numpy())
rmse_in_f, mae_in_f = met(sub["Z"].to_numpy(), sub["Z_pred_best"].to_numpy())

print("ALL  : base", rmse_all_b, mae_all_b, "fault", rmse_all_f, mae_all_f)
print("BAND : n=", len(sub), " base", rmse_in_b, mae_in_b, "fault", rmse_in_f, mae_in_f)

out = os.path.splitext(CSV)[0] + "_with_band.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
print("saved:", out)
