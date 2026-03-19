import os
import zipfile

base_dir = r".\data\weather_hmao_nc"
out_dir = r".\data\weather"   

os.makedirs(out_dir, exist_ok=True)

for name in os.listdir(base_dir):
    if not name.startswith("era5_hmao_") or not name.endswith(".nc"):
        continue

    src_path = os.path.join(base_dir, name)
    zip_path = src_path + ".zip"

    
    if not os.path.exists(zip_path):
        os.rename(src_path, zip_path)

    
    with zipfile.ZipFile(zip_path, 'r') as zf:
        
        for member in zf.namelist():
            year_month = name.replace("era5_hmao_", "").replace(".nc", "")
            out_name = f"{year_month}__{os.path.basename(member)}"
            out_path = os.path.join(out_dir, out_name)
            with zf.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())
            print(f"распакован {name} -> {out_name}")
