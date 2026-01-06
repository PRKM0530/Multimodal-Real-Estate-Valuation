import pandas as pd
import requests
import os
from tqdm import tqdm

# ================= CONFIGURATION =================
# Replace the dummy ACCESS_TOKEN with a valid ACCESS_TOKEN
ACCESS_TOKEN = "pk.****IjoicH*****sImEiO********************2NzYml4NjQxbzFoIn0.****************_8***A" 
IMAGE_DIR = "satellite_images"
ZOOM = 19
SIZE = "600x600"
# =================================================

def download_images(filename):
    print(f"\n--- Processing {filename} ---")
    try:
        df = pd.read_excel(filename)
        df.columns = [c.lower() for c in df.columns] # Normalize headers
    except Exception as e:
        print(f"Error reading {filename}: {e}")
        return

    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)

    # Loop through properties
    for index, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # Use 'id' column, ensure it's a clean string
            img_id = str(row['id'])
            filepath = f"{IMAGE_DIR}/{img_id}.jpg"

            if os.path.exists(filepath):
                continue # Skip if already downloaded

            lat, lon = row['lat'], row['long']
            url = f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/{lon},{lat},{ZOOM}/{SIZE}?access_token={ACCESS_TOKEN}"

            r = requests.get(url)
            if r.status_code == 200:
                with open(filepath, 'wb') as f:
                    f.write(r.content)
            elif r.status_code == 401:
                print("Invalid Token!"); break
        except Exception:
            pass # Keep going if one fails

if __name__ == "__main__":
    # RUN THIS to get images for BOTH files
    download_images("train(1).xlsx")
    download_images("test2.xlsx")